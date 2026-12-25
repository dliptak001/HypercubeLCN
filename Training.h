// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 David Charles Liptak

#pragma once

#include "AlignedFloats.h"

#include <cstddef>
#include <functional>
#include <span>
#include <vector>

class Core;

/// @brief Settings for @ref Training. All fixed at construction.
struct TrainingConfig
{
    float lr = 5e-3f;           ///< Adam step size; where the cosine schedule starts. Finite, > 0.
    float lr_min_frac = 1.f;    ///< Floor = lr * lr_min_frac. In [0, 1]; 1 = constant.
    int lr_decay_epochs = 0;    ///< Epochs to reach the floor. 0 = SetEpoch's num_epochs. >= 0.
    bool restore_best = false;  ///< Observe keeps the best weights; RestoreBest writes them back.
    float beta1 = 0.9f;         ///< Adam first-moment decay. In [0, 1).
    float beta2 = 0.999f;       ///< Adam second-moment decay. In [0, 1).
    float eps = 1e-8f;          ///< Floor under the Adam denominator. Finite, > 0.
};

/// @brief Half-cosine learning-rate schedule.
///
/// lr_min + 0.5 * (lr_max - lr_min) * (1 + cos(pi * epoch / (num_epochs - 1))):
/// epoch 0 gives lr_max and epoch num_epochs-1 gives lr_min. @p epoch is
/// clamped to [0, num_epochs-1]. num_epochs <= 1 returns lr_max.
[[nodiscard]] float CosineLR(float lr_max, float lr_min, int epoch, int num_epochs);

/// @brief Gradient training for a @ref Core: backprop through every depth,
/// stepped with Adam.
///
/// One call of @ref Step trains on one batch: forward, loss, gradient and
/// Adam step. Per epoch: @ref SetEpoch at the start, a Step for every
/// batch, and @ref Observe with the epoch's score at the end;
/// @ref RestoreBest after the last epoch.
///
/// The gradient is the sum over the batch, not the average. Adam divides
/// each step by the gradient's own running magnitude, so the batch-size
/// factor largely cancels out of the step length.
///
/// Memory: 12 bytes per weight in all, 4 for the weight (in the Core) and
/// 8 for Adam's two running averages. The gradient itself is never stored:
/// a batch goes through one depth at a time, and on the way back each small
/// piece of the gradient is worked out, used and dropped. On top of that
/// come the fields of the batch, about (z_max + gather_span + 2) * N
/// floats for each sample, and a copy of the weights once
/// TrainingConfig::restore_best has a best epoch to keep.
///
/// Runs on the Core's threads (CoreConfig::threads). They share out the
/// vertices, not the samples, so more threads need no more memory, and the
/// result is the same for any number of them.
///
/// Holds a reference to the Core passed at construction and changes its
/// weights. The Core must outlive the Training (bindings should pin the
/// Core to the Training).
///
/// One instance is not thread-safe for concurrent public calls, nor may
/// its Core be used from another thread during a call.
class Training
{
public:
    /// @brief Bind to @p core. The learning rate starts at @c cfg.lr. The
    /// memory for training is taken by the first @ref Step.
    /// @throws std::invalid_argument if @p cfg violates the ranges
    ///         documented on @ref TrainingConfig.
    explicit Training(Core& core, const TrainingConfig& cfg);

    Training(const Training&) = delete;
    Training& operator=(const Training&) = delete;
    Training(Training&&) = delete;
    Training& operator=(Training&&) = delete;

    /// @brief Train on one batch: one Adam step at the current rate
    /// @ref Lr.
    ///
    /// @p inputs holds the batch's input fields one after another, N floats
    /// each, every value in [-1, 1] (not checked; see @ref Core). The batch
    /// size is inputs.size() / N and may change from call to call.
    ///
    /// @p targets holds the same number of targets, one after another. The
    /// caller scales them to match the inputs and converts the output back.
    /// Entry v of a target is for vertex v. Targets may be shorter than N,
    /// all of the same width: they then cover vertices 0 .. width-1, and
    /// the rest are free hidden units, unconstrained by the loss.
    ///
    /// @return the batch's loss, taken before the step: half the sum of
    ///         squared errors, over all its samples.
    /// @throws std::invalid_argument if @p inputs is empty or not a whole
    ///         number of fields, or @p targets does not divide into that
    ///         many targets of 1 .. N values.
    /// @throws std::bad_alloc if the memory for training does not fit. The
    ///         weights are then as they were.
    float Step(std::span<const float> inputs, std::span<const float> targets);

    /// @brief The gradient @ref Step would use for this batch, for checks
    /// and experiments. Changes nothing.
    ///
    /// @p grad receives one value per weight, laid out as Core::Weights().
    /// It is left as it was if the call throws std::invalid_argument.
    /// Training never needs this; it takes the memory Step saves.
    /// @return the batch's loss, as Step does.
    /// @throws std::invalid_argument as Step does, or if @p grad is not
    ///         Core::Weights().size() long.
    float Gradient(std::span<const float> inputs,
                   std::span<const float> targets, std::span<float> grad);

    /// @brief Set the learning rate for @p epoch from @ref CosineLR,
    /// running from @c lr down to @c lr * lr_min_frac. Call once at the
    /// start of each epoch.
    ///
    /// The decay length is @c lr_decay_epochs when > 0, else
    /// @p num_epochs; epochs past it stay at the floor. A length of 0 or
    /// less, or of 1, leaves the rate at @c lr.
    void SetEpoch(int epoch, int num_epochs = 0);

    /// The learning rate the next @ref Step uses.
    [[nodiscard]] float Lr() const { return lr_; }

    /// @brief Clear the training state: Adam's running averages and step
    /// count, the learning rate (back to @c lr), and the best-weights
    /// snapshot. The Core's weights are left as they are.
    void Reset();

    /// @brief Report this epoch's score (lower is better). On a strict new
    /// low, snapshot the Core's weights with @p metric and @p epoch; ties
    /// keep the earlier epoch. Non-finite metrics are ignored. No-op when
    /// @c restore_best is false.
    void Observe(float metric, int epoch);

    /// @brief Write the best-weights snapshot back into the Core. No-op
    /// when @c restore_best is false or nothing has been snapshotted.
    /// Adam's running averages are not rewound.
    void RestoreBest();

    /// True once @ref Observe has taken a snapshot.
    [[nodiscard]] bool HasBest() const { return !best_w_.empty(); }
    /// Epoch of the snapshot; -1 if none.
    [[nodiscard]] int BestEpoch() const { return best_epoch_; }
    /// Metric of the snapshot; +infinity if none.
    [[nodiscard]] float BestMetric() const { return best_metric_; }

    /// The configuration this instance was built with.
    [[nodiscard]] const TrainingConfig& Config() const { return cfg_; }

private:
    /// Forward, loss and backward for one batch. With @p grad, write the
    /// gradient there; without, take the Adam step.
    float Run(std::span<const float> inputs, std::span<const float> targets,
              float* grad);
    /// One thread's share of the way back.
    template <size_t C>
    void Backward(const float* targets, size_t width, size_t count, size_t lo,
                  size_t hi, float* grad, const std::function<void()>& wait);
    /// The Adam update for weights at .. at + n - 1 with gradient @p g.
    void Adam(size_t at, const float* g, size_t n);

    Core& core_;
    TrainingConfig cfg_;
    float lr_;                    // current rate, set by SetEpoch
    // Adam's first and second moment, one of each per weight. Empty until
    // the first Step.
    lcn::AlignedFloats m_;
    lcn::AlignedFloats v_;
    // The batch's fields, with room for room_ samples in each slot. s_ is
    // the history from the input on; ds_ is the gradient of the loss with
    // respect to the span + 1 history slots in use, reused in turn.
    lcn::AlignedFloats s_;
    lcn::AlignedFloats ds_;
    size_t room_ = 0;
    // Per group of vertices (lcn::Shape::Groups): the self-tap gradients
    // (depth, tap), then the loss.
    std::vector<double> sums_;
    float bc1_ = 1.f;             // Adam's bias corrections for this step
    float bc2_ = 1.f;
    std::vector<float> best_w_;   // best-weights snapshot; empty if none
    float best_metric_;           // metric of best_w_; +inf if none
    int best_epoch_ = -1;         // epoch of best_w_; -1 if none
    int t_ = 0;                   // Adam step count, for bias correction
};
