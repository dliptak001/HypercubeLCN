// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 David Charles Liptak

#pragma once

#include "AlignedBlock.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <span>
#include <vector>

namespace lcn {

class Core;

/// @brief Settings for @ref Training. All fixed at construction.
struct TrainingConfig
{
    float lr = 1e-2f;           ///< Step size; where the cosine schedule starts. Finite, > 0.
    float lr_min_frac = 1.f;    ///< Floor = lr * lr_min_frac. In [0, 1]; 1 = constant.
    int lr_decay_epochs = 0;    ///< Epochs to reach the floor. 0 = SetEpoch's num_epochs. >= 0.
    bool restore_best = false;  ///< Observe keeps the best weights; RestoreBest writes them back.
};

/// @brief Half-cosine learning-rate schedule.
///
/// lr_min + 0.5 * (lr_max - lr_min) * (1 + cos(pi * epoch / (num_epochs - 1))):
/// epoch 0 gives lr_max and epoch num_epochs-1 gives lr_min. @p epoch is
/// clamped to [0, num_epochs-1]. num_epochs <= 1 returns lr_max.
[[nodiscard]] float CosineLR(float lr_max, float lr_min, int epoch, int num_epochs);

/// @brief Gradient training for a @ref Core: backprop through every depth,
/// stepped straight into the two-byte weights.
///
/// One call of @ref Step trains on one batch: forward, loss, gradient and
/// step. Per epoch: @ref SetEpoch at the start, a Step for every batch, and
/// @ref Observe with the epoch's score at the end; @ref RestoreBest after
/// the last epoch.
///
/// The gradient is the sum over the batch, not the average. Each step is
/// divided by the usual size of the gradient, so the batch-size factor
/// largely cancels out of the step length.
///
/// How a neighbor weight is stepped: its gradient is divided by the usual
/// size for its tap, and by how large its vertex's error and its neighbor's
/// value usually are compared with other vertices'. The result counts as at
/// most 4 times the usual size, so that one unusual batch cannot throw the
/// weights far off. Its running average, as in Adam, gives the direction.
/// Learning rate times that is the change, for a gradient of the usual
/// size, while the tap's scale is what it was at the start; the change grows
/// and shrinks with the scale. The change is rounded up or down to a whole step of the stored
/// weight at random, so changes far smaller than one step still add up. The
/// random numbers follow from CoreConfig::seed and the step count: a run can
/// be repeated exactly. The shared numbers (Core::Shared) are few, and get a
/// plain Adam step.
///
/// The very first Step measures the usual sizes and moves only the shared
/// numbers.
///
/// Memory: 3 bytes per neighbor weight in all, 2 for the weight (in the
/// Core) and 1 for its running direction. The gradient itself is never
/// stored: a batch goes through one depth at a time, and on the way back
/// each small piece of the gradient is worked out, used and dropped. On top
/// of that come 4 * z_max * N floats for the usual sizes, the fields of the
/// batch, about (z_max + gather_span + 2) * N floats for each sample, and a
/// copy of the weights once TrainingConfig::restore_best has a best epoch
/// to keep.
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

    /// @brief Train on one batch: one step at the current rate @ref Lr.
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
    /// @throws std::bad_alloc if the memory for training does not fit: at the
    ///         first call, or at one with a larger batch than before. The
    ///         weights are then as they were.
    float Step(std::span<const float> inputs, std::span<const float> targets);

    /// @brief The gradient @ref Step would use for this batch, for checks
    /// and experiments. Changes nothing.
    ///
    /// @p grad receives one value per neighbor weight, laid out as
    /// Core::Weights(), then one per shared number, laid out as
    /// Core::Shared(). A neighbor weight's is with respect to the weight
    /// itself (scale * stored / 32768), not to the stored number.
    /// It is left as it was if the call throws std::invalid_argument.
    /// Training never needs this; it takes the memory Step saves.
    /// @return the batch's loss, as Step does.
    /// @throws std::invalid_argument as Step does, or if @p grad is not
    ///         Core::Weights().size() + Core::Shared().size() long.
    /// @throws std::bad_alloc if the memory for the batch does not fit.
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

    /// @brief Clear the training state: the running averages and step
    /// count, the learning rate (back to @c lr), and the best-weights
    /// snapshot. The Core's weights are left as they are.
    void Reset();

    /// @brief Report this epoch's score (lower is better). On a strict new
    /// low, snapshot the Core's weights with @p metric and @p epoch; ties
    /// keep the earlier epoch. Non-finite metrics are ignored. No-op when
    /// @c restore_best is false.
    /// @throws std::bad_alloc if the memory for the first snapshot does not
    ///         fit. Nothing is recorded then.
    void Observe(float metric, int epoch);

    /// @brief Write the best-weights snapshot back into the Core. No-op
    /// when @c restore_best is false or nothing has been snapshotted.
    /// The running averages are not rewound.
    void RestoreBest();

    /// True once @ref Observe has taken a snapshot.
    [[nodiscard]] bool HasBest() const { return has_best_; }
    /// Epoch of the snapshot; -1 if none.
    [[nodiscard]] int BestEpoch() const { return best_epoch_; }
    /// Metric of the snapshot; +infinity if none.
    [[nodiscard]] float BestMetric() const { return best_metric_; }

    /// The configuration this instance was built with.
    [[nodiscard]] const TrainingConfig& Config() const { return cfg_; }

private:
    /// Forward, loss and backward for one batch. With @p grad, write the
    /// gradient there; without, take the step.
    float Run(std::span<const float> inputs, std::span<const float> targets,
              float* grad);
    /// One thread's share of the way back.
    void Backward(const float* targets, size_t width, size_t count, size_t lo,
                  size_t hi, float* grad, const std::function<void()>& wait);
    /// Bring the usual squares of depth @p z up to date with this batch, for
    /// vertices @p lo .. @p hi - 1. @p inc is the depth's errors, @p in its
    /// newest input.
    void Measure(size_t z, const float* inc, const float* in, size_t count,
                 size_t lo, size_t hi);
    /// Step one chunk of the weights of tap (z, axis, k) with gradient
    /// @p g, which is overwritten. @return the sum of g^2, evened out.
    float StepChunk(size_t z, size_t axis, size_t k, size_t v0, float* g);

    Core& core_;
    TrainingConfig cfg_;
    float lr_;                    // current rate, set by SetEpoch
    // All of this, down to ready_, is empty until the first Step.
    AlignedBlock<int8_t> m_;      // running direction of each weight
    // Per depth and vertex: the usual square of the vertex's error (the
    // first z_max fields), and of its value in the depth's newest input (the
    // next z_max). even_ is what each means for a step: 1 over its root,
    // relative to the field's average.
    AlignedBlock<float> square_;
    AlignedBlock<float> even_;
    std::vector<double> size_;    // per tap: usual square of a gradient
    std::vector<double> shared_m_, shared_v_; // Adam's averages for Core::Shared
    // For the step being taken: 1 / usual gradient size per tap (0 while
    // unknown), and a step's length in stored units, times -1.
    std::vector<float> per_size_;
    float rate_ = 0.f;
    bool ready_ = false;          // the memory above has been taken
    // The batch's fields, with room for room_ samples in each slot. s_ is
    // the history from the input on; ds_ is the gradient of the loss with
    // respect to the span + 1 history slots in use, reused in turn.
    AlignedBlock<float> s_;
    AlignedBlock<float> ds_;
    size_t room_ = 0;
    // Per group of vertices (Shape::Groups): the gradient of the shared
    // numbers, then the sum of g^2 for each tap, then the loss.
    std::vector<double> sums_;
    std::vector<int16_t> best_w_; // best-weights snapshot
    std::vector<float> best_shared_;
    bool has_best_ = false;
    float best_metric_;           // metric of the snapshot; +inf if none
    int best_epoch_ = -1;         // its epoch; -1 if none
    uint64_t t_ = 0;              // steps taken
};

} // namespace lcn
