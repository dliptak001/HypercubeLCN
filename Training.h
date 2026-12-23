// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 David Charles Liptak

#pragma once

#include <cstdint>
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
/// The per-batch cycle is: @ref ZeroGrad, then for each sample
/// Core::Forward → @ref Loss → @ref Backward, then @ref Adam. Loss reads
/// the output of the most recent Forward on the bound Core; Backward reads
/// the activations that Forward left and the output errors that Loss wrote.
/// @ref Backward sums into the gradient (no averaging over the batch).
/// Adam divides each step by the gradient's own running magnitude, so the
/// batch-size factor largely cancels out of the step length.
///
/// Per epoch: @ref SetEpoch at the start, @ref Observe with the epoch's
/// score at the end; @ref RestoreBest after the last epoch.
///
/// Holds a reference to the Core passed at construction and reads its
/// private state (Training is a friend of Core). The Core must outlive
/// the Training (bindings should pin the Core to the Training).
///
/// Bound to a Core that borrows its weights (Core::CreateBorrowing), a
/// Training can build a gradient (@ref Loss, @ref Backward) but cannot
/// change the weights: @ref Adam and @ref BeginStep throw.
///
/// One instance is not thread-safe for concurrent public calls. The one
/// exception is @ref StepPart: different parts may run at the same time.
class Training
{
public:
    /// @brief Bind to @p core and allocate the gradient and Adam buffers
    /// (all zero). The learning rate starts at @c cfg.lr.
    /// @throws std::invalid_argument if @p cfg violates the ranges
    ///         documented on @ref TrainingConfig.
    explicit Training(Core& core, const TrainingConfig& cfg);

    Training(const Training&) = delete;
    Training& operator=(const Training&) = delete;
    Training(Training&&) = delete;
    Training& operator=(Training&&) = delete;

    /// @brief Squared-error loss of the most recent Forward's output:
    /// half the sum of squared errors. Also records the output errors,
    /// which @ref Backward starts from (the loss seed).
    ///
    /// The caller scales the targets to match the inputs, which must be in
    /// [-1, 1] (see @ref Core), and converts the output back.
    ///
    /// Entry v of @p target is the target for vertex v. A target shorter
    /// than N covers vertices 0 .. target.size()-1 only; the remaining
    /// vertices are free hidden units, unconstrained by the loss.
    /// @throws std::invalid_argument if @p target is empty or longer than N.
    float Loss(std::span<const float> target);

    /// @brief Pointer form of the full-width @ref Loss: @p target points
    /// at N floats.
    /// @throws std::invalid_argument if @p target is null.
    float Loss(const float* target);

    /// @brief Pointer form of @ref Loss: @p target points at
    /// @p target_count floats (vertices 0 .. target_count-1).
    /// target_count == N is the full-width loss.
    /// @throws std::invalid_argument if @p target is null or
    ///         @p target_count is not in [1, N].
    float Loss(const float* target, size_t target_count);

    /// @brief Backprop the most recent @ref Loss through every depth,
    /// adding into the gradient (@ref Grad).
    ///
    /// Consumes the loss seed: another Backward first needs another
    /// @ref Loss. That Loss may be against the same Forward (for example
    /// a second target on the same activations).
    /// @throws std::invalid_argument if no unconsumed Loss has been taken
    ///         against the most recent Core::Forward (stale-gradient
    ///         guard: Forward(a), Loss, Forward(b), Backward would
    ///         otherwise mix b's activations with a's loss seed; a second
    ///         Backward without a fresh Loss would re-read a dirtied seed),
    ///         or if the weights have changed since the Core's last
    ///         Forward (by Adam, a step in parts, Core::LoadWeights or
    ///         RestoreBest, on this Core or on the one it borrows from).
    void Backward();

    /// @brief Zero the accumulated gradient. Call at the start of each
    /// batch. Leaves the Adam moments, step count, and any pending loss
    /// seed untouched.
    void ZeroGrad();

    /// @brief Add a gradient accumulated elsewhere into this instance's
    /// gradient, elementwise. This is the merge step of data-parallel
    /// training. Each thread has its own Core and Training: the Core
    /// borrows the main Core's weights (Core::CreateBorrowing), and the
    /// Training builds its own gradient (ZeroGrad /
    /// Loss / Backward). The main Training then adds each thread's
    /// @ref Grad and takes the single @ref Adam step.
    /// @throws std::invalid_argument if @p g is not @ref Grad().size() long.
    void AccumulateGrad(std::span<const float> g);

    /// @brief One bias-corrected Adam step on the accumulated gradient at
    /// the current rate @ref Lr. Does not clear the gradient.
    ///
    /// Mutates the weights, so any pending loss seed is invalidated: the
    /// next @ref Backward needs a fresh Core::Forward + @ref Loss
    /// (Core::LoadWeights and @ref RestoreBest invalidate the same way).
    /// @throws std::invalid_argument if the Core borrows its weights.
    void Adam();

    /// @brief Start an Adam step that is taken in parts, so that several
    /// threads can share it. Call once, then @ref StepPart for every
    /// part. Invalidates any pending loss seed, as @ref Adam does.
    /// @throws std::invalid_argument if the Core borrows its weights.
    void BeginStep();

    /// @brief One part of the step that @ref BeginStep started: for a
    /// share of the weights, set the gradient to the sum of @p grads and
    /// take the Adam step. Replaces @ref ZeroGrad, an @ref AccumulateGrad
    /// for each gradient and @ref Adam, with the same result.
    ///
    /// The weights are split into @p parts shares and this call handles
    /// share @p part. Call it once for every part 0 .. parts-1. The
    /// shares do not overlap, so different parts may run on different
    /// threads at the same time. Gradients are added in the order
    /// given, so the result does not depend on @p parts.
    ///
    /// Afterwards @ref Grad holds the summed gradient, as it does after
    /// @ref AccumulateGrad. @p grads must not include this Training's
    /// own @ref Grad: it is overwritten before the gradients are read.
    /// @throws std::invalid_argument if @p part is not below @p parts, a
    ///         gradient is not @ref Grad().size() long or is this
    ///         Training's own, @ref BeginStep has never been called, or
    ///         the Core borrows its weights.
    void StepPart(std::span<const std::span<const float>> grads,
                  size_t part, size_t parts);

    /// @brief Set the learning rate for @p epoch from @ref CosineLR,
    /// running from @c lr down to @c lr * lr_min_frac. Call once at the
    /// start of each epoch.
    ///
    /// The decay length is @c lr_decay_epochs when > 0, else
    /// @p num_epochs; epochs past it stay at the floor. A length of 0 or
    /// less, or of 1, leaves the rate at @c lr.
    void SetEpoch(int epoch, int num_epochs = 0);

    /// The learning rate the next @ref Adam step uses.
    [[nodiscard]] float Lr() const { return lr_; }

    /// @brief Clear the training state: the accumulated gradient, the
    /// Adam moments and step count, the learning rate (back to @c lr),
    /// and the best-weights snapshot. The Core's weights are left as
    /// they are.
    void Reset();

    /// @brief Report this epoch's score (lower is better). On a strict new
    /// low, snapshot the Core's weights with @p metric and @p epoch; ties
    /// keep the earlier epoch. Non-finite metrics are ignored. No-op when
    /// @c restore_best is false.
    void Observe(float metric, int epoch);

    /// @brief Write the best-weights snapshot back into the Core. No-op
    /// when @c restore_best is false or nothing has been snapshotted. The
    /// Adam moments are not rewound.
    /// @throws std::invalid_argument if there is a snapshot to write and
    ///         the Core borrows its weights.
    void RestoreBest();

    /// True once @ref Observe has taken a snapshot.
    [[nodiscard]] bool HasBest() const { return !best_w_.empty(); }
    /// Epoch of the snapshot; -1 if none.
    [[nodiscard]] int BestEpoch() const { return best_epoch_; }
    /// Metric of the snapshot; +infinity if none.
    [[nodiscard]] float BestMetric() const { return best_metric_; }

    /// The accumulated gradient: same layout and length as
    /// Core::Weights().
    [[nodiscard]] const std::vector<float>& Grad() const { return dw_; }

    /// The configuration this instance was built with.
    [[nodiscard]] const TrainingConfig& Config() const { return cfg_; }

private:
    /// The Adam update for weights lo .. hi-1, at step count t_.
    void AdamRange(size_t lo, size_t hi);

    Core& core_;
    TrainingConfig cfg_;
    float lr_;                    // current rate, set by SetEpoch
    std::vector<float> dw_;       // gradient w.r.t. w_, summed over the batch
    // Gradient w.r.t. each history slot; same shape as Core::s_. Only the
    // slots a depth wrote are filled: the input and padding slots stay zero.
    std::vector<float> ds_;
    std::vector<float> m_;        // Adam first moment, one per weight
    std::vector<float> v_;        // Adam second moment, one per weight
    std::vector<float> best_w_;   // best-weights snapshot; empty if none
    float best_metric_;           // metric of best_w_; +inf if none
    int best_epoch_ = -1;         // epoch of best_w_; -1 if none
    int t_ = 0;                   // Adam step count, for bias correction
    // Core::forward_serial_ at the last Loss; kNoLoss = no unconsumed loss
    // seed (none taken yet, consumed by Backward, or invalidated by Adam)
    static constexpr uint64_t kNoLoss = ~0ULL;
    uint64_t loss_serial_ = kNoLoss;
};
