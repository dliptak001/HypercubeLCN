// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 David Charles Liptak

#pragma once

#include <cstdint>
#include <span>
#include <vector>

class Core;

/// @brief Knobs for @ref Training. All fixed at construction.
struct TrainingConfig
{
    float lr = 5e-3f;           ///< Adam step size; cosine peak. Finite, > 0.
    float lr_min_frac = 1.f;    ///< Floor = lr * lr_min_frac. In [0, 1]; 1 = constant.
    int lr_decay_epochs = 0;    ///< Cosine horizon. 0 = SetEpoch's num_epochs. >= 0.
    bool restore_best = false;  ///< Snapshot weights on a new low score; restore at end.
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
/// the activations that Forward left and the seed that Loss wrote.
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
/// One instance is not thread-safe for concurrent public calls.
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

    /// @brief Squared-error loss (0.5 * SSE) against the most recent
    /// Forward, and the gradient seed for @ref Backward.
    ///
    /// The target is in the same grid order as the input and goes through
    /// the Core's embedding. A target shorter than N covers grid indices
    /// 0 .. target.size()-1 only; every vertex holding a later grid index
    /// is a free hidden unit, unconstrained by the loss. Under None those
    /// are vertices target.size() .. N-1.
    /// @throws std::invalid_argument if @p target is empty or longer than N.
    float Loss(std::span<const float> target);

    /// @brief Pointer form of the full-width @ref Loss: @p target points
    /// at N floats in grid order.
    /// @throws std::invalid_argument if @p target is null.
    float Loss(const float* target);

    /// @brief Pointer form of @ref Loss: @p target points at
    /// @p target_count floats in grid order (grid indices 0 ..
    /// target_count-1). target_count == N is the full-width loss.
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
    ///         Backward without a fresh Loss would re-read a dirtied seed).
    void Backward();

    /// @brief Zero the accumulated gradient. Call at the start of each
    /// batch. Leaves the Adam moments, step count, and any pending loss
    /// seed untouched.
    void ZeroGrad();

    /// @brief Add an externally accumulated gradient into this instance's
    /// gradient, elementwise. The data-parallel merge: worker Trainings
    /// build private gradients (ZeroGrad / Loss / Backward on Cores built
    /// from the same CoreConfig and loaded with the master's weights), then
    /// one master accumulates each worker's @ref Grad and takes the single
    /// @ref Adam step.
    /// @throws std::invalid_argument if @p g is not @ref Grad().size() long.
    void AccumulateGrad(std::span<const float> g);

    /// @brief One bias-corrected Adam step on the accumulated gradient at
    /// the current rate @ref Lr. Does not clear the gradient.
    ///
    /// Mutates the weights, so any pending loss seed is invalidated: the
    /// next @ref Backward needs a fresh Core::Forward + @ref Loss
    /// (Core::LoadWeights and @ref RestoreBest invalidate the same way).
    void Adam();

    /// @brief Set the learning rate for @p epoch from @ref CosineLR,
    /// running from @c lr down to @c lr * lr_min_frac. Call once at the
    /// start of each epoch.
    ///
    /// The horizon is @c lr_decay_epochs when > 0, else @p num_epochs;
    /// epochs past it stay at the floor. A horizon <= 0 sets the rate to
    /// @c lr, and a horizon of 1 also stays at @c lr.
    void SetEpoch(int epoch, int num_epochs = 0);

    /// The learning rate the next @ref Adam step uses.
    [[nodiscard]] float Lr() const { return lr_; }

    /// @brief Forget everything learned about the run: the accumulated
    /// gradient, the Adam moments and step count, the learning rate (back
    /// to @c lr), and the best-weights snapshot. The Core's weights are
    /// left as they are.
    void Reset();

    /// @brief Report this epoch's score (lower is better). On a strict new
    /// low, snapshot the Core's weights with @p metric and @p epoch; ties
    /// keep the earlier epoch. Non-finite metrics are ignored. No-op when
    /// @c restore_best is false.
    void Observe(float metric, int epoch);

    /// @brief Write the best-weights snapshot back into the Core. No-op
    /// when @c restore_best is false or nothing has been snapshotted. The
    /// Adam moments are not rewound.
    void RestoreBest();

    /// True once @ref Observe has taken a snapshot.
    [[nodiscard]] bool HasBest() const { return !best_w_.empty(); }
    /// Epoch of the snapshot; -1 if none.
    [[nodiscard]] int BestEpoch() const { return best_epoch_; }
    /// Metric of the snapshot; +infinity if none.
    [[nodiscard]] float BestMetric() const { return best_metric_; }

    /// The accumulated gradient: same layout (depth, axis, tap, vertex)
    /// and length as Core::Weights().
    [[nodiscard]] const std::vector<float>& Grad() const { return dw_; }

    /// The configuration this instance was built with.
    [[nodiscard]] const TrainingConfig& Config() const { return cfg_; }

private:
    Core& core_;
    TrainingConfig cfg_;
    float lr_;                    // current rate, set by SetEpoch
    std::vector<float> dw_;       // gradient w.r.t. w_, summed over the batch
    std::vector<float> ds_;       // gradient w.r.t. each history slot; same shape as Core::s_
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
