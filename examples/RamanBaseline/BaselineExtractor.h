// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 David Charles Liptak

#pragma once

#include "Core.h"
#include "Training.h"

#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

struct RamanSplit;

// IO geometry: every spectrum, label, and prediction is kN wide, in bin
// order. The Core's embedding places that grid on the vertices (AxisGray:
// adjacent bins land on adjacent vertices). The cube itself may be larger
// (a wider CoreConfig); the spectrum then fills grid indices 0 .. kN-1,
// the rest of the grid is zero-fed and unconstrained by the loss, and the
// shape must keep the spectrum on one subcube (see NarrowConfig.h).
constexpr size_t kDim = 11;
constexpr size_t kN = size_t{1} << kDim;
constexpr int kEpochs = 100;
constexpr int kBatch = 48;
constexpr uint64_t kShuffleSeed = 1;

// Data-parallel training workers (worker_pool.h): each owns a Core clone
// + Training and handles a strided share of every batch; the master
// merges gradients and takes the single Adam step. 0 = half the logical
// CPUs (~physical cores on SMT machines). Results are deterministic for a
// fixed value; a different value changes the float summation order.
constexpr size_t kThreads = 0;

// The dim-11 baseline: one 2048-bin spectrum on the whole cube, AxisGray
// so adjacent bins are cube neighbors (shape unset = one axis of kN).
inline CoreConfig MakeCoreConfig()
{
    return CoreConfig{
        .dim = kDim,
        .seed = 934791766227647176,
        .z_max = 8,
        .gather_span = 4,
        .tanh_last = false,
        .embed = EmbeddingMode::AxisGray
    };
}

inline TrainingConfig MakeTrainConfig()
{
    return TrainingConfig{
        .lr = 5e-3f,
        .lr_min_frac = 0.05f, // 1 = constant.
        .lr_decay_epochs = 0, // 0 = the num_epochs Train passes (kEpochs)
        .restore_best = true,
        .beta1 = 0.9f,
        .beta2 = 0.999f,
        .eps = 1e-8f,
    };
}

/// @brief Raman baseline extraction with one LCN: spectrum in, baseline
/// out, both kN bins in raw counts.
///
/// Each spectrum is normalized to [-1, 1] by its own min/max
/// (RamanNorm); the label uses the spectrum's min/max, and the
/// prediction is mapped back with it. The network works on the
/// normalized values only.
class BaselineExtractor
{
public:
    /// Called after every epoch with the training loss: the mean over
    /// spectra of 0.5 * SSE, in normalized units.
    /// Returns the metric fed to restore-best (lower wins); the Raman
    /// mains return eval RMSE in counts.
    using EpochTick = float (*)(int epoch, float train_loss);

    /// Same as BaselineExtractor(MakeCoreConfig(), MakeTrainConfig()).
    BaselineExtractor();
    /// @throws std::invalid_argument from Core or Training on a bad config.
    /// @throws std::logic_error if the cube has fewer than kN vertices.
    BaselineExtractor(const CoreConfig& core_cfg, const TrainingConfig& train_cfg);
    ~BaselineExtractor() = default;

    BaselineExtractor(const BaselineExtractor&) = delete;
    BaselineExtractor& operator=(const BaselineExtractor&) = delete;
    BaselineExtractor(BaselineExtractor&&) = delete;
    BaselineExtractor& operator=(BaselineExtractor&&) = delete;

    [[nodiscard]] size_t Dim() const { return core_->Dim(); }
    [[nodiscard]] size_t N() const { return core_->N(); }
    [[nodiscard]] const CoreConfig& core_config() const { return core_cfg_; }
    [[nodiscard]] const TrainingConfig& train_config() const { return train_cfg_; }
    [[nodiscard]] Core& core() { return *core_; }
    [[nodiscard]] const Core& core() const { return *core_; }

    /// @brief Train for kEpochs on @p split, batch kBatch, shuffled with
    /// kShuffleSeed, then restore the best epoch if restore_best is on.
    ///
    /// A tail that cannot fill a batch is dropped each epoch. The loss is
    /// over the kN bins only; on a larger cube the remaining grid cells
    /// are zero-fed and unconstrained. Without @p tick the restore-best
    /// metric is the training loss.
    /// @throws std::invalid_argument on an empty or inconsistent split.
    void Train(const RamanSplit& split, EpochTick tick = nullptr);

    /// @brief Predict the baseline (raw counts, bin order) for one
    /// spectrum (raw counts, bin order). Both spans are kN long.
    /// @throws std::invalid_argument if either span is not kN long.
    void Predict(std::span<const float> spectrum, std::span<float> baseline);

    [[nodiscard]] bool HasBest() const { return train_->HasBest(); }
    [[nodiscard]] int BestEpoch() const { return train_->BestEpoch(); }
    [[nodiscard]] float BestMetric() const { return train_->BestMetric(); }

    /// @brief Write @p path_stem + ".w": format LCN3, recording dim,
    /// z_max, gather_span, embed, and shape before the weights. Written
    /// to a temporary file and renamed, so a crash never leaves half a file.
    void SaveWeights(const std::string& path_stem) const;

    /// @brief Load @p path_stem + ".w" into the current Core.
    /// @throws std::runtime_error if the file is missing, truncated, an
    ///         older format (LCN2 does not record the embedding), or was
    ///         saved under a different dim, z_max, gather_span, embed, or
    ///         shape.
    void LoadWeights(const std::string& path_stem);

private:
    CoreConfig core_cfg_{};
    TrainingConfig train_cfg_{};
    std::unique_ptr<Core> core_;
    std::unique_ptr<Training> train_;
    // Grid index (spectrum bin, or a free cell past kN) held by vertex v.
    // Predict uses it to put the vertex-order output back in bin order.
    std::vector<uint32_t> bin_of_vertex_;
};
