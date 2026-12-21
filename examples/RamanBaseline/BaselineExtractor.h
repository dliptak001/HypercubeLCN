// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 David Charles Liptak

#pragma once

#include "Core.h"
#include "Embedding.h"
#include "Training.h"
#include "worker_pool.h"

#include <cstdint>
#include <cstdio>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <vector>

struct RamanSplit;

// IO geometry: every spectrum, label, and prediction is kN wide, in bin
// order. Core works in vertex order, so BaselineExtractor places that
// grid on the vertices itself with lcn_ex::Embedding (AxisGray: adjacent
// bins land on adjacent vertices) and undoes the placement on the way
// out. The cube itself may be larger (a wider CoreConfig); the spectrum
// then fills grid indices 0 .. kN-1, the rest of the grid is zero-fed and
// unconstrained by the loss, and the shape must put the spectrum on
// vertices 0 .. kN-1 (see NarrowConfig.h).
constexpr size_t kDim = 11;
constexpr size_t kN = size_t{1} << kDim;
constexpr int kEpochs = 250;
constexpr int kBatch = 24;
constexpr uint64_t kShuffleSeed = 1;

// Data-parallel training workers (worker_pool.h): each has a Core that
// borrows the main Core's weights (Core::CreateBorrowing) + a Training,
// and handles a strided share of every batch. The merge of
// their gradients and the single Adam step are shared out the same way
// (Training::StepPart). The same threads score a split
// (BaselineExtractor::PredictEach). 0 = half the logical CPUs (~physical
// cores on SMT machines). Training results are deterministic for a fixed
// value; a different value changes the float summation order. Scores do
// not depend on it.
//
// More threads are not reliably faster. Every thread works through the
// weights and its own gradient for each sample, so the threads compete
// for cache and memory. The 6-layer networks here are run on 8. The
// measurements that follow are from the earlier 8-layer networks, on a
// machine with 32 logical CPUs: the dim-11 run was fastest at 6 to 8
// threads (about a fifth faster than at 4) and slower again at 12 and
// 16; the dim-12 run was slower at 8 than at 4.
constexpr size_t kThreads = 8;

// The dim-11 baseline: one 2048-bin spectrum on the whole cube.
inline CoreConfig MakeCoreConfig()
{
    return CoreConfig{
        .dim = kDim,
        .seed = 934791766227647176,
        .z_max = 6,
        .gather_span = 4,
    };
}

/// @brief The grid the spectrum is laid out on, and how BaselineExtractor
/// places that grid on the cube's vertices.
struct GridConfig
{
    /// Row-major grid axes, slowest first. Empty means one axis of
    /// length N. Each axis is a power of two >= 2, and the product is N.
    /// HilbertGray also requires every axis to have the same size.
    std::vector<size_t> shape;
    /// How the grid is written onto vertices. AxisGray: grid neighbors
    /// land on cube neighbors. None: bin i on vertex i.
    lcn_ex::EmbeddingMode embed = lcn_ex::EmbeddingMode::AxisGray;
};

// The dim-11 baseline placement: AxisGray on one axis of kN, so adjacent
// bins are cube neighbors.
inline GridConfig MakeGridConfig()
{
    return GridConfig{
        .shape = {},
        .embed = lcn_ex::EmbeddingMode::AxisGray,
    };
}

/// Print one "embed: ..." line: the placement mode and the grid shape.
inline void PrintGridConfig(const GridConfig& grid)
{
    const char* mode =
        grid.embed == lcn_ex::EmbeddingMode::AxisGray      ? "axis_gray"
        : grid.embed == lcn_ex::EmbeddingMode::HilbertGray ? "hilbert_gray"
                                                           : "none";
    std::printf("embed: %s shape=", mode);
    for (size_t j = 0; j < grid.shape.size(); ++j)
        std::printf(j == 0 ? "%zu" : "x%zu", grid.shape[j]);
    std::printf("\n");
    std::fflush(stdout);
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
/// normalized values only, in vertex order: the extractor permutes the
/// input and the label onto the vertices (@ref GridConfig) before
/// Core::Forward and Training::Loss, and permutes the output back to bin
/// order in @ref Predict.
struct RamanSplit;

class BaselineExtractor
{
public:
    /// Called after every epoch with the training loss: the mean over
    /// spectra of 0.5 * SSE, in normalized units.
    /// Returns the metric fed to restore-best (lower wins); the Raman
    /// mains return eval RMSE in counts.
    using EpochTick = float (*)(int epoch, float train_loss);

    /// Same as BaselineExtractor(MakeCoreConfig(), MakeTrainConfig(),
    /// MakeGridConfig()).
    BaselineExtractor();
    /// @throws std::invalid_argument from Core, Training, or Embedding on
    ///         a bad config; if @p grid_cfg's shape does not multiply to
    ///         N; or if the placement does not put grid indices
    ///         0 .. kN-1 on vertices 0 .. kN-1 (Training::Loss masks a
    ///         vertex prefix, so the spectrum has to occupy one).
    /// @throws std::logic_error if the cube has fewer than kN vertices.
    BaselineExtractor(const CoreConfig& core_cfg, const TrainingConfig& train_cfg,
                      const GridConfig& grid_cfg);
    ~BaselineExtractor() = default;

    BaselineExtractor(const BaselineExtractor&) = delete;
    BaselineExtractor& operator=(const BaselineExtractor&) = delete;
    BaselineExtractor(BaselineExtractor&&) = delete;
    BaselineExtractor& operator=(BaselineExtractor&&) = delete;

    [[nodiscard]] size_t Dim() const { return core_->Dim(); }
    [[nodiscard]] size_t N() const { return core_->N(); }
    [[nodiscard]] const CoreConfig& core_config() const { return core_cfg_; }
    [[nodiscard]] const TrainingConfig& train_config() const { return train_cfg_; }
    /// The placement, with an empty shape already replaced by one axis
    /// of length N.
    [[nodiscard]] const GridConfig& grid_config() const { return grid_cfg_; }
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

    /// @brief Predict every spectrum of @p split on the worker threads
    /// (kThreads) and hand each result to @p sink(i, baseline), where
    /// the baseline is kN raw counts in bin order, valid only during
    /// the call. Each prediction equals what @ref Predict returns.
    ///
    /// @p sink runs on the worker threads, once per spectrum, several
    /// at the same time and in no fixed order: it must only touch
    /// per-spectrum storage (for example entry i of a result vector).
    /// @throws std::invalid_argument on an inconsistent split; whatever
    ///         @p sink throws.
    void PredictEach(const RamanSplit& split,
                     const std::function<void(size_t, std::span<const float>)>& sink);

    /// Number of worker threads that @ref Train and @ref PredictEach
    /// use. Starts them if they are not running yet.
    [[nodiscard]] size_t Threads();
    /// How many of those threads are pinned to a fast core of their own
    /// (see worker_pool.h): all of them or none.
    [[nodiscard]] size_t PinnedThreads();

    [[nodiscard]] bool HasBest() const { return train_->HasBest(); }
    [[nodiscard]] int BestEpoch() const { return train_->BestEpoch(); }
    [[nodiscard]] float BestMetric() const { return train_->BestMetric(); }

    /// @brief Write @p path_stem + ".w": format LCN3, recording dim,
    /// z_max, gather_span, and the placement (embed and shape) before the
    /// weights. Written to a temporary file and renamed, so a crash never
    /// leaves half a file.
    void SaveWeights(const std::string& path_stem) const;

    /// @brief Load @p path_stem + ".w" into the current Core.
    /// @throws std::runtime_error if the file is missing, truncated, an
    ///         older format (LCN2 does not record the placement), or was
    ///         saved under a different dim, z_max, gather_span, embed, or
    ///         shape.
    void LoadWeights(const std::string& path_stem);

private:
    CoreConfig core_cfg_{};
    TrainingConfig train_cfg_{};
    std::unique_ptr<Core> core_;
    std::unique_ptr<Training> train_;
    GridConfig grid_cfg_{};             // shape resolved: never empty
    // Bin order <-> vertex order. Transform before Forward and Loss,
    // InverseTransform on the output.
    lcn_ex::Embedding embedding_;

    // One per thread, for Train and PredictEach. Built on first use and
    // kept, so scoring after every epoch reuses the training threads.
    struct Worker
    {
        std::unique_ptr<Core> core;      // borrows core_'s weights
        std::unique_ptr<Training> train; // only during Train
        std::vector<float> grid;  // bin order, N wide; tail past kN stays zero
        std::vector<float> x;     // input, vertex order
        std::vector<float> y;     // label, vertex order
        std::vector<float> back;  // output put back in bin order, N wide
        std::vector<float> pred;  // prediction in raw counts, kN wide
        float loss_sum = 0.f;
    };
    void EnsureWorkers();
    std::vector<Worker> workers_;
    std::unique_ptr<lcn_ex::WorkerPool> pool_;
};
