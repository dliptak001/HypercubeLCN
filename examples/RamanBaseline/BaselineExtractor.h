// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 David Charles Liptak

#pragma once

#include "Core.h"
#include "Embedding.h"
#include "Training.h"

#include <cstdint>
#include <cstdio>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <vector>

struct RamanNorm;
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
constexpr int kEpochs = 350;
constexpr int kBatch = 24;
constexpr uint64_t kShuffleSeed = 1;

// Threads that the network trains and scores on (CoreConfig::threads).
// The library shares the cube's vertices out between them, so the results
// are the same for any number.
constexpr size_t kThreads = 8;

// The dim-11 baseline: one 2048-bin spectrum on the whole cube.
inline lcn::CoreConfig MakeCoreConfig()
{
    return lcn::CoreConfig{
        .dim = kDim,
        .seed = 4,
        .z_max = 6,
        .gather_span = 4,
        .threads = kThreads,
        .pin_threads = true, // steady run times on mixed fast/slow cores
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

inline lcn::TrainingConfig MakeTrainConfig()
{
    return lcn::TrainingConfig{
        .lr = 1e-2f,
        .lr_min_frac = 0.01f, // 1 = constant.
        .lr_decay_epochs = 0, // 0 = the num_epochs Train passes (kEpochs)
        .restore_best = true,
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
/// Core::Forward and Training::Step, and permutes the output back to bin
/// order in @ref Predict.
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
    ///         0 .. kN-1 on vertices 0 .. kN-1 (a target narrower
    ///         than N covers the first vertices, so the spectrum has to
    ///         sit there).
    /// @throws std::logic_error if the cube has fewer than kN vertices.
    BaselineExtractor(const lcn::CoreConfig& core_cfg,
                      const lcn::TrainingConfig& train_cfg,
                      const GridConfig& grid_cfg);
    ~BaselineExtractor() = default;

    BaselineExtractor(const BaselineExtractor&) = delete;
    BaselineExtractor& operator=(const BaselineExtractor&) = delete;
    BaselineExtractor(BaselineExtractor&&) = delete;
    BaselineExtractor& operator=(BaselineExtractor&&) = delete;

    [[nodiscard]] size_t Dim() const { return core_->Dim(); }
    [[nodiscard]] size_t N() const { return core_->N(); }
    [[nodiscard]] const lcn::CoreConfig& core_config() const { return core_cfg_; }
    [[nodiscard]] const lcn::TrainingConfig& train_config() const
    {
        return train_cfg_;
    }
    /// The placement, with an empty shape already replaced by one axis
    /// of length N.
    [[nodiscard]] const GridConfig& grid_config() const { return grid_cfg_; }
    [[nodiscard]] lcn::Core& core() { return *core_; }
    [[nodiscard]] const lcn::Core& core() const { return *core_; }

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

    /// @brief Predict every spectrum of @p split, many at a time, and hand
    /// each result to @p sink(i, baseline), in order. The baseline is kN
    /// raw counts in bin order, valid only during the call. Each
    /// prediction equals what @ref Predict returns.
    /// @throws std::invalid_argument on an inconsistent split; whatever
    ///         @p sink throws.
    void PredictEach(const RamanSplit& split,
                     const std::function<void(size_t, std::span<const float>)>& sink);

    [[nodiscard]] bool HasBest() const { return train_->HasBest(); }
    [[nodiscard]] int BestEpoch() const { return train_->BestEpoch(); }
    [[nodiscard]] float BestMetric() const { return train_->BestMetric(); }

    /// @brief Write @p path_stem + ".w": format LCN5, recording dim,
    /// z_max, gather_span, and the placement (embed and shape) before the
    /// weights, two bytes each, and the shared numbers. Written to a temporary file and renamed, so a crash never
    /// leaves half a file.
    void SaveWeights(const std::string& path_stem) const;

    /// @brief Load @p path_stem + ".w" into the current Core.
    /// @throws std::runtime_error if the file is missing, truncated, an
    ///         older format, or was saved under a different dim, z_max,
    ///         gather_span, embed, or shape.
    void LoadWeights(const std::string& path_stem);

private:
    /// Put one spectrum or label (kN raw counts, bin order) through @p nrm
    /// and onto the vertices. @p x is the start of the result in vertex
    /// order: all N of it, or just the first kN, which hold every bin.
    void ToVertices(const RamanNorm& nrm, std::span<const float> bins,
                    std::span<float> x);
    /// Turn one output field (N wide, vertex order) into kN raw counts in
    /// bin order.
    void ToBins(const RamanNorm& nrm, std::span<const float> output,
                std::span<float> baseline);

    lcn::CoreConfig core_cfg_{};
    lcn::TrainingConfig train_cfg_{};
    std::unique_ptr<lcn::Core> core_;
    std::unique_ptr<lcn::Training> train_;
    GridConfig grid_cfg_{};             // shape resolved: never empty
    // Bin order <-> vertex order. Transform on inputs and labels,
    // InverseTransform on the output.
    lcn_ex::Embedding embedding_;
    std::vector<float> grid_;           // scratch, N wide, bin order
    std::vector<float> field_;          // scratch, N wide, vertex order
};
