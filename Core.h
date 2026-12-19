// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 David Charles Liptak

#pragma once

#include "Embedding.h"

#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <vector>

/// @brief Knobs for @ref Core. All fixed at construction.
struct CoreConfig
{
    /// Hypercube dimension; N = 2^dim vertices. Must be in [4, 24].
    size_t dim = 8;
    /// Seed for the initial weight draw: each weight is normal with mean 0
    /// and standard deviation 1 / sqrt(dim * gather_span), the fan-in of
    /// one vertex at one depth.
    uint64_t seed = 934791766227647176;
    /// Number of depths (layers). 0 = use dim, else must be >= 2. Each
    /// depth moves information one cube edge, so z_max = 2 is the first
    /// depth at which a vertex can see its own input (out and back), and
    /// z_max = dim reaches the antipodal vertex.
    size_t z_max = 0;
    /// Lookback window: each depth reads the gather_span most recently
    /// written fields (the input counts as one). Must be in [2, 6].
    size_t gather_span = 2;
    /// If true, the last depth applies tanh like every other depth,
    /// confining the output to (-1, 1). Default false: the last depth
    /// writes the raw accumulator — what squared-error training wants,
    /// even against ±1 targets (tanh only reaches ±1 asymptotically).
    bool tanh_last = false;
    /// Row-major grid axes for the input field. Empty means one axis of
    /// length N. Each axis is a power of two >= 2, and the product is N.
    /// HilbertGray also requires every axis to have the same size.
    std::vector<size_t> shape;
    /// How that grid is written onto vertices. Default AxisGray: grid
    /// neighbors land on cube neighbors. None is the identity, for a field
    /// that is already in vertex order.
    EmbeddingMode embed = EmbeddingMode::AxisGray;
};

class Training;

/// @brief The network: a locally connected net on a Boolean hypercube.
///
/// Owns the weights and runs the forward pass: one length-N field in,
/// one length-N field out. The input is a row-major grid;
/// @ref CoreConfig::embed writes it onto vertices. Each of the z_max
/// depths then writes a new length-N field. At depth z, vertex v sums,
/// over every axis and every tap k in the lookback window, its own
/// weight times the value its cube neighbor v XOR (1 << axis) held k
/// fields back. A vertex never reads its own value directly. Every depth
/// applies tanh, except the last when @ref CoreConfig::tanh_last is
/// false. The last depth's field is the output, in vertex order.
///
/// Weights are private to each vertex: nothing is shared across vertices
/// or depths.
///
/// One instance is not thread-safe for concurrent public calls.
class Core
{
    friend class Training;

public:
    /// @brief Validate @p cfg, allocate state, and draw initial weights.
    /// @throws std::invalid_argument if @c dim is not in [4, 24],
    ///         resolved @c z_max is < 2 or so large the weight count
    ///         overflows, @c gather_span is not in [2, 6], @c shape does
    ///         not multiply to N, or the embedding rejects the
    ///         configuration (unknown mode, an axis not a power of two
    ///         >= 2, or HilbertGray with unequal axes).
    /// @throws std::bad_alloc (or std::length_error) if the state or weight
    ///         buffers do not fit in memory (large @c dim / @c z_max /
    ///         @c gather_span).
    static std::unique_ptr<Core> Create(const CoreConfig& cfg)
    {
        return std::unique_ptr<Core>(new Core(cfg));
    }

    Core(const Core&) = delete;
    Core& operator=(const Core&) = delete;
    Core(Core&&) = delete;
    Core& operator=(Core&&) = delete;

    /// @brief Run the forward pass on one length-N input field.
    ///
    /// The field is in row-major grid order. The embedding writes it onto
    /// vertices before the first depth; None leaves the order unchanged.
    /// The result, in vertex order, is available from @ref Output until
    /// the next Forward. Also invalidates any pending Training loss seed:
    /// a Training::Loss must follow before the next Training::Backward.
    /// @throws std::invalid_argument if @p input_field is not length N.
    void Forward(std::span<const float> input_field);

    /// @brief Pointer form of @ref Forward. @p input_field must point at
    /// N floats in grid order; the length cannot be checked.
    /// @throws std::invalid_argument if @p input_field is null.
    void Forward(const float* input_field);

    /// @brief Output field of the most recent @ref Forward, in vertex
    /// order. Length N; zeros before the first call. Overwritten by the
    /// next Forward.
    ///
    /// Entry v belongs to grid index @ref GridIndexOfVertex()[v]; under
    /// None, to grid index v.
    [[nodiscard]] const std::vector<float>& Output() const { return o_; }

    /// @brief Grid index held by each vertex under this Core's embedding.
    /// Length N; empty for None, where grid index and vertex coincide.
    /// To map @ref Output to grid order: grid[table[v]] = Output()[v].
    [[nodiscard]] std::span<const uint32_t> GridIndexOfVertex() const noexcept
    {
        return embedding_->GridIndexOfVertex();
    }

    /// Hypercube dimension.
    [[nodiscard]] size_t Dim() const { return dim_; }
    /// Field length, 2^dim.
    [[nodiscard]] size_t N() const { return n_; }
    /// Seed the initial weights were drawn from.
    [[nodiscard]] uint64_t Seed() const { return rng_seed_; }
    /// Number of depths, with z_max = 0 already resolved to dim.
    [[nodiscard]] size_t ZMax() const { return z_max_; }
    /// Lookback window width.
    [[nodiscard]] size_t GatherSpan() const { return gather_span_; }
    /// Whether the last depth applies tanh.
    [[nodiscard]] bool TanhLast() const { return tanh_last_; }

    /// The resolved configuration (z_max = 0 already replaced by dim,
    /// empty shape already replaced by one axis of length N).
    [[nodiscard]] CoreConfig Config() const
    {
        return CoreConfig{.dim = dim_, .seed = rng_seed_, .z_max = z_max_,
                          .gather_span = gather_span_, .tanh_last = tanh_last_,
                          .shape = shape_, .embed = embed_};
    }

    /// @brief All weights, packed depth, axis, tap, vertex (vertex
    /// fastest). Length N * dim * gather_span * z_max.
    ///
    /// Taps that read the zero slots before the input (depth z, tap k
    /// with z + k < gather_span - 1) always see zero, so their gradient
    /// is zero and they keep their initial values.
    [[nodiscard]] const std::vector<float>& Weights() const { return w_; }

    /// @brief Replace all weights (e.g. from a snapshot or a file).
    /// Invalidates any pending Training loss seed: the next
    /// Training::Backward needs a fresh Forward + Loss taken against the
    /// new weights. The current @ref Output is left as it was.
    /// @throws std::invalid_argument if @p weights is not exactly
    ///         @ref Weights().size() long.
    void LoadWeights(std::span<const float> weights);

    /// @brief Pointer form of @ref LoadWeights.
    /// @throws std::invalid_argument if @p data is null or @p count
    ///         is not @ref Weights().size().
    void LoadWeights(const float* data, size_t count);

private:
    /// Base of the N-float table for (depth z, axis, tap k). Weights are
    /// stored depth, axis, tap, vertex so this table is contiguous and the
    /// vertex loop in Forward and Backward runs over adjacent floats.
    [[nodiscard]] size_t TapOffset(size_t z, size_t axis, size_t k) const
    {
        return ((z * dim_ + axis) * gather_span_ + k) * n_;
    }

    explicit Core(const CoreConfig& cfg);

    // Bumped by Forward and LoadWeights (and by Training::Adam). Training
    // records it at Loss and Backward checks it: the stale-gradient guard.
    uint64_t forward_serial_ = 0;
    uint64_t rng_seed_ = 0;
    size_t dim_ = 0;
    size_t n_ = 0;                  // 2^dim_
    size_t z_max_ = 0;              // depths; z runs 0 .. z_max_-1
    size_t gather_span_ = 0;
    bool tanh_last_ = false;
    EmbeddingMode embed_ = EmbeddingMode::AxisGray;
    std::vector<size_t> shape_;     // resolved: never empty
    std::optional<Embedding> embedding_; // always set once the constructor
                                         // returns; optional only so it can
                                         // be built after shape_ is checked
    // History stack, z_max_ + gather_span_ slots of N floats. Slots
    // 0 .. span-2 stay zero; slot span-1 is the embedded input; depth z
    // reads slots z .. z+span-1 and writes slot z+span. The last slot is
    // the output.
    std::vector<float> s_;
    std::vector<float> w_;          // depth, axis, tap, vertex
    std::vector<float> o_;          // copy of the last slot of s_
};
