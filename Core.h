// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 David Charles Liptak

#pragma once

#include <cstdint>
#include <memory>
#include <span>
#include <vector>

/// @brief Settings for @ref Core. All fixed at construction.
struct CoreConfig
{
    /// Hypercube dimension; N = 2^dim vertices. Must be in [4, 24].
    size_t dim = 8;
    /// Seed for the initial weight draw: each weight is close to normal,
    /// with mean 0 and standard deviation 1 / sqrt(dim * gather_span), and
    /// never beyond 6 standard deviations. dim * gather_span is how many
    /// neighbor values one vertex reads at one depth. A seed gives the same
    /// weights on every compiler and platform.
    uint64_t seed = 934791766227647176;
    /// Number of depths (layers). 0 = use dim, else must be >= 2. Each
    /// depth moves information at most one cube edge. So dim depths are
    /// the fewest at which a vertex's output depends on the input of the
    /// opposite vertex.
    size_t z_max = 0;
    /// Lookback window: each depth reads the gather_span most recently
    /// written fields (the input counts as one). Must be in [2, 6].
    size_t gather_span = 3;
};

class Training;

/// @brief The network: a locally connected net on a Boolean hypercube.
///
/// Owns the weights and runs the forward pass: one length-N field in,
/// one length-N field out, both indexed by vertex address. Each of the
/// z_max depths writes a new length-N field. At depth z, vertex v sums,
/// over every axis and every field in the lookback window, its own
/// weight times the value its cube neighbor v XOR (1 << axis) has in
/// that field. The fields in the window are numbered by tap: tap 0 is
/// the oldest, tap gather_span - 1 the one written last. To that sum it
/// adds the self-tap: its own value in each of those fields, times one
/// learned number per depth and tap that all vertices share. Every depth
/// but the last applies tanh.
/// The last depth writes the raw sum, and its field is the output, so
/// the output is not confined to (-1, 1). For a confined output, apply
/// tanh to @ref Output yourself.
///
/// REQUIRED: every input value must be in [-1, 1]. Scaling is the
/// caller's responsibility: scale the inputs into that range and the
/// targets to match, and convert the output back. Nothing here scales,
/// clips or checks the values; inputs outside the range raise no error,
/// and the network learns less well.
///
/// Which vertex holds which piece of the caller's data is the caller's
/// choice: entry v of the input is vertex v, and the cube's edges are
/// the only locality the network has.
///
/// The neighbor weights are private to each vertex. Only the self-tap
/// numbers, gather_span of them per depth, are shared across vertices.
/// Nothing is shared across depths.
///
/// One instance is not thread-safe for concurrent public calls. A Core
/// made by @ref CreateBorrowing may run on another thread than the Core
/// it borrows from, as long as nothing changes the weights meanwhile.
class Core
{
    friend class Training;

public:
    /// @brief Validate @p cfg, allocate state, and draw initial weights.
    /// @throws std::invalid_argument if @c dim is not in [4, 24],
    ///         resolved @c z_max is < 2 or so large the weight count
    ///         overflows, or @c gather_span is not in [2, 6].
    /// @throws std::bad_alloc (or std::length_error) if the state or weight
    ///         buffers do not fit in memory (large @c dim / @c z_max /
    ///         @c gather_span).
    static std::unique_ptr<Core> Create(const CoreConfig& cfg)
    {
        return std::unique_ptr<Core>(new Core(cfg));
    }

    /// @brief A Core of @p owner's shape that reads @p owner's weights
    /// instead of holding its own.
    ///
    /// It has its own activations and output, so it can run @ref Forward
    /// (and a Training bound to it can run Loss and Backward) on another
    /// thread, as long as nothing changes the weights at the same time.
    /// Data-parallel training uses one per thread: no thread keeps or
    /// copies a set of weights of its own. Its next Forward sees whatever
    /// the owner's weights are by then.
    ///
    /// @p owner must outlive the returned Core. If @p owner borrows too,
    /// both read the same weights. @ref LoadWeights on the returned Core
    /// throws, and so do Training::Adam, Training::BeginStep and a
    /// Training::RestoreBest that has weights to write.
    static std::unique_ptr<Core> CreateBorrowing(const Core& owner)
    {
        return std::unique_ptr<Core>(new Core(owner, Borrow{}));
    }

    Core(const Core&) = delete;
    Core& operator=(const Core&) = delete;
    Core(Core&&) = delete;
    Core& operator=(Core&&) = delete;

    /// @brief Run the forward pass on one length-N input field.
    ///
    /// Every value MUST be in [-1, 1]. The caller scales it; the range is
    /// not checked. Entry v of the field is the input to vertex v. The
    /// result is available from @ref Output until the next Forward. A
    /// Training::Loss taken before this call no longer counts: a new
    /// Training::Loss must follow before the next Training::Backward.
    /// @throws std::invalid_argument if @p input_field is not length N.
    void Forward(std::span<const float> input_field);

    /// @brief Pointer form of @ref Forward. @p input_field must point at
    /// N floats, all in [-1, 1]; neither is checked.
    /// @throws std::invalid_argument if @p input_field is null.
    void Forward(const float* input_field);

    /// @brief Output field of the most recent @ref Forward: entry v is
    /// vertex v. Length N; zeros before the first call. Overwritten by
    /// the next Forward.
    [[nodiscard]] const std::vector<float>& Output() const { return o_; }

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

    /// The resolved configuration (z_max = 0 already replaced by dim).
    [[nodiscard]] CoreConfig Config() const
    {
        return CoreConfig{.dim = dim_, .seed = rng_seed_, .z_max = z_max_,
                          .gather_span = gather_span_};
    }

    /// @brief All weights: first the neighbor weights, packed depth, axis,
    /// tap, vertex (vertex fastest), then the self-tap numbers, packed
    /// depth, tap. Length (N * dim + 1) * gather_span * z_max.
    ///
    /// Taps that read the zero slots before the input (depth z, tap k
    /// with z + k < gather_span - 1) always see zero, so their gradient
    /// is zero and they keep their initial values.
    ///
    /// On a Core made by @ref CreateBorrowing, these are the owner's.
    [[nodiscard]] const std::vector<float>& Weights() const
    {
        return owner_ ? owner_->w_ : w_;
    }

    /// @brief Replace all weights (e.g. from a file or another Core).
    /// A Training::Loss taken before this call no longer counts: the
    /// next Training::Backward needs a fresh Forward + Loss taken against
    /// the new weights. The current @ref Output is left as it was.
    /// @throws std::invalid_argument if @p weights is not exactly
    ///         @ref Weights().size() long, or this Core borrows its
    ///         weights (@ref CreateBorrowing).
    void LoadWeights(std::span<const float> weights);

    /// @brief Pointer form of @ref LoadWeights.
    /// @throws std::invalid_argument if @p data is null, @p count
    ///         is not @ref Weights().size(), or this Core borrows its
    ///         weights.
    void LoadWeights(const float* data, size_t count);

private:
    /// Base of the N-float table for (depth z, axis, tap k). Weights are
    /// stored depth, axis, tap, vertex so this table is contiguous and the
    /// vertex loop in Forward and Backward runs over adjacent floats.
    [[nodiscard]] size_t TapOffset(size_t z, size_t axis, size_t k) const
    {
        return ((z * dim_ + axis) * gather_span_ + k) * n_;
    }

    /// Where the self-tap number for (depth z, tap k) is: after all the
    /// neighbor weights.
    [[nodiscard]] size_t SelfOffset(size_t z, size_t k) const
    {
        return TapOffset(z_max_, 0, 0) + z * gather_span_ + k;
    }

    /// dst[v] += a[v] * b[v ^ mask] for every vertex v: one tap of one
    /// axis in Forward, and that tap's weight gradient in Backward.
    /// @p dst must not overlap @p a or @p b. @p mask is one bit below
    /// @p n, and @p n is a power of two, at least 16.
    static void AddAxis(float* dst, const float* a, const float* b,
                        size_t n, size_t mask);

    /// dst[v] += a[v ^ mask] * b[v ^ mask] for every vertex v: one tap's
    /// share of the gradient of the field it read, in Backward. Same
    /// rules as @ref AddAxis.
    static void AddAxisSwapped(float* dst, const float* a, const float* b,
                               size_t n, size_t mask);

    /// dst[v] += scale * src[v] for every vertex v: one self-tap in
    /// Forward, and its share of the gradient of the field it read in
    /// Backward. @p dst must not overlap @p src.
    static void AddScaled(float* dst, const float* src, float scale, size_t n);

    /// Sum of a[v] * b[v] over every vertex v: the gradient of one
    /// self-tap number.
    static float Dot(const float* a, const float* b, size_t n);

    explicit Core(const CoreConfig& cfg);
    struct Borrow {};
    Core(const Core& owner, Borrow);

    // Bumped by Forward and LoadWeights (and by Training::Adam). Training
    // records it at Loss and Backward checks it: the stale-gradient guard.
    uint64_t forward_serial_ = 0;
    // Bumped whenever this Core's own weights change (LoadWeights, a
    // Training step). Forward records the count of the Core that holds
    // the weights (this one, or the owner) and Training::Backward checks
    // it, so a gradient is never built from activations that predate a
    // weight change.
    uint64_t weights_serial_ = 0;
    uint64_t seen_weights_serial_ = 0;  // weights_serial_ at the last Forward
    // The Core whose weights this one reads; null when it holds its own.
    const Core* owner_ = nullptr;
    // Where Forward and Backward read the weights: w_, or the owner's.
    const float* wp_ = nullptr;
    uint64_t rng_seed_ = 0;
    size_t dim_ = 0;
    size_t n_ = 0;                  // 2^dim_
    size_t z_max_ = 0;              // depths; z runs 0 .. z_max_-1
    size_t gather_span_ = 0;
    // History stack, z_max_ + gather_span_ slots of N floats. Slots
    // 0 .. span-2 stay zero; slot span-1 is the input; depth z
    // reads slots z .. z+span-1 and writes slot z+span. The last slot is
    // the output.
    std::vector<float> s_;
    std::vector<float> w_;          // laid out as Weights() says; empty when borrowing
    std::vector<float> o_;          // copy of the last slot of s_
};
