// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 David Charles Liptak

#pragma once

#include "AlignedBlock.h"
#include "Shape.h"

#include <cstdint>
#include <memory>
#include <span>
#include <vector>

namespace lcn {

/// @brief Settings for @ref Core. All fixed at construction.
struct CoreConfig
{
    /// Hypercube dimension; N = 2^dim vertices. Must be in [7, 24].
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
    /// Threads that @ref Core::Forward and Training::Step run on. 1 = the
    /// calling thread, 0 = half the logical processors. Results are the
    /// same for any number. A small cube uses fewer than asked for: dim 8
    /// or less runs on one, and larger ones on at most N / 128.
    size_t threads = 1;
    /// On Windows, on a processor that mixes fast and slow cores, tie each
    /// thread to a fast core of its own. That keeps run times steady. It
    /// takes the same cores every time, so leave it off if several networks
    /// run at once. Ignored if there are fewer fast cores than threads, and
    /// everywhere else.
    bool pin_threads = false;
};

class Training;
class Workers;

/// @brief The network: a locally connected net on a Boolean hypercube.
///
/// Owns the weights and the threads, and runs the forward pass: one
/// length-N field in, one length-N field out, both indexed by vertex
/// address. Each of the z_max depths writes a new length-N field. At
/// depth z, vertex v sums, over every axis and every field in the
/// lookback window, its own weight times the value its cube neighbor
/// v XOR (1 << axis) has in that field. The fields in the window are
/// numbered by tap: tap 0 is the oldest, tap gather_span - 1 the one
/// written last. To that sum it adds the self-tap: its own value in each
/// of those fields, times one learned number per depth and tap that all
/// vertices share. Every depth but the last applies tanh.
/// The last depth writes the raw sum, and its field is the output, so
/// the output is not confined to (-1, 1). For a confined output, apply
/// tanh to @ref Output yourself.
///
/// REQUIRED: every input value must be in [-1, 1]. Scaling is the
/// caller's responsibility: scale the inputs into that range and the
/// targets to match, and convert the output back. Nothing here scales,
/// clips or checks the values; inputs outside the range raise no error,
/// and the network can learn poorly.
///
/// Which vertex holds which piece of the caller's data is the caller's
/// choice: entry v of the input is vertex v, and the cube's edges are
/// the only locality the network has.
///
/// The neighbor weights are private to each vertex. The self-tap numbers,
/// gather_span of them per depth, and the scales described below are shared
/// across vertices. Nothing is shared across depths.
///
/// A neighbor weight is stored in two bytes, as a whole number from -32767
/// to 32767. All vertices share one scale for each depth, axis and tap: the
/// weight is scale * stored / 32768. The scales are trained too.
///
/// The threads are inside: set CoreConfig::threads and call from one
/// thread. One instance is not thread-safe for concurrent public calls.
/// Separate instances share nothing.
class Core
{
    friend class Training;

public:
    /// @brief Validate @p cfg, allocate state, and draw initial weights.
    /// @throws std::invalid_argument if @c dim is not in [7, 24],
    ///         resolved @c z_max is < 2 or so large the weight count
    ///         overflows, or @c gather_span is not in [2, 6].
    /// @throws std::bad_alloc (or std::length_error) if the state or weight
    ///         buffers do not fit in memory (large @c dim / @c z_max /
    ///         @c gather_span).
    /// @throws std::system_error if the threads cannot be started.
    static std::unique_ptr<Core> Create(const CoreConfig& cfg)
    {
        return std::unique_ptr<Core>(new Core(cfg));
    }

    ~Core();
    Core(const Core&) = delete;
    Core& operator=(const Core&) = delete;
    Core(Core&&) = delete;
    Core& operator=(Core&&) = delete;

    /// @brief Run the forward pass on one length-N input field.
    ///
    /// Every value MUST be in [-1, 1]. The caller scales it; the range is
    /// not checked. Entry v of the field is the input to vertex v. The
    /// result is available from @ref Output until the next call of this
    /// form.
    /// @throws std::invalid_argument if @p input_field is not length N.
    /// @throws std::bad_alloc as the form below does.
    void Forward(std::span<const float> input_field);

    /// @brief Run the forward pass on many fields. Much faster than one
    /// call for each.
    ///
    /// @p inputs holds the fields one after another, N floats each, every
    /// value in [-1, 1] (not checked). @p outputs receives the output
    /// fields in the same order; it must not overlap @p inputs. @ref Output
    /// is left as it was.
    /// @throws std::invalid_argument if @p inputs is empty or not a whole
    ///         number of fields, or @p outputs is not the same length.
    /// @throws std::bad_alloc if the memory for the fields does not fit. It
    ///         is taken by the first call, and again by a call with more
    ///         fields, up to 16.
    void Forward(std::span<const float> inputs, std::span<float> outputs);

    /// @brief Output field of the most recent one-field @ref Forward:
    /// entry v is vertex v. Length N; zeros before the first call.
    /// Overwritten by the next one.
    [[nodiscard]] const std::vector<float>& Output() const { return o_; }

    /// Hypercube dimension.
    [[nodiscard]] size_t Dim() const { return shape_.dim; }
    /// Field length, 2^dim.
    [[nodiscard]] size_t N() const { return shape_.n; }
    /// Seed the initial weights were drawn from.
    [[nodiscard]] uint64_t Seed() const { return rng_seed_; }
    /// Number of depths, with z_max = 0 already resolved to dim.
    [[nodiscard]] size_t ZMax() const { return shape_.z_max; }
    /// Lookback window width.
    [[nodiscard]] size_t GatherSpan() const { return shape_.span; }

    /// Threads in use, after the limits on CoreConfig::threads.
    [[nodiscard]] size_t Threads() const;
    /// How many of them are tied to a fast core (CoreConfig::pin_threads).
    [[nodiscard]] size_t PinnedThreads() const;

    /// The resolved configuration: z_max and threads as in use, not 0.
    [[nodiscard]] CoreConfig Config() const
    {
        return CoreConfig{.dim = shape_.dim, .seed = rng_seed_,
                          .z_max = shape_.z_max, .gather_span = shape_.span,
                          .threads = Threads(), .pin_threads = pin_};
    }

    /// @brief The stored neighbor weights, packed depth, axis, tap, vertex
    /// (vertex fastest). Length N * dim * gather_span * z_max.
    ///
    /// What a stored value stands for depends on its scale; see @ref Shared.
    /// Taps that read the zero slots before the input (depth z, tap k
    /// with z + k < gather_span - 1) always see zero, so their gradient
    /// is zero and they keep their initial values.
    ///
    /// The view stays valid for the life of the Core, and always shows the
    /// current weights.
    [[nodiscard]] std::span<const int16_t> Weights() const
    {
        return {w_.data(), w_.size()};
    }

    /// @brief The numbers all vertices share: first the scales of the
    /// neighbor weights, packed depth, axis, tap, then the self-tap
    /// numbers, packed depth, tap. Length (dim + 1) * gather_span * z_max.
    ///
    /// @ref Weights and this are the whole network: save both. The view
    /// stays valid, as that of @ref Weights does.
    [[nodiscard]] std::span<const float> Shared() const { return shared_; }

    /// @brief Replace the whole network by another one's @ref Weights and
    /// @ref Shared (e.g. from a file). The current @ref Output is left as
    /// it was.
    /// @throws std::invalid_argument if either is not exactly as long as
    ///         this Core's own. Nothing has changed then.
    void LoadWeights(std::span<const int16_t> weights,
                     std::span<const float> shared);

private:
    explicit Core(const CoreConfig& cfg);

    Shape shape_;
    uint64_t rng_seed_ = 0;
    bool pin_ = false;
    AlignedBlock<int16_t> w_;       // laid out as Weights() says
    std::vector<float> shared_;     // laid out as Shared() says
    float start_scale_ = 0.f;       // every scale at the start
    // The span + 1 history slots Forward needs at any one time, reused in
    // turn, with room for s_room_ samples in each. Grown when first needed.
    AlignedBlock<float> s_;
    size_t s_room_ = 0;
    std::vector<float> o_;          // output of the last one-field Forward
    std::unique_ptr<Workers> workers_;
};

} // namespace lcn
