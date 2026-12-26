// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 David Charles Liptak

#include "Core.h"
#include "Kernels.h"
#include "Rng.h"
#include "Workers.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <random>
#include <stdexcept>

static_assert(sizeof(size_t) >= 8,
              "HypercubeLCN requires a 64-bit build: the weight-count "
              "arithmetic (N * dim * span * z_max) overflows 32-bit size_t");

namespace lcn {

Core::Core(const CoreConfig& cfg) : rng_seed_(cfg.seed), pin_(cfg.pin_threads)
{
    if (cfg.dim < 7 || cfg.dim > kMostDim)
        throw std::invalid_argument("Core::Core dim must be [7..18]");
    const size_t z_max = cfg.z_max == 0 ? cfg.dim : cfg.z_max;
    if (z_max < 2)
        throw std::invalid_argument("Core::Core z_max must be >= 2");
    if (cfg.gather_span < 2 || cfg.gather_span > 6)
        throw std::invalid_argument("Core::Core gather_span must be [2..6]");
    shape_ = {.dim = cfg.dim, .n = size_t{1} << cfg.dim, .z_max = z_max,
              .span = cfg.gather_span};
    static_assert(kMostDim == 18);
    // per_depth <= (2^18 * 18 + 1) * 6 fits easily; z_max is the only factor
    // that could wrap the weight count and silently shrink the buffers
    const size_t per_depth = (shape_.n * shape_.dim + 1) * shape_.span;
    if (z_max > std::numeric_limits<size_t>::max() / per_depth)
        throw std::invalid_argument(
            "Core::Core z_max too large (weight count overflows size_t)");
    o_.assign(shape_.n, 0.f);
    w_.Assign(shape_.Taps() * shape_.n);
    shared_.assign(shape_.Taps() + shape_.Selves(), 0.f);
    // The draws, and the products with powers of two, are exact; the one
    // rounding of each result is the last thing done to it. So a seed gives
    // the same weights on every compiler. The standard deviation comes from
    // integer steps (PortableInvSqrt): 1.0 / std::sqrt may be replaced by an
    // approximation under fast-math.
    std::mt19937_64 rng(rng_seed_);
    const double sd = PortableInvSqrt(shape_.dim * shape_.span);
    static_assert(kWeightStart == 512);
    start_scale_ = static_cast<float>(sd * 64.0); // 512 stands for sd
    int16_t* w = w_.data();
    for (size_t i = 0; i < w_.size(); ++i)
        w[i] = static_cast<int16_t>(std::floor(RngNormal(rng) * 512.0 + 0.5));
    std::fill_n(shared_.data(), shape_.Taps(), start_scale_);
    for (size_t i = shape_.Taps(); i < shared_.size(); ++i)
        shared_[i] = static_cast<float>(RngNormal(rng) * sd);
    const size_t threads =
        cfg.threads == 0 ? Workers::DefaultCount() : cfg.threads;
    workers_ = std::make_unique<Workers>(
        std::min(threads, shape_.MostThreads()), pin_);
}

Core::~Core() = default;

size_t Core::Threads() const { return workers_->Size(); }

size_t Core::PinnedThreads() const { return workers_->Pinned(); }

void Core::LoadWeights(std::span<const int16_t> weights,
                       std::span<const float> shared)
{
    if (weights.size() != w_.size() || shared.size() != shared_.size())
        throw std::invalid_argument("Core::LoadWeights size mismatch");
    std::ranges::copy(weights, w_.data());
    std::ranges::copy(shared, shared_.data());
}

void Core::Forward(std::span<const float> input_field)
{
    if (input_field.size() != shape_.n)
        throw std::invalid_argument("Core::Forward input_field must be length N");
    Forward(input_field, o_);
}

void Core::Forward(std::span<const float> inputs, std::span<float> outputs)
{
    const size_t n = shape_.n;
    if (inputs.empty() || inputs.size() % n != 0)
        throw std::invalid_argument(
            "Core::Forward inputs must be one or more fields of N values");
    if (outputs.size() != inputs.size())
        throw std::invalid_argument(
            "Core::Forward outputs must be as long as inputs");

    // Samples go through in groups: enough of them to use each weight many
    // times once it is in cache, few enough to keep the memory small.
    constexpr size_t kGroup = 16;
    const size_t total = inputs.size() / n;
    const size_t slots = shape_.span + 1;
    const size_t room = std::min(total, kGroup);
    if (room > s_room_)
    {
        s_room_ = 0;
        s_.Assign(slots * room * n);
        s_room_ = room;
    }
    const size_t threads = workers_->Size();
    const auto slot = [this, slots](size_t i) {
        return s_.data() + (i % slots) * s_room_ * shape_.n;
    };
    Barrier barrier(threads);
    workers_->Run([&](size_t t) {
        const size_t lo = shape_.ShareStart(t, threads);
        const size_t hi = shape_.ShareStart(t + 1, threads);
        size_t turn = 0;
        for (size_t first = 0; first < total; first += room)
        {
            const size_t count = std::min(room, total - first);
            float* in = slot(shape_.span - 1);
            for (size_t s = 0; s < count; ++s)
                std::copy_n(inputs.data() + (first + s) * n + lo, hi - lo,
                            in + s * n + lo);
            for (size_t z = 0; z < shape_.z_max; ++z)
            {
                // a depth reads its neighbors' vertices in the slots before
                // it: all of those must be finished
                barrier.Wait(++turn);
                ForwardDepth(shape_, w_.data(), shared_.data(), z, count,
                             lo, hi, slot, slot(z + shape_.span));
            }
            const float* out = slot(shape_.z_max + shape_.span - 1);
            for (size_t s = 0; s < count; ++s)
                std::copy_n(out + s * n + lo, hi - lo,
                            outputs.data() + (first + s) * n + lo);
            // the next group overwrites slots that others may still read
            barrier.Wait(++turn);
        }
    });
}

} // namespace lcn
