// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 David Charles Liptak

#include "Training.h"
#include "Core.h"
#include "Kernels.h"
#include "Workers.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numbers>
#include <stdexcept>

namespace lcn {

// How the weights are stepped. These are fixed: they held up on every task
// tried, and the learning rate is what is left to choose.
namespace {
constexpr double kKeep = 0.9;        // running direction (Adam's beta1)
constexpr double kKeepShared = 0.999; // Adam's beta2, for the shared numbers
constexpr double kEps = 1e-8;        // and its eps
constexpr double kKeepSize = 0.99;   // usual gradient size per tap
constexpr double kEvenFloor = 0.02;  // least usual square, against the average
constexpr double kEvenSamples = 2000; // samples that the usual squares go back
// A mean square below this is taken as zero: it is near the smallest
// normal float, where -ffast-math arithmetic goes wrong.
constexpr double kLeastSquare = 1e-30;
}

// Bit-level finiteness test. std::isfinite is unreliable under -ffast-math
// (-ffinite-math-only lets the compiler fold it to true); the exponent-bits
// check cannot be optimized away.
static bool FiniteBits(float x)
{
    return (std::bit_cast<uint32_t>(x) & 0x7f800000u) != 0x7f800000u;
}

float CosineLR(float lr_max, float lr_min, int epoch, int num_epochs)
{
    if (num_epochs <= 1)
        return lr_max;
    if (epoch < 0)
        epoch = 0;
    if (epoch >= num_epochs)
        epoch = num_epochs - 1;

    const float progress =
        static_cast<float>(epoch) / static_cast<float>(num_epochs - 1);
    return lr_min + 0.5f * (lr_max - lr_min)
        * (1.f + std::cos(std::numbers::pi_v<float> * progress));
}

Training::Training(Core& core, const TrainingConfig& cfg)
    : core_(core), cfg_(cfg), lr_(cfg.lr)
{
    if (!FiniteBits(cfg.lr) || !(cfg.lr > 0.f))
        throw std::invalid_argument("Training::Training lr must be finite and > 0");
    if (!FiniteBits(cfg.lr_min_frac)
        || cfg.lr_min_frac < 0.f || cfg.lr_min_frac > 1.f)
        throw std::invalid_argument("Training::Training lr_min_frac must be [0..1]");
    if (cfg.lr_decay_epochs < 0)
        throw std::invalid_argument("Training::Training lr_decay_epochs must be >= 0");
}

float Training::Step(std::span<const float> inputs, std::span<const float> targets)
{
    return Run(inputs, targets, nullptr);
}

float Training::Gradient(std::span<const float> inputs,
                         std::span<const float> targets, std::span<float> grad)
{
    if (grad.size() != core_.w_.size() + core_.shared_.size())
        throw std::invalid_argument(
            "Training::Gradient grad must be Core::Weights().size() + "
            "Core::Shared().size() long");
    return Run(inputs, targets, grad.data());
}

float Training::Run(std::span<const float> inputs,
                    std::span<const float> targets, float* grad)
{
    const Shape& sh = core_.shape_;
    const size_t n = sh.n;
    if (inputs.empty() || inputs.size() % n != 0)
        throw std::invalid_argument(
            "Training: inputs must be one or more fields of N values");
    const size_t count = inputs.size() / n;
    if (targets.empty() || targets.size() % count != 0
        || targets.size() / count > n)
        throw std::invalid_argument(
            "Training: targets must be one target of 1 .. N values for each "
            "input field");
    const size_t width = targets.size() / count;

    // Everything that can run out of memory comes first, so that a call
    // that fails has changed neither the weights nor the step count.
    const size_t taps = sh.Taps();
    const size_t shared = core_.shared_.size();
    if (grad == nullptr && !ready_)
    {
        m_.Assign(core_.w_.size());
        square_.Assign(2 * sh.z_max * n);
        even_.Assign(2 * sh.z_max * n);
        size_.assign(taps, 0.0);
        per_size_.assign(taps, 0.f);
        shared_m_.assign(shared, 0.0);
        shared_v_.assign(shared, 0.0);
        std::fill_n(even_.data(), even_.size(), 1.f);
        ready_ = true;
    }
    if (count > room_)
    {
        room_ = 0;
        live_.Assign((sh.span + 1) * count * n);
        kept_.Assign((sh.z_max - 1) * count * n);
        room_ = count;
    }
    const size_t groups = sh.Groups();
    const size_t per_group = shared + taps + 1;
    sums_.assign(groups * per_group, 0.0);
    std::vector<double> total(per_group, 0.0);
    if (grad != nullptr)
    {
        // the taps that always read zero are skipped below
        std::fill_n(grad, core_.w_.size(), 0.f);
    }
    else
    {
        // The averages started from zero, t_ steps ago; the divisors make
        // up for that, as in Adam. At the first step no size is known
        // yet, and per_size_ stays 0: no neighbor weight moves.
        const auto done = static_cast<double>(t_);
        const double size_part = 1.0 - std::pow(kKeepSize, done);
        for (size_t j = 0; j < taps; ++j)
            per_size_[j] = (t_ > 0 && size_[j] > kLeastSquare)
                ? static_cast<float>(1.0 / std::sqrt(size_[j] / size_part)) : 0.f;
        // lr is a change of the weight; the starting scale turns it into
        // steps of the stored number
        rate_ = t_ == 0 ? 0.f : static_cast<float>(
            -static_cast<double>(lr_) * 32768.0 / static_cast<double>(core_.start_scale_)
            / (1.0 - std::pow(kKeep, done)));
    }

    Workers& workers = *core_.workers_;
    const size_t threads = workers.Size();
    Barrier barrier(threads);
    workers.Run([&](size_t t) {
        const size_t lo = sh.ShareStart(t, threads);
        const size_t hi = sh.ShareStart(t + 1, threads);
        size_t turn = 0;
        const std::function<void()> wait = [&] { barrier.Wait(++turn); };
        const auto live = [&](size_t i) {
            return live_.data() + (i % (sh.span + 1)) * room_ * n;
        };
        // history slot span - 1 is the input; nothing reads those before it
        const auto slot = [&](size_t i) -> const float* {
            return i + 1 == sh.span ? inputs.data() : live(i);
        };
        for (size_t z = 0; z < sh.z_max; ++z)
        {
            wait(); // a depth reads vertices that other threads wrote
            float* out = live(z + sh.span);
            ForwardDepth(sh, core_.w_.data(), core_.shared_.data(), z,
                         count, lo, hi, slot, out);
            if (z + 1 < sh.z_max)
                for (size_t s = 0; s < count; ++s)
                    for (size_t v = s * n + lo; v < s * n + hi; v += kChunk)
                        PackValues(kept_.data() + z * room_ * n + v, out + v);
        }
        wait(); // the way back reuses slots that others may still read
        Backward(inputs.data(), targets.data(), width, count, lo, hi, grad, wait);
    });

    // Add up the groups, in group order.
    for (size_t g = 0; g < groups; ++g)
        for (size_t j = 0; j < per_group; ++j)
            total[j] += sums_[g * per_group + j];
    const auto loss = static_cast<float>(total[per_group - 1]);
    if (grad != nullptr)
    {
        for (size_t j = 0; j < shared; ++j)
            grad[core_.w_.size() + j] = static_cast<float>(total[j]);
        return loss;
    }

    // The shared numbers get their step last: all vertices read them.
    ++t_;
    const auto step = static_cast<double>(t_);
    const double m_part = 1.0 - std::pow(kKeep, step);
    const double v_part = 1.0 - std::pow(kKeepShared, step);
    for (size_t j = 0; j < shared; ++j)
    {
        const double g = total[j];
        shared_m_[j] = kKeep * shared_m_[j] + (1.0 - kKeep) * g;
        shared_v_[j] = kKeepShared * shared_v_[j] + (1.0 - kKeepShared) * g * g;
        core_.shared_[j] -= static_cast<float>(
            static_cast<double>(lr_) * (shared_m_[j] / m_part)
            / (std::sqrt(shared_v_[j] / v_part) + kEps));
    }
    // What the batch says about the usual sizes counts from the next step.
    for (size_t j = 0; j < taps; ++j)
        size_[j] = kKeepSize * size_[j]
            + (1.0 - kKeepSize) * total[shared + j] / static_cast<double>(n);
    // One thread works out a whole field, so the sum is the same for any
    // number of threads.
    workers.Run([&](size_t t) {
        for (size_t j = t; j < 2 * sh.z_max; j += threads)
        {
            const float* __restrict sq = square_.data() + j * n;
            float* __restrict even = even_.data() + j * n;
            float sum = 0.f;
            for (size_t v = 0; v < n; ++v)
                sum += sq[v];
            const float mean = sum / static_cast<float>(n);
            if (!(mean > static_cast<float>(kLeastSquare)))
                continue;
            const float least = static_cast<float>(kEvenFloor) * mean;
            for (size_t v = 0; v < n; ++v)
                even[v] = std::sqrt(mean / (sq[v] + least));
        }
    });
    return loss;
}

const float* Training::Value(const float* inputs, size_t i, size_t s,
                             size_t v0, float* room) const
{
    const size_t n = core_.shape_.n;
    const size_t span = core_.shape_.span;
    if (i + 1 == span)
        return inputs + s * n + v0;
    UnpackValues(room, kept_.data() + (i - span) * room_ * n + s * n + v0);
    return room;
}

void Training::Backward(const float* inputs, const float* targets,
                        size_t width, size_t count, size_t lo, size_t hi,
                        float* grad,
                        const std::function<void()>& wait)
{
    const Shape& sh = core_.shape_;
    const size_t n = sh.n;
    const size_t span = sh.span;
    const int16_t* w = core_.w_.data();
    const float* shared = core_.shared_.data();
    // Depth z needs the gradients of slots z .. z + span, so span + 1 slots
    // are enough. A slot is cleared once its depth is done with it.
    const auto dslot = [&](size_t i) {
        return live_.data() + (i % (span + 1)) * room_ * n;
    };
    const auto kept = [&](size_t i) {
        return kept_.data() + (i - span) * room_ * n;
    };
    const size_t per_group = sums_.size() / sh.Groups();
    const size_t group_size = n / sh.Groups();
    const auto sums = [&](size_t v0) {
        return sums_.data() + v0 / group_size * per_group;
    };

    // The network's output is still in its slot. The errors replace it there;
    // vertices past the target's width, and all other slots, start at zero.
    const size_t top = sh.z_max + span - 1;
    for (size_t i = top - span; i <= top; ++i)
        for (size_t s = 0; s < count; ++s)
        {
            const size_t from = i == top ? std::clamp(width, lo, hi) : lo;
            std::fill(dslot(i) + s * n + from, dslot(i) + s * n + hi, 0.f);
        }
    for (size_t v0 = lo; v0 < std::min(hi, width); v0 += kChunk)
        for (size_t s = 0; s < count; ++s)
        {
            const float* y = targets + s * width + v0;
            float* d = dslot(top) + s * n + v0;
            const size_t m = std::min(kChunk, width - v0);
            float sum = 0.f;
            for (size_t i = 0; i < m; ++i)
            {
                d[i] -= y[i];
                sum += d[i] * d[i];
            }
            sums(v0)[per_group - 1] += 0.5 * static_cast<double>(sum);
        }

    // one chunk for every tap of one depth: first the weights as floats,
    // later the gradient
    alignas(64) float chunks[kMostTaps * kChunk];
    alignas(64) float room[kChunk]; // for Value
    const auto tap_chunk = [&](size_t axis, size_t k) {
        return chunks + (axis * span + k) * kChunk;
    };
    // reverse of Forward: depth z read slots z .. z+span-1, wrote slot z+span
    for (size_t z = sh.z_max; z-- > 0;)
    {
        float* inc = dslot(z + span);
        // the last depth wrote its sum raw, so it has no tanh' factor
        if (z + 1 < sh.z_max)
            for (size_t s = 0; s < count; ++s)
                for (size_t v0 = lo; v0 < hi; v0 += kChunk)
                {
                    float* __restrict d = inc + s * n + v0;
                    const float* __restrict y = Value(inputs, z + span, s, v0, room);
                    for (size_t i = 0; i < kChunk; ++i)
                        d[i] *= 1.f - y[i] * y[i];
                }
        wait(); // the pass below reads other threads' part of inc

        // First pass the gradient on to the slots this depth read, with the
        // weights still as Forward used them. Slot span-1 is the input: no
        // depth wrote it, so nothing needs its gradient.
        const size_t k0 = sh.FirstTap(z);
        const auto pass_on = [&](size_t v0, size_t first, size_t last) {
            for (size_t k = k0; k < span; ++k)
            {
                if (z + k < span)
                    continue;
                float* dsrc = dslot(z + k);
                for (size_t s = first; s < last; ++s)
                    AddScaled(dsrc + s * n + v0, inc + s * n + v0,
                              shared[sh.SelfOffset(z, k)]);
                for (size_t axis = 0; axis < sh.dim; ++axis)
                    for (size_t s = first; s < last; ++s)
                        AddTap<true>(dsrc + s * n + v0, tap_chunk(axis, k),
                                     inc + s * n, v0, size_t{1} << axis);
            }
        };
        for (size_t v0 = lo; v0 < hi; v0 += kChunk)
        {
            for (size_t axis = 0; axis < sh.dim; ++axis)
                for (size_t k = k0; k < span; ++k)
                    if (z + k >= span)
                        ReadWeights(
                            tap_chunk(axis, k),
                            w + sh.TapOffset(z, axis, k)
                                + NeighborChunk(v0, size_t{1} << axis),
                            shared[sh.Tap(z, axis, k)]);
            ForSampleGroups(count, [&](size_t first, size_t last) {
                pass_on(v0, first, last);
            });
        }
        wait(); // from here on the weights of this depth change
        if (grad == nullptr)
            Measure(z, inc, inputs, count, lo, hi);

        // Then the weights: the batch's gradient for the taps of one chunk
        // of vertices at a time, used at once. Each thread steps its own
        // vertices' weights.
        for (size_t v0 = lo; v0 < hi; v0 += kChunk)
        {
            float self_sums[kMostSpan] = {}; // the self-taps' gradients
            std::fill_n(chunks, sh.dim * span * kChunk, 0.f);
            ForSampleGroups(count, [&](size_t first, size_t last) {
                for (size_t k = k0; k < span; ++k)
                    for (size_t s = first; s < last; ++s)
                    {
                        const float* e = inc + s * n + v0;
                        // the self-tap and the short edges stay in this
                        // chunk: unpack it once
                        const float* own = Value(inputs, z + k, s, v0, room);
                        self_sums[k] += Dot(e, own);
                        size_t axis = 0;
                        for (; (size_t{1} << axis) < kChunk; ++axis)
                            AddTap<false>(tap_chunk(axis, k), e, own, 0,
                                          size_t{1} << axis);
                        for (; axis < sh.dim; ++axis)
                        {
                            const size_t at = s * n + (v0 ^ (size_t{1} << axis));
                            if (z + k + 1 == span)
                                AddProduct(tap_chunk(axis, k), e, inputs + at);
                            else
                                AddProduct(tap_chunk(axis, k), e, kept(z + k) + at);
                        }
                    }
            });
            for (size_t k = k0; k < span; ++k)
                sums(v0)[sh.SelfOffset(z, k)] += static_cast<double>(self_sums[k]);
            for (size_t axis = 0; axis < sh.dim; ++axis)
                for (size_t k = k0; k < span; ++k)
                {
                    const size_t tap = sh.Tap(z, axis, k);
                    const size_t at = tap * n + v0;
                    float* g = tap_chunk(axis, k);
                    // the scale's gradient, with the weights as Forward
                    // used them
                    float sum = 0.f;
                    for (size_t i = 0; i < kChunk; ++i)
                        sum += g[i] * static_cast<float>(w[at + i]);
                    sums(v0)[tap] += static_cast<double>(sum * kWeightUnit);
                    if (grad != nullptr)
                        std::copy_n(g, kChunk, grad + at);
                    else
                        sums(v0)[core_.shared_.size() + tap] +=
                            static_cast<double>(StepChunk(z, axis, k, v0, g));
                }
        }
        for (size_t s = 0; s < count; ++s)
            std::fill(inc + s * n + lo, inc + s * n + hi, 0.f);
    }
}

void Training::Measure(size_t z, const float* inc, const float* inputs,
                       size_t count, size_t lo, size_t hi)
{
    const size_t n = core_.shape_.n;
    // The first batch stands alone; later ones are averaged in, a large one
    // with more weight.
    const auto samples = static_cast<double>(count);
    const auto keep = static_cast<float>(
        t_ == 0 ? 0.0 : 1.0 - std::min(0.1, samples / kEvenSamples));
    const float part = (1.f - keep) / static_cast<float>(count);
    for (const bool values : {false, true})
    {
        float* __restrict sq =
            square_.data() + (z + (values ? core_.shape_.z_max : 0)) * n;
        for (size_t v = lo; v < hi; ++v)
            sq[v] *= keep;
        alignas(64) float room[kChunk];
        for (size_t v0 = lo; v0 < hi; v0 += kChunk)
            for (size_t s = 0; s < count; ++s)
            {
                const float* __restrict x = values
                    ? Value(inputs, z + core_.shape_.span - 1, s, v0, room)
                    : inc + s * n + v0;
                for (size_t i = 0; i < kChunk; ++i)
                    sq[v0 + i] += part * x[i] * x[i];
            }
    }
}

float Training::StepChunk(size_t z, size_t axis, size_t k, size_t v0,
                          float* __restrict g)
{
    const Shape& sh = core_.shape_;
    const size_t mask = size_t{1} << axis;
    const size_t tap = sh.Tap(z, axis, k);
    // Slot z + k is the newest input of depth z + k - (span - 1).
    const float* __restrict even_error = even_.data() + z * sh.n + v0;
    const float* __restrict even_value = even_.data()
        + (sh.z_max + z + k + 1 - sh.span) * sh.n + NeighborChunk(v0, mask);
    const size_t inside = mask < kChunk ? mask : 0;
    for (size_t i = 0; i < kChunk; ++i)
        g[i] *= even_error[i] * even_value[i ^ inside];
    const float squares = Dot(g, g);
    if (!(per_size_[tap] > 0.f))
        return squares;

    // A key of its own for every step, tap and chunk, whichever thread it
    // is on.
    RoundingNoise noise(core_.rng_seed_ + t_ * 0xD1342543DE82EF95ULL
                        + tap * 0xA0761D6478BD642FULL
                        + v0 * 0xE7037ED1A0B428DBULL);
    alignas(64) int32_t draws[kChunk];
    const size_t at = tap * sh.n + v0;
    noise.Fill(draws);
    Remember(m_.data() + at, g, per_size_[tap], static_cast<float>(kKeep), draws);
    noise.Fill(draws);
    // under a negative scale the stored number moves the other way
    Nudge(core_.w_.data() + at, g,
          core_.shared_[tap] < 0.f ? -rate_ : rate_, draws);
    return squares;
}

void Training::Reset()
{
    std::fill_n(m_.data(), m_.size(), int8_t{0});
    std::fill_n(square_.data(), square_.size(), 0.f);
    std::fill_n(even_.data(), even_.size(), 1.f);
    std::ranges::fill(size_, 0.0);
    std::ranges::fill(shared_m_, 0.0);
    std::ranges::fill(shared_v_, 0.0);
    t_ = 0;
    lr_ = cfg_.lr;
}

void Training::SetEpoch(int epoch, int num_epochs)
{
    const int decay_epochs = (cfg_.lr_decay_epochs > 0) ? cfg_.lr_decay_epochs : num_epochs;
    if (decay_epochs <= 0)
    {
        lr_ = cfg_.lr;
        return;
    }
    lr_ = CosineLR(cfg_.lr, cfg_.lr * cfg_.lr_min_frac, epoch, decay_epochs);
}

} // namespace lcn
