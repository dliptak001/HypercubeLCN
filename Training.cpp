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
    : core_(core), cfg_(cfg), lr_(cfg.lr),
      best_metric_(std::numeric_limits<float>::infinity())
{
    if (!FiniteBits(cfg.lr) || !(cfg.lr > 0.f))
        throw std::invalid_argument("Training::Training lr must be finite and > 0");
    if (!FiniteBits(cfg.lr_min_frac)
        || cfg.lr_min_frac < 0.f || cfg.lr_min_frac > 1.f)
        throw std::invalid_argument("Training::Training lr_min_frac must be [0..1]");
    if (cfg.lr_decay_epochs < 0)
        throw std::invalid_argument("Training::Training lr_decay_epochs must be >= 0");
    if (!FiniteBits(cfg.beta1) || !(cfg.beta1 >= 0.f) || !(cfg.beta1 < 1.f))
        throw std::invalid_argument("Training::Training beta1 must be [0..1)");
    if (!FiniteBits(cfg.beta2) || !(cfg.beta2 >= 0.f) || !(cfg.beta2 < 1.f))
        throw std::invalid_argument("Training::Training beta2 must be [0..1)");
    if (!FiniteBits(cfg.eps) || !(cfg.eps > 0.f))
        throw std::invalid_argument("Training::Training eps must be finite and > 0");
}

float Training::Step(std::span<const float> inputs, std::span<const float> targets)
{
    return Run(inputs, targets, nullptr);
}

float Training::Gradient(std::span<const float> inputs,
                         std::span<const float> targets, std::span<float> grad)
{
    if (grad.size() != core_.w_.size())
        throw std::invalid_argument(
            "Training::Gradient grad must be Core::Weights().size() long");
    return Run(inputs, targets, grad.data());
}

float Training::Run(std::span<const float> inputs,
                    std::span<const float> targets, float* grad)
{
    const lcn::Shape& sh = core_.shape_;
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
    if (grad == nullptr && v_.size() == 0)
    {
        m_.Assign(core_.w_.size());
        v_.Assign(core_.w_.size());
    }
    if (count > room_)
    {
        room_ = 0;
        s_.Assign((sh.z_max + 1) * count * n);
        ds_.Assign((sh.span + 1) * count * n);
        room_ = count;
    }
    const size_t groups = sh.Groups();
    const size_t per_group = sh.z_max * sh.span + 1;
    sums_.assign(groups * per_group, 0.0);
    const size_t selves = per_group - 1; // self-tap numbers
    std::vector<float> self_grad(selves);
    if (grad != nullptr)
    {
        // the taps that always read zero are skipped below
        std::fill_n(grad, core_.w_.size(), 0.f);
    }
    else
    {
        const auto step = static_cast<float>(t_ + 1);
        bc1_ = 1.f - std::pow(cfg_.beta1, step);
        bc2_ = 1.f - std::pow(cfg_.beta2, step);
    }

    lcn::Workers& workers = *core_.workers_;
    const size_t threads = workers.Size();
    lcn::Barrier barrier(threads);
    workers.Run([&](size_t t) {
        const size_t lo = sh.ShareStart(t, threads);
        const size_t hi = sh.ShareStart(t + 1, threads);
        size_t turn = 0;
        const std::function<void()> wait = [&] { barrier.Wait(++turn); };
        // history slot i; the zero slots before the input are not kept
        const auto slot = [&](size_t i) {
            return s_.data() + (i + 1 - sh.span) * room_ * n;
        };
        for (size_t s = 0; s < count; ++s)
            std::copy_n(inputs.data() + s * n + lo, hi - lo,
                        slot(sh.span - 1) + s * n + lo);
        lcn::WithChunk(sh.dim, [&](auto chunk) {
            constexpr size_t C = decltype(chunk)::value;
            for (size_t z = 0; z < sh.z_max; ++z)
            {
                wait(); // a depth reads vertices that other threads wrote
                lcn::ForwardDepth<C>(sh, core_.w_.data(), z, count, lo, hi, slot);
            }
            Backward<C>(targets.data(), width, count, lo, hi, grad, wait);
        });
    });

    // Add up the groups, in group order. The self-taps get their step last:
    // all vertices share them.
    double loss = 0.0;
    for (size_t j = 0; j < per_group; ++j)
    {
        double sum = 0.0;
        for (size_t g = 0; g < groups; ++g)
            sum += sums_[g * per_group + j];
        if (j < selves)
            self_grad[j] = static_cast<float>(sum);
        else
            loss = sum;
    }
    const size_t at = sh.SelfOffset(0, 0);
    if (grad != nullptr)
        std::ranges::copy(self_grad, grad + at);
    else
    {
        Adam(at, self_grad.data(), selves);
        ++t_;
    }
    return static_cast<float>(loss);
}

template <size_t C>
void Training::Backward(const float* targets, size_t width, size_t count,
                        size_t lo, size_t hi, float* grad,
                        const std::function<void()>& wait)
{
    const lcn::Shape& sh = core_.shape_;
    const size_t n = sh.n;
    const size_t span = sh.span;
    const float* w = core_.w_.data();
    const auto slot = [&](size_t i) {
        return s_.data() + (i + 1 - span) * room_ * n;
    };
    // Depth z needs the gradients of slots z .. z + span, so span + 1 slots
    // are enough. A slot is cleared once its depth is done with it.
    const auto dslot = [&](size_t i) {
        return ds_.data() + (i % (span + 1)) * room_ * n;
    };
    const size_t per_group = sh.z_max * span + 1;
    const size_t group_size = n / sh.Groups();
    const auto sums = [&](size_t v0) {
        return sums_.data() + v0 / group_size * per_group;
    };

    for (size_t i = 0; i <= span; ++i)
        for (size_t s = 0; s < count; ++s)
            std::fill(dslot(i) + s * n + lo, dslot(i) + s * n + hi, 0.f);
    // The loss, and the output errors the way back starts from. Vertices
    // past the target's width keep a zero.
    const size_t top = sh.z_max + span - 1;
    for (size_t v0 = lo; v0 < std::min(hi, width); v0 += C)
        for (size_t s = 0; s < count; ++s)
        {
            const float* o = slot(top) + s * n + v0;
            const float* y = targets + s * width + v0;
            float* d = dslot(top) + s * n + v0;
            const size_t m = std::min(C, width - v0);
            float sum = 0.f;
            for (size_t i = 0; i < m; ++i)
            {
                d[i] = o[i] - y[i];
                sum += d[i] * d[i];
            }
            sums(v0)[per_group - 1] += 0.5 * static_cast<double>(sum);
        }

    // the gradient for one chunk of every tap of one depth; dim is at most
    // 24 and the lookback 6
    alignas(64) float chunk_grad[24 * 6 * C];
    const auto tap_grad = [&](size_t axis, size_t k) {
        return chunk_grad + (axis * span + k) * C;
    };
    // reverse of Forward: depth z read slots z .. z+span-1, wrote slot z+span
    for (size_t z = sh.z_max; z-- > 0;)
    {
        float* inc = dslot(z + span);
        // the last depth wrote its sum raw, so it has no tanh' factor
        if (z + 1 < sh.z_max)
            for (size_t s = 0; s < count; ++s)
            {
                float* __restrict d = inc + s * n;
                const float* __restrict y = slot(z + span) + s * n;
                for (size_t v = lo; v < hi; ++v)
                    d[v] *= 1.f - y[v] * y[v];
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
                    lcn::AddScaled<C>(dsrc + s * n + v0, inc + s * n + v0,
                                      w[sh.SelfOffset(z, k)]);
                for (size_t axis = 0; axis < sh.dim; ++axis)
                {
                    const float* wv = w + sh.TapOffset(z, axis, k);
                    for (size_t s = first; s < last; ++s)
                        lcn::AddTap<C, true>(dsrc + s * n + v0, wv,
                                             inc + s * n, v0, size_t{1} << axis);
                }
            }
        };
        for (size_t v0 = lo; v0 < hi; v0 += C)
            lcn::ForSampleGroups(count, [&](size_t first, size_t last) {
                pass_on(v0, first, last);
            });
        wait(); // from here on the weights of this depth change

        // Then the weights: the batch's gradient for the taps of one chunk
        // of vertices at a time, used at once. Each thread steps its own
        // vertices' weights.
        for (size_t v0 = lo; v0 < hi; v0 += C)
        {
            for (size_t k = k0; k < span; ++k)
            {
                const float* src = slot(z + k);
                float sum = 0.f;
                for (size_t s = 0; s < count; ++s)
                    sum += lcn::Dot<C>(inc + s * n + v0, src + s * n + v0);
                sums(v0)[z * span + k] += static_cast<double>(sum);
            }
            std::fill_n(tap_grad(0, 0), sh.dim * span * C, 0.f);
            lcn::ForSampleGroups(count, [&](size_t first, size_t last) {
                for (size_t axis = 0; axis < sh.dim; ++axis)
                    for (size_t k = k0; k < span; ++k)
                    {
                        const float* src = slot(z + k);
                        for (size_t s = first; s < last; ++s)
                            lcn::AddTap<C, false>(tap_grad(axis, k),
                                                  inc + s * n + v0, src + s * n,
                                                  v0, size_t{1} << axis);
                    }
            });
            for (size_t axis = 0; axis < sh.dim; ++axis)
                for (size_t k = k0; k < span; ++k)
                {
                    const size_t at = sh.TapOffset(z, axis, k) + v0;
                    if (grad != nullptr)
                        std::copy_n(tap_grad(axis, k), C, grad + at);
                    else
                        Adam(at, tap_grad(axis, k), C);
                }
        }
        for (size_t s = 0; s < count; ++s)
            std::fill(inc + s * n + lo, inc + s * n + hi, 0.f);
    }
}

void Training::Adam(size_t at, const float* __restrict g, size_t n)
{
    const float lr = lr_;
    const float b1 = cfg_.beta1;
    const float b2 = cfg_.beta2;
    const float eps = cfg_.eps;
    const float bc1 = bc1_;
    const float bc2 = bc2_;
    float* __restrict w = core_.w_.data() + at;
    float* __restrict ms = m_.data() + at;
    float* __restrict vs = v_.data() + at;
    for (size_t i = 0; i < n; ++i)
    {
        const float m = b1 * ms[i] + (1.f - b1) * g[i];
        ms[i] = m;
        float v = b2 * vs[i] + (1.f - b2) * g[i] * g[i];
        // Treat a second moment too small to be a normal float as zero.
        // -ffast-math turns the square root below into a fast
        // approximation that is wrong for such values and would make
        // the weight NaN. On the main thread the toolchain's fast-math
        // start-up code already zeroes them; other threads, and other
        // toolchains, do not. The step is the same either way: a root
        // this small adds nothing to eps.
        if (v < std::numeric_limits<float>::min())
            v = 0.f;
        vs[i] = v;
        w[i] -= lr * (m / bc1) / (std::sqrt(v / bc2) + eps);
    }
}

void Training::Reset()
{
    std::fill_n(m_.data(), m_.size(), 0.f);
    std::fill_n(v_.data(), v_.size(), 0.f);
    t_ = 0;
    lr_ = cfg_.lr;
    best_w_.clear();
    best_metric_ = std::numeric_limits<float>::infinity();
    best_epoch_ = -1;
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

void Training::Observe(float metric, int epoch)
{
    if (!cfg_.restore_best)
        return;
    if (!FiniteBits(metric))
        return;
    if (!(metric < best_metric_))
        return;
    const auto w = core_.Weights();
    best_w_.assign(w.begin(), w.end()); // copy first: if it throws, metric and epoch are unchanged
    best_metric_ = metric;
    best_epoch_ = epoch;
}

void Training::RestoreBest()
{
    if (!cfg_.restore_best || best_w_.empty())
        return;
    core_.LoadWeights(best_w_);
}
