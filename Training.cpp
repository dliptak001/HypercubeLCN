// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 David Charles Liptak

#include "Training.h"
#include "Core.h"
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

    dw_.assign(core_.Weights().size(), 0.f);
    ds_.assign(core_.s_.size(), 0.f);
    // a borrowing Core is never stepped, so it needs no Adam moments
    if (core_.owner_ == nullptr)
    {
        m_.assign(core_.Weights().size(), 0.f);
        v_.assign(core_.Weights().size(), 0.f);
    }
}

float Training::Loss(std::span<const float> target)
{
    if (target.empty() || target.size() > core_.n_)
        throw std::invalid_argument("Training::Loss target must be 1 .. N values");
    return Loss(target.data(), target.size());
}

float Training::Loss(const float* target)
{
    return Loss(target, core_.n_);
}

float Training::Loss(const float* target, size_t target_count)
{
    if (target == nullptr)
        throw std::invalid_argument("Training::Loss target is null");
    const size_t n = core_.n_;
    if (target_count == 0 || target_count > n)
        throw std::invalid_argument("Training::Loss target_count must be 1 .. N");

    loss_serial_ = core_.forward_serial_;
    std::ranges::fill(ds_, 0.f);
    const size_t base = (core_.z_max_ + core_.gather_span_ - 1) * n;
    float sum = 0.f;
    for (size_t v = 0; v < target_count; ++v)
    {
        const float d = core_.o_[v] - target[v];
        ds_[base + v] = d;
        sum += d * d;
    }
    return 0.5f * sum;
}

void Training::Backward()
{
    // Stale-gradient guard: the loss seed and the activations in s_ must
    // come from the same Forward, or the gradient is wrong with no error.
    // kNoLoss also rejects a second Backward without a fresh Loss (the
    // pass below dirties ds_, so the seed is single-use). A serial of 0
    // means no Forward has run: a Loss taken then recorded that same 0.
    if (core_.forward_serial_ == 0 || loss_serial_ != core_.forward_serial_)
        throw std::invalid_argument(
            "Training::Backward requires an unconsumed Loss against the "
            "most recent Core::Forward");
    // The weights must still be the ones the last Forward read. A Loss
    // taken after a weight change passes the check above, and a
    // borrowing Core is never told that its owner's weights changed.
    const Core& holder = core_.owner_ ? *core_.owner_ : core_;
    if (holder.weights_serial_ != core_.seen_weights_serial_)
        throw std::invalid_argument(
            "Training::Backward: the weights changed since the last "
            "Core::Forward");

    const size_t n = core_.n_;
    const size_t dim = core_.dim_;
    const size_t span = core_.gather_span_;
    const float* s = core_.s_.data();
    const float* w = core_.wp_;
    float* ds = ds_.data();
    float* dw = dw_.data();

    // reverse of Forward: depth z read slots z .. z+span-1, wrote slot z+span
    for (size_t z = core_.z_max_; z-- > 0;)
    {
        float* inc = ds + (z + span) * n;
        // the last depth wrote its sum raw, so it has no tanh' factor
        if (z + 1 < core_.z_max_)
        {
            const float* y = s + (z + span) * n;
            for (size_t v = 0; v < n; ++v)
                inc[v] *= (1.f - y[v] * y[v]);
        }

        // Tap k read slot z+k. Slots below span-1 are the zero padding:
        // the taps that read them have a zero dw, so skip them, as
        // Forward does.
        const size_t k0 = (z + 1 < span) ? span - 1 - z : 0;
        // the self-tap: all vertices share its number, so their gradients
        // add up
        for (size_t k = k0; k < span; ++k)
        {
            const size_t off = core_.SelfOffset(z, k);
            dw[off] += Core::Dot(inc, s + (z + k) * n, n);
            // slot span-1 is the input: nothing reads its ds (see below)
            if (z + k >= span)
                Core::AddScaled(ds + (z + k) * n, inc, w[off], n);
        }
        for (size_t axis = 0; axis < dim; ++axis)
        {
            const size_t mask = size_t{1} << axis;
            for (size_t k = k0; k < span; ++k)
            {
                const float* src = s + (z + k) * n;
                float* dwv = dw + core_.TapOffset(z, axis, k);
                // dwv[v] += inc[v] * src[v ^ mask]
                Core::AddAxis(dwv, inc, src, n, mask);
                // Slot span-1 is the input. No depth wrote it, so nothing
                // reads its ds: only the weight gradient is needed.
                if (z + k < span)
                    continue;
                const float* wv = w + core_.TapOffset(z, axis, k);
                float* dsrc = ds + (z + k) * n;
                // dsrc[v ^ mask] += inc[v] * wv[v], indexed by destination
                Core::AddAxisSwapped(dsrc, inc, wv, n, mask);
            }
        }
    }

    loss_serial_ = kNoLoss; // seed consumed; next Backward needs a new Loss
}

void Training::ZeroGrad()
{
    std::ranges::fill(dw_, 0.f);
}

void Training::AccumulateGrad(std::span<const float> g)
{
    if (g.size() != dw_.size())
        throw std::invalid_argument(
            "Training::AccumulateGrad gradient must be Grad().size() long");
    for (size_t i = 0; i < dw_.size(); ++i)
        dw_[i] += g[i];
}

void Training::Reset()
{
    std::ranges::fill(dw_, 0.f);
    std::ranges::fill(m_, 0.f);
    std::ranges::fill(v_, 0.f);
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
    best_w_ = core_.Weights(); // copy first: if it throws, metric and epoch are unchanged
    best_metric_ = metric;
    best_epoch_ = epoch;
}

void Training::RestoreBest()
{
    if (!cfg_.restore_best || best_w_.empty())
        return;
    core_.LoadWeights(best_w_.data(), best_w_.size());
}

void Training::Adam()
{
    BeginStep();
    AdamRange(0, dw_.size());
}

void Training::BeginStep()
{
    // stepping the weights makes the activations in s_ stale relative to
    // them; force a fresh Forward + Loss before the next Backward
    if (core_.owner_ != nullptr)
        throw std::invalid_argument(
            "Training: cannot step a Core that borrows its weights");
    ++core_.forward_serial_;
    ++core_.weights_serial_;
    loss_serial_ = kNoLoss;
    ++t_;
}

void Training::StepPart(std::span<const std::span<const float>> grads,
                        size_t part, size_t parts)
{
    if (part >= parts)
        throw std::invalid_argument("Training::StepPart part must be below parts");
    if (core_.owner_ != nullptr)
        throw std::invalid_argument(
            "Training: cannot step a Core that borrows its weights");
    if (t_ == 0)
        throw std::invalid_argument("Training::StepPart needs BeginStep first");
    for (const std::span<const float> g : grads)
    {
        if (g.size() != dw_.size())
            throw std::invalid_argument(
                "Training::StepPart gradient must be Grad().size() long");
        // this call overwrites dw_ before it reads the gradients
        if (g.data() == dw_.data())
            throw std::invalid_argument(
                "Training::StepPart gradients must not include this "
                "Training's own Grad()");
    }

    // Work through the share in blocks small enough to stay in the
    // core's cache across the passes below. A share is a whole number of
    // blocks, so two parts never touch the same block.
    constexpr size_t kBlock = 4096;
    const size_t n = dw_.size();
    const size_t blocks = (n + kBlock - 1) / kBlock;
    const size_t first = part * blocks / parts;
    const size_t last = (part + 1) * blocks / parts;
    float* dw = dw_.data();
    for (size_t blk = first; blk < last; ++blk)
    {
        const size_t lo = blk * kBlock;
        const size_t hi = std::min(n, lo + kBlock);
        for (size_t i = lo; i < hi; ++i)
            dw[i] = 0.f;
        for (const std::span<const float> g : grads)
        {
            const float* src = g.data();
            for (size_t i = lo; i < hi; ++i)
                dw[i] += src[i];
        }
        AdamRange(lo, hi);
    }
}

void Training::AdamRange(size_t lo, size_t hi)
{
    const float lr = lr_;
    const float b1 = cfg_.beta1;
    const float b2 = cfg_.beta2;
    const float eps = cfg_.eps;
    const float bc1 = 1.f - std::pow(b1, static_cast<float>(t_));
    const float bc2 = 1.f - std::pow(b2, static_cast<float>(t_));

    float* w = core_.w_.data();
    for (size_t i = lo; i < hi; ++i)
    {
        const float g = dw_[i];
        m_[i] = b1 * m_[i] + (1.f - b1) * g;
        float v = b2 * v_[i] + (1.f - b2) * g * g;
        // Treat a second moment too small to be a normal float as zero.
        // -ffast-math turns the square root below into a fast
        // approximation that is wrong for such values and would make
        // the weight NaN. On the main thread the toolchain's fast-math
        // start-up code already zeroes them; other threads, and other
        // toolchains, do not. The step is the same either way: a root
        // this small adds nothing to eps.
        if (v < std::numeric_limits<float>::min())
            v = 0.f;
        v_[i] = v;
        const float mhat = m_[i] / bc1;
        const float vhat = v / bc2;
        w[i] -= lr * mhat / (std::sqrt(vhat) + eps);
    }
}
