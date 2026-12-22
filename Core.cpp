// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 David Charles Liptak

#include "Core.h"
#include "Rng.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <limits>
#include <random>
#include <stdexcept>


static_assert(sizeof(size_t) >= 8,
              "HypercubeLCN requires a 64-bit build: the weight-count "
              "arithmetic (N * dim * span * z_max) overflows 32-bit size_t");

// The loops below do the work of
//     for v: dst[v] += a[v] * b[v ^ mask]
// in a shape the compiler can vectorize; it cannot vectorize the
// v ^ mask index as written. Each dst[v] still gets the same single
// term, so results do not change.
namespace {

// a * b + c. Where x86 has a fused multiply-add, ask for it by name.
// Left to itself the compiler fuses some of these loops and not others,
// and results then change in the last bit.
inline float MulAdd(float a, float b, float c)
{
#if defined(__FMA__)
    return std::fma(a, b, c);
#else
    return a * b + c;
#endif
}

// tanh for float, written without branches so that a loop over it
// vectorizes; the library tanh runs one value at a time and was most of
// the forward pass. Same method as the Cephes single-precision tanhf: a
// polynomial below 0.625, and 1 - 2 / (exp(2x) + 1) above it. Worst
// error measured against double-precision tanh: 2.2 units in the last
// place as built with -ffast-math, which replaces the division with a
// faster approximate one; 1.4 with an exact division (the library's is
// 0.5).
inline float FastTanh(float x)
{
    // A NaN must stay NaN, as it does with the library tanh, so that bad
    // input or a diverged run still shows. -ffast-math lets the compiler
    // assume there are no NaNs, so test the bits.
    const bool is_nan =
        (std::bit_cast<uint32_t>(x) & 0x7fffffffu) > 0x7f800000u;
    // tanh is 1.0f in float from about 9.01 up, so the clamp loses nothing.
    // A NaN is worked through as 0: its result is discarded at the end,
    // and converting a NaN to an integer below would be undefined.
    const float ax = is_nan ? 0.f : std::min(std::fabs(x), 9.5f);
    // below 0.625: x + x^3 * P(x^2)
    const float z = ax * ax;
    float p = -5.70498872745e-3f;
    p = p * z + 2.06390887954e-2f;
    p = p * z - 5.37397155531e-2f;
    p = p * z + 1.33314422036e-1f;
    p = p * z - 3.33332819422e-1f;
    const float small = ax + ax * z * p;
    // above: e = exp(2 ax) = exp(r) * 2^n with |r| <= ln(2) / 2
    const float y = 2.0f * ax;
    const float n = std::floor(y * 1.44269504088896341f + 0.5f);
    const float r = (y - n * 0.693359375f) + n * 2.12194440e-4f;
    float q = 1.9875691500e-4f;
    q = q * r + 1.3981999507e-3f;
    q = q * r + 8.3334519073e-3f;
    q = q * r + 4.1665795894e-2f;
    q = q * r + 1.6666665459e-1f;
    q = q * r + 5.0000001201e-1f;
    const float er = q * r * r + r + 1.0f;
    const float scale = std::bit_cast<float>(
        (static_cast<int32_t>(n) + 127) << 23);
    const float large = 1.0f - 2.0f / (er * scale + 1.0f);
    const float t = (ax < 0.625f) ? small : large;
    return is_nan ? x : std::copysign(t, x);
}

// mask 1, 2 or 4 (M): eight vertices at a time, with the swap inside
// each group of eight fixed at compile time.
template <size_t M>
inline void AxisSmall(float* __restrict dst, const float* __restrict a,
                      const float* __restrict b, size_t n)
{
    for (size_t v = 0; v < n; v += 8)
        for (size_t j = 0; j < 8; ++j)
            dst[v + j] = MulAdd(a[v + j], b[v + (j ^ M)], dst[v + j]);
}

template <size_t M>
inline void AxisSmallSwapped(float* __restrict dst, const float* __restrict a,
                             const float* __restrict b, size_t n)
{
    for (size_t v = 0; v < n; v += 8)
        for (size_t j = 0; j < 8; ++j)
            dst[v + j] = MulAdd(a[v + (j ^ M)], b[v + (j ^ M)], dst[v + j]);
}

// mask >= 8: flipping the bit swaps the two halves of each block of
// 2 * mask vertices, so each half is one straight run.
inline void AxisRuns(float* __restrict dst, const float* __restrict a,
                     const float* __restrict b, size_t n, size_t mask)
{
    for (size_t base = 0; base < n; base += 2 * mask)
    {
        float* __restrict d_lo = dst + base;
        float* __restrict d_hi = d_lo + mask;
        const float* __restrict a_lo = a + base;
        const float* __restrict a_hi = a_lo + mask;
        const float* __restrict b_lo = b + base;
        const float* __restrict b_hi = b_lo + mask;
        for (size_t i = 0; i < mask; ++i)
            d_lo[i] += a_lo[i] * b_hi[i];
        for (size_t i = 0; i < mask; ++i)
            d_hi[i] += a_hi[i] * b_lo[i];
    }
}

inline void AxisRunsSwapped(float* __restrict dst, const float* __restrict a,
                            const float* __restrict b, size_t n, size_t mask)
{
    for (size_t base = 0; base < n; base += 2 * mask)
    {
        float* __restrict d_lo = dst + base;
        float* __restrict d_hi = d_lo + mask;
        const float* __restrict a_lo = a + base;
        const float* __restrict a_hi = a_lo + mask;
        const float* __restrict b_lo = b + base;
        const float* __restrict b_hi = b_lo + mask;
        for (size_t i = 0; i < mask; ++i)
            d_hi[i] += a_lo[i] * b_lo[i];
        for (size_t i = 0; i < mask; ++i)
            d_lo[i] += a_hi[i] * b_hi[i];
    }
}

} // namespace

void Core::AddAxis(float* dst, const float* a, const float* b,
                   size_t n, size_t mask)
{
    switch (mask)
    {
    case 1: AxisSmall<1>(dst, a, b, n); break;
    case 2: AxisSmall<2>(dst, a, b, n); break;
    case 4: AxisSmall<4>(dst, a, b, n); break;
    default: AxisRuns(dst, a, b, n, mask); break;
    }
}

void Core::AddAxisSwapped(float* dst, const float* a, const float* b,
                          size_t n, size_t mask)
{
    switch (mask)
    {
    case 1: AxisSmallSwapped<1>(dst, a, b, n); break;
    case 2: AxisSmallSwapped<2>(dst, a, b, n); break;
    case 4: AxisSmallSwapped<4>(dst, a, b, n); break;
    default: AxisRunsSwapped(dst, a, b, n, mask); break;
    }
}

void Core::AddScaled(float* __restrict dst, const float* __restrict src,
                     float scale, size_t n)
{
    for (size_t v = 0; v < n; ++v)
        dst[v] = MulAdd(scale, src[v], dst[v]);
}

float Core::Dot(const float* a, const float* b, size_t n)
{
    // Not MulAdd: with it the compiler adds one value at a time.
    float sum = 0.f;
    for (size_t v = 0; v < n; ++v)
        sum += a[v] * b[v];
    return sum;
}

Core::Core(const CoreConfig& cfg)
    : rng_seed_(cfg.seed), dim_(cfg.dim),
      z_max_(cfg.z_max == 0 ? cfg.dim : cfg.z_max),
      gather_span_(cfg.gather_span)
{
    if (dim_ < 4 || dim_ > 24)
        throw std::invalid_argument("Core::Core dim must be [4..24]");
    if (z_max_ < 2)
        throw std::invalid_argument("Core::Core z_max must be >= 2");
    if (gather_span_ < 2 || gather_span_ > 6)
        throw std::invalid_argument("Core::Core gather_span must be [2..6]");
    n_ = 1ULL << dim_;
    // per_depth <= (2^24 * 24 + 1) * 6 fits easily; z_max is the only factor
    // that could wrap the weight count and silently shrink the buffers
    const size_t per_depth = (n_ * dim_ + 1) * gather_span_;
    if (z_max_ > std::numeric_limits<size_t>::max() / per_depth)
        throw std::invalid_argument(
            "Core::Core z_max too large (weight count overflows size_t)");
    // prefix slots stay zero forever; Forward rewrites every other slot
    s_.assign(n_ * (z_max_ + gather_span_), 0.f);
    o_.assign(n_, 0.f);
    w_.resize(per_depth * z_max_);
    // RngNormal and one double multiply per weight, so a seed gives the
    // same weights on every compiler. The scale comes from integer steps
    // (PortableInvSqrt): 1.0 / std::sqrt may be replaced by an
    // approximation under fast-math.
    std::mt19937_64 rng(rng_seed_);
    const double sd = PortableInvSqrt(dim_ * gather_span_);
    for (float& w : w_)
        w = static_cast<float>(RngNormal(rng) * sd);
    wp_ = w_.data();
}

Core::Core(const Core& owner, Borrow)
    : rng_seed_(owner.rng_seed_), dim_(owner.dim_), n_(owner.n_),
      z_max_(owner.z_max_), gather_span_(owner.gather_span_)
{
    owner_ = owner.owner_ ? owner.owner_ : &owner;
    // w_ never reallocates after construction, so the pointer stays good
    wp_ = owner_->w_.data();
    s_.assign(n_ * (z_max_ + gather_span_), 0.f);
    o_.assign(n_, 0.f);
}

void Core::LoadWeights(std::span<const float> weights)
{
    if (weights.size() != Weights().size())
        throw std::invalid_argument("Core::LoadWeights size mismatch");
    LoadWeights(weights.data(), weights.size());
}

void Core::LoadWeights(const float* data, size_t count)
{
    if (owner_ != nullptr)
        throw std::invalid_argument(
            "Core::LoadWeights: this Core borrows its weights");
    if (data == nullptr)
        throw std::invalid_argument("Core::LoadWeights data is null");
    if (count != w_.size())
        throw std::invalid_argument("Core::LoadWeights size mismatch");
    std::copy(data, data + count, w_.begin());
    // the state in s_ was produced by the old weights; force a fresh
    // Forward + Loss before any Backward (stale-gradient guard)
    ++forward_serial_;
    ++weights_serial_;
}

void Core::Forward(std::span<const float> input_field)
{
    if (input_field.size() != n_)
        throw std::invalid_argument("Core::Forward input_field must be length N");
    Forward(input_field.data());
}

void Core::Forward(const float* input_field)
{
    if (input_field == nullptr)
        throw std::invalid_argument("Core::Forward input_field is null");

    ++forward_serial_;
    seen_weights_serial_ = (owner_ ? owner_ : this)->weights_serial_;
    float* s = s_.data();
    const float* w = wp_;
    const size_t n = n_;
    const size_t dim = dim_;
    const size_t span = gather_span_;
    std::copy(input_field, input_field + n, s + (span - 1) * n);

    // depth z reads slots z .. z+span-1, writes slot z+span.
    for (size_t z = 0; z < z_max_; ++z)
    {
        float* out = s + (z + span) * n;
        std::fill(out, out + n, 0.f);
        // Slots below span-1 are the zero padding, so the taps that read
        // them add nothing: start at the first tap that reads real data.
        const size_t k0 = (z + 1 < span) ? span - 1 - z : 0;
        for (size_t axis = 0; axis < dim; ++axis)
        {
            const size_t mask = size_t{1} << axis;
            for (size_t k = k0; k < span; ++k)
            {
                const float* src = s + (z + k) * n;
                const float* wv = w + TapOffset(z, axis, k);
                // out[v] += wv[v] * src[v ^ mask]
                AddAxis(out, wv, src, n, mask);
            }
        }
        // the self-tap: one shared number per tap times the vertex's own value
        for (size_t k = k0; k < span; ++k)
            AddScaled(out, s + (z + k) * n, w[SelfOffset(z, k)], n);
        // every depth but the last applies tanh; the last writes the raw sum
        if (z + 1 < z_max_)
        {
            for (size_t v = 0; v < n; ++v)
                out[v] = FastTanh(out[v]);
        }
    }

    std::copy(s + (z_max_ + span - 1) * n, s + (z_max_ + span) * n, o_.begin());
}
