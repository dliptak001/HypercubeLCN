// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 David Charles Liptak

#pragma once

// The inner loops that Core and Training share. Internal to the library.
//
// Every field is worked through in chunks of kChunk vertices. A cube edge
// below that stays inside its chunk; a longer one leads to the same place in
// another chunk. The size is fixed at compile time, which lets the compiler
// vectorize the loops. No loop here uses instructions of one kind of
// processor: each is written so that compilers vectorize it by themselves.

#include "Shape.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <type_traits>

namespace lcn {

/// Vertices worked through together. The smallest cube, dim 7, is one chunk.
constexpr size_t kChunk = 128;
/// The longest lookback.
constexpr size_t kMostSpan = 6;
/// The largest cube's dimension. By estimate, one of dim 20 would take days
/// to train.
constexpr size_t kMostDim = 18;
/// Most taps one depth can have.
constexpr size_t kMostTaps = kMostDim * kMostSpan;

/// What a stored weight of 1 stands for, before its tap's scale. The scale
/// is thus the weight that a stored value of 32768 would have.
constexpr float kWeightUnit = 0x1p-15f;
/// Largest stored weight, in either direction.
constexpr int32_t kWeightTop = 32767;
/// Standard deviation of the stored weights at the start: 1/64 of the
/// range. The room above it is what the weights can grow into.
constexpr int32_t kWeightStart = 512;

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

/// One tap of one axis, for one chunk, with the edge inside the chunk:
///     dst[i] += a[i] * b[i ^ M]                    (Swapped false)
///     dst[i] += a[i ^ M] * b[i ^ M]                (Swapped true)
/// in a shape the compiler can vectorize; it cannot vectorize the i ^ M
/// index as written.
template <size_t M, bool Swapped>
inline void AddInside(float* __restrict dst, const float* __restrict a,
                      const float* __restrict b)
{
    if constexpr (M < 8)
    {
        // eight vertices at a time, swapped inside each group of eight
        for (size_t v = 0; v < kChunk; v += 8)
            for (size_t j = 0; j < 8; ++j)
                dst[v + j] += a[v + (Swapped ? j ^ M : j)] * b[v + (j ^ M)];
    }
    else
    {
        // flipping the bit swaps the two halves of each run of 2 * M
        constexpr size_t kLow = Swapped ? M : 0;
        for (size_t base = 0; base < kChunk; base += 2 * M)
        {
            for (size_t i = base; i < base + M; ++i)
                dst[i] += a[i + kLow] * b[i + M];
            for (size_t i = base; i < base + M; ++i)
                dst[i + M] += a[i + M - kLow] * b[i];
        }
    }
}

/// One tap of one axis for the chunk that starts at vertex @p v0, where
/// @p mask is the axis's bit. @p dst and @p a are chunks, @p b is a whole
/// field.
///
/// Swapped false: dst[i] += a(v0 + i) * b[(v0 + i) ^ mask]; @p a is the
/// chunk at v0.
/// Swapped true: dst[i] += a(u) * b[u] with u = (v0 + i) ^ mask; @p a is the
/// chunk that u is in, see @ref NeighborChunk.
template <bool Swapped>
inline void AddTap(float* dst, const float* a, const float* b, size_t v0,
                   size_t mask)
{
    static_assert(kChunk == 128);
    switch (mask)
    {
    case 1: AddInside<1, Swapped>(dst, a, b + v0); return;
    case 2: AddInside<2, Swapped>(dst, a, b + v0); return;
    case 4: AddInside<4, Swapped>(dst, a, b + v0); return;
    case 8: AddInside<8, Swapped>(dst, a, b + v0); return;
    case 16: AddInside<16, Swapped>(dst, a, b + v0); return;
    case 32: AddInside<32, Swapped>(dst, a, b + v0); return;
    case 64: AddInside<64, Swapped>(dst, a, b + v0); return;
    default: break;
    }
    const float* __restrict far_a = a;
    const float* __restrict far_b = b + (v0 ^ mask);
    float* __restrict d = dst;
    for (size_t i = 0; i < kChunk; ++i)
        d[i] += far_a[i] * far_b[i];
}

/// Start of the chunk that holds the neighbors, across @p mask, of the
/// chunk at @p v0: the chunk itself for a short edge.
inline size_t NeighborChunk(size_t v0, size_t mask)
{
    return mask < kChunk ? v0 : v0 ^ mask;
}

/// dst[i] += scale * src[i], for one chunk.
inline void AddScaled(float* __restrict dst, const float* __restrict src,
                      float scale)
{
    for (size_t i = 0; i < kChunk; ++i)
        dst[i] += scale * src[i];
}

/// Sum of a[i] * b[i], for one chunk.
inline float Dot(const float* a, const float* b)
{
    float sum = 0.f;
    for (size_t i = 0; i < kChunk; ++i)
        sum += a[i] * b[i];
    return sum;
}

/// One chunk of stored weights as floats: out[i] = scale * w[i] / 32768.
inline void ReadWeights(float* __restrict out, const int16_t* __restrict w,
                        float scale)
{
    const float unit = scale * kWeightUnit;
    for (size_t i = 0; i < kChunk; ++i)
        out[i] = unit * static_cast<float>(w[i]);
}

/// What a value in (-1, 1), a depth's output, is multiplied by to be kept in
/// two bytes until the way back.
constexpr float kValueTop = 32767.f;

/// Keep one chunk of values from [-1, 1] in two bytes each, rounded to the
/// nearest: off by at most half a step of 1/32767, and a hair more where the
/// sum below is itself rounded.
inline void PackValues(int16_t* __restrict out, const float* __restrict x)
{
    for (size_t i = 0; i < kChunk; ++i)
    {
        const float y = std::min(1.f, std::max(-1.f, x[i])) * kValueTop;
        // shifted above zero, where the conversion rounds down
        out[i] = static_cast<int16_t>(static_cast<int32_t>(y + 32768.5f) - 32768);
    }
}

/// One chunk of kept values as floats again.
inline void UnpackValues(float* __restrict out, const int16_t* __restrict x)
{
    constexpr float kUnit = 1.f / kValueTop;
    for (size_t i = 0; i < kChunk; ++i)
        out[i] = kUnit * static_cast<float>(x[i]);
}

/// dst[i] += a[i] * b[i], for one chunk; @p b may be kept values.
template <class T>
inline void AddProduct(float* __restrict dst, const float* __restrict a,
                       const T* __restrict b)
{
    constexpr float kUnit = std::is_same_v<T, int16_t> ? 1.f / kValueTop : 1.f;
    for (size_t i = 0; i < kChunk; ++i)
        dst[i] += a[i] * (kUnit * static_cast<float>(b[i]));
}

/// Random numbers for rounding: eight xorshift generators side by side,
/// started from one key. All in integers, so a key gives the same numbers
/// on every processor.
class RoundingNoise
{
public:
    explicit RoundingNoise(uint64_t key)
    {
        for (uint32_t& s : state_)
        {
            uint64_t x = key += 0x9E3779B97F4A7C15ULL; // splitmix64
            x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
            x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
            s = static_cast<uint32_t>(x >> 32) | 1u;   // never zero
        }
    }
    /// One chunk of whole numbers in [0, 2^24).
    void Fill(int32_t* __restrict out)
    {
        alignas(32) uint32_t st[8];
        std::memcpy(st, state_, sizeof st);
        for (size_t i = 0; i < kChunk; i += 8)
            for (size_t j = 0; j < 8; ++j)
            {
                uint32_t r = st[j];
                r ^= r << 13;
                r ^= r >> 17;
                r ^= r << 5;
                st[j] = r;
                out[i + j] = static_cast<int32_t>(r >> 8);
            }
        std::memcpy(state_, st, sizeof st);
    }

private:
    alignas(32) uint32_t state_[8];
};

/// @p x rounded down or up at random, so that it is right on average.
/// @p noise is in [0, 2^24). The result is within @p limit of zero, which
/// must be far below 2^31. Rounds down by hand: not every processor has an
/// instruction for it, and without one a loop over std::floor is slow.
inline int32_t RoundAtRandom(float x, int32_t noise, float limit)
{
    const float y = std::min(limit, std::max(-limit,
        x + static_cast<float>(noise) * 0x1p-24f));
    const int32_t t = static_cast<int32_t>(y); // toward zero
    return t - static_cast<int32_t>(y < static_cast<float>(t));
}

/// The recent direction of one chunk of weights, kept in a byte each:
///     m = keep * m + (1 - keep) * scale * g
/// rounded at random into @p m and handed back unrounded in @p g. @p scale is
/// 1 over the usual size of g. A gradient counts as at most kMost times that
/// size: without a limit, one unusual batch can throw the weights far off.
inline void Remember(int8_t* __restrict m, float* __restrict g, float scale,
                     float keep, const int32_t* __restrict noise)
{
    constexpr float kMost = 4.f; // also the most that the byte can hold
    constexpr float kUnit = kMost / 127.f;
    constexpr float kPerUnit = 127.f / kMost;
    const float old_part = keep * kUnit;
    const float new_part = 1.f - keep;
    alignas(64) int32_t q[kChunk];
    for (size_t i = 0; i < kChunk; ++i)
    {
        const float now = std::min(kMost, std::max(-kMost, scale * g[i]));
        const float x = old_part * static_cast<float>(m[i]) + new_part * now;
        g[i] = x;
        q[i] = RoundAtRandom(x * kPerUnit, noise[i], 127.f);
    }
    for (size_t i = 0; i < kChunk; ++i)
        m[i] = static_cast<int8_t>(q[i]);
}

/// w[i] += rate * g[i] for one chunk of stored weights. The change is
/// rounded at random to whole steps, so changes far smaller than one step
/// still add up to the right amount on average.
inline void Nudge(int16_t* __restrict w, const float* __restrict g, float rate,
                  const int32_t* __restrict noise)
{
    alignas(64) int32_t q[kChunk];
    for (size_t i = 0; i < kChunk; ++i)
        q[i] = RoundAtRandom(rate * g[i], noise[i], 70000.f);
    for (size_t i = 0; i < kChunk; ++i)
    {
        const int32_t y = static_cast<int32_t>(w[i]) + q[i];
        w[i] = static_cast<int16_t>(std::min(kWeightTop, std::max(-kWeightTop, y)));
    }
}

/// Samples are worked through this many at a time for each chunk: enough to
/// use each weight many times once it is in cache, few enough that the
/// samples' own values stay in the fastest cache meanwhile.
constexpr size_t kSampleGroup = 4;

/// Call @p fn(first, last) for each group of samples first .. last - 1.
template <class Fn>
void ForSampleGroups(size_t count, const Fn& fn)
{
    for (size_t first = 0; first < count; first += kSampleGroup)
        fn(first, std::min(first + kSampleGroup, count));
}

/// Run depth @p z for vertices @p lo .. @p hi - 1 of @p count samples.
/// @p w holds the stored neighbor weights and @p shared the numbers all
/// vertices share. @p slot(i) is where history slot i is: one n-float
/// field for each sample, one after another. The depth reads slots
/// z .. z + span - 1 and writes slot z + span, which is @p out.
template <class Slot>
void ForwardDepth(const Shape& sh, const int16_t* w, const float* shared,
                  size_t z, size_t count, size_t lo, size_t hi, const Slot& slot,
                  float* out)
{
    const size_t n = sh.n;
    const size_t k0 = sh.FirstTap(z);
    // one chunk's weights for every tap of the depth, as floats
    alignas(64) float weights[kMostTaps * kChunk];
    const auto run = [&](size_t v0, size_t first, size_t last) {
        for (size_t s = first; s < last; ++s)
            std::fill_n(out + s * n + v0, kChunk, 0.f);
        for (size_t axis = 0; axis < sh.dim; ++axis)
            for (size_t k = k0; k < sh.span; ++k)
            {
                const float* wv = weights + (axis * sh.span + k) * kChunk;
                const float* src = slot(z + k);
                for (size_t s = first; s < last; ++s)
                    AddTap<false>(out + s * n + v0, wv, src + s * n, v0,
                                  size_t{1} << axis);
            }
        // the self-tap: one shared number per tap times the vertex's own value
        for (size_t k = k0; k < sh.span; ++k)
        {
            const float* src = slot(z + k);
            for (size_t s = first; s < last; ++s)
                AddScaled(out + s * n + v0, src + s * n + v0,
                          shared[sh.SelfOffset(z, k)]);
        }
        // every depth but the last applies tanh; the last writes the raw sum
        if (z + 1 < sh.z_max)
            for (size_t s = first; s < last; ++s)
            {
                float* o = out + s * n + v0;
                for (size_t i = 0; i < kChunk; ++i)
                    o[i] = FastTanh(o[i]);
            }
    };
    for (size_t v0 = lo; v0 < hi; v0 += kChunk)
    {
        for (size_t axis = 0; axis < sh.dim; ++axis)
            for (size_t k = k0; k < sh.span; ++k)
                ReadWeights(weights + (axis * sh.span + k) * kChunk,
                            w + sh.TapOffset(z, axis, k) + v0,
                            shared[sh.Tap(z, axis, k)]);
        ForSampleGroups(count, [&](size_t first, size_t last) {
            run(v0, first, last);
        });
    }
}

} // namespace lcn
