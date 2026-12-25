// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 David Charles Liptak

#pragma once

// The inner loops that Core and Training share. Internal to the library.
//
// Every field is worked through in chunks of C vertices. C is 128, or the
// whole cube when that is smaller (dim 4 to 6). A cube edge below C stays
// inside its chunk; a longer one leads to the same place in another chunk.
// C is fixed at compile time, which lets the compiler vectorize the loops.

#include "Shape.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace lcn {

/// Call @p fn with the chunk size for @p dim as a compile-time constant.
template <class Fn>
void WithChunk(size_t dim, const Fn& fn)
{
    switch (dim)
    {
    case 4: fn(std::integral_constant<size_t, 16>{}); break;
    case 5: fn(std::integral_constant<size_t, 32>{}); break;
    case 6: fn(std::integral_constant<size_t, 64>{}); break;
    default: fn(std::integral_constant<size_t, 128>{}); break;
    }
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

/// One tap of one axis, for one chunk, with the edge inside the chunk:
///     dst[i] += a[i] * b[i ^ M]                    (Swapped false)
///     dst[i] += a[i ^ M] * b[i ^ M]                (Swapped true)
/// in a shape the compiler can vectorize; it cannot vectorize the i ^ M
/// index as written.
template <size_t C, size_t M, bool Swapped>
inline void AddInside(float* __restrict dst, const float* __restrict a,
                      const float* __restrict b)
{
    if constexpr (M < 8)
    {
        // eight vertices at a time, swapped inside each group of eight
        for (size_t v = 0; v < C; v += 8)
            for (size_t j = 0; j < 8; ++j)
                dst[v + j] += a[v + (Swapped ? j ^ M : j)] * b[v + (j ^ M)];
    }
    else
    {
        // flipping the bit swaps the two halves of each run of 2 * M
        constexpr size_t kLow = Swapped ? M : 0;
        for (size_t base = 0; base < C; base += 2 * M)
        {
            for (size_t i = base; i < base + M; ++i)
                dst[i] += a[i + kLow] * b[i + M];
            for (size_t i = base; i < base + M; ++i)
                dst[i + M] += a[i + M - kLow] * b[i];
        }
    }
}

/// One tap of one axis for the chunk that starts at vertex @p v0, where
/// @p mask is the axis's bit.
///
/// Swapped false: dst[i] += a[i] * b[(v0 + i) ^ mask]. @p a and @p dst are
/// chunks and @p b is a whole field.
/// Swapped true: dst[i] += a[u] * b[u] with u = (v0 + i) ^ mask. @p a and
/// @p b are whole fields.
template <size_t C, bool Swapped>
inline void AddTap(float* dst, const float* a, const float* b, size_t v0,
                   size_t mask)
{
    const float* in = Swapped ? a + v0 : a;
    switch (mask)
    {
    case 1: AddInside<C, 1, Swapped>(dst, in, b + v0); return;
    case 2: AddInside<C, 2, Swapped>(dst, in, b + v0); return;
    case 4: AddInside<C, 4, Swapped>(dst, in, b + v0); return;
    case 8: AddInside<C, 8, Swapped>(dst, in, b + v0); return;
    case 16:
        if constexpr (C > 16) { AddInside<C, 16, Swapped>(dst, in, b + v0); return; }
        break;
    case 32:
        if constexpr (C > 32) { AddInside<C, 32, Swapped>(dst, in, b + v0); return; }
        break;
    case 64:
        if constexpr (C > 64) { AddInside<C, 64, Swapped>(dst, in, b + v0); return; }
        break;
    default: break;
    }
    const float* __restrict far_a = Swapped ? a + (v0 ^ mask) : a;
    const float* __restrict far_b = b + (v0 ^ mask);
    float* __restrict d = dst;
    for (size_t i = 0; i < C; ++i)
        d[i] += far_a[i] * far_b[i];
}

/// dst[i] += scale * src[i], for one chunk.
template <size_t C>
inline void AddScaled(float* __restrict dst, const float* __restrict src,
                      float scale)
{
    for (size_t i = 0; i < C; ++i)
        dst[i] += scale * src[i];
}

/// Sum of a[i] * b[i], for one chunk.
template <size_t C>
inline float Dot(const float* a, const float* b)
{
    float sum = 0.f;
    for (size_t i = 0; i < C; ++i)
        sum += a[i] * b[i];
    return sum;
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
/// @p slot(i) is where history slot i is kept: one n-float field for each
/// sample, one after another. The depth reads slots z .. z + span - 1 and
/// writes slot z + span.
template <size_t C, class Slot>
void ForwardDepth(const Shape& sh, const float* w, size_t z, size_t count,
                  size_t lo, size_t hi, const Slot& slot)
{
    const size_t n = sh.n;
    float* out = slot(z + sh.span);
    const size_t k0 = sh.FirstTap(z);
    const auto run = [&](size_t v0, size_t first, size_t last) {
        for (size_t s = first; s < last; ++s)
            std::fill_n(out + s * n + v0, C, 0.f);
        for (size_t axis = 0; axis < sh.dim; ++axis)
            for (size_t k = k0; k < sh.span; ++k)
            {
                const float* wv = w + sh.TapOffset(z, axis, k) + v0;
                const float* src = slot(z + k);
                for (size_t s = first; s < last; ++s)
                    AddTap<C, false>(out + s * n + v0, wv, src + s * n, v0,
                                     size_t{1} << axis);
            }
        // the self-tap: one shared number per tap times the vertex's own value
        for (size_t k = k0; k < sh.span; ++k)
        {
            const float* src = slot(z + k);
            for (size_t s = first; s < last; ++s)
                AddScaled<C>(out + s * n + v0, src + s * n + v0,
                             w[sh.SelfOffset(z, k)]);
        }
        // every depth but the last applies tanh; the last writes the raw sum
        if (z + 1 < sh.z_max)
            for (size_t s = first; s < last; ++s)
            {
                float* o = out + s * n + v0;
                for (size_t i = 0; i < C; ++i)
                    o[i] = FastTanh(o[i]);
            }
    };
    for (size_t v0 = lo; v0 < hi; v0 += C)
        ForSampleGroups(count, [&](size_t first, size_t last) {
            run(v0, first, last);
        });
}

} // namespace lcn
