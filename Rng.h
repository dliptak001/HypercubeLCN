// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 David Charles Liptak

#pragma once

#include <cstddef>
#include <cstdint>
#include <random>
#include <utility>

/// Portable draws from std::mt19937_64. The engine is fully specified by
/// the standard; the library distributions and std::shuffle are not, so
/// these take the engine's bits directly and give the same sequence on
/// every platform. Core uses RngNormal for its starting weights; the
/// examples use the rest for sample order, augmentation and noise.
///
/// Every function here returns a whole number, or a whole number times a
/// power of two, so nothing in it rounds. A caller keeps the result
/// portable by doing one multiply and then narrowing, and no more: a
/// multiply followed by an add may be fused or reordered by the compiler.
///
/// The functions are static, so each .cpp that includes this keeps its
/// own copy and a program linking another library with functions of the
/// same names cannot mix the two. Include this from .cpp files only,
/// never from a public header.

/// 53 high bits of one draw, mapped to [0, 1).
[[nodiscard]] static inline double RngUniform01(std::mt19937_64& rng)
{
    return static_cast<double>(rng() >> 11) * 0x1p-53;
}

/// 53 high bits of one draw, mapped to [-1, 1). The same values as
/// RngUniform01 * 2 - 1, with the subtraction done in integers: a
/// floating-point subtract here could be merged with the caller's
/// arithmetic and round differently from one compiler to the next.
[[nodiscard]] static inline double RngUniform11(std::mt19937_64& rng)
{
    const std::int64_t k = static_cast<std::int64_t>(rng() >> 11);
    return static_cast<double>(k - (std::int64_t{1} << 52)) * 0x1p-52;
}

/// Uniform integer in [0, bound), every value equally likely. bound must
/// be above zero. Takes the high 32 bits of a draw, times bound, and
/// keeps the high half of that product; the few draws that would favor
/// some values are thrown away and drawn again.
[[nodiscard]] static inline std::uint32_t RngBelow(std::mt19937_64& rng,
                                            std::uint32_t bound)
{
    std::uint64_t m = (rng() >> 32) * bound;
    std::uint32_t low = static_cast<std::uint32_t>(m);
    if (low < bound)
    {
        // 2^32 mod bound
        const std::uint32_t reject = static_cast<std::uint32_t>(
            (std::uint64_t{1} << 32) % bound);
        while (low < reject)
        {
            m = (rng() >> 32) * bound;
            low = static_cast<std::uint32_t>(m);
        }
    }
    return static_cast<std::uint32_t>(m >> 32);
}

/// Shuffle @p items in place, every order equally likely. Works from the
/// last element down, swapping each with one at or below it chosen by
/// RngBelow. @p items needs size() and operator[], and fewer than 2^32
/// elements.
template <typename Container>
static inline void RngShuffle(Container& items, std::mt19937_64& rng)
{
    for (std::size_t i = items.size(); i > 1; --i)
    {
        const std::size_t j = RngBelow(rng, static_cast<std::uint32_t>(i));
        std::swap(items[i - 1], items[j]);
    }
}

/// Close to a standard normal draw: mean 0, standard deviation 1, never
/// beyond 6 in either direction. It is the sum of twelve uniform 32-bit
/// integers, the two halves of six draws, centered and scaled. The sum
/// and the centering are done in integers, and the scale is a power of
/// two, so the result is exact and the same on every compiler.
[[nodiscard]] static inline double RngNormal(std::mt19937_64& rng)
{
    std::uint64_t sum = 0;
    for (int i = 0; i < 6; ++i)
    {
        const std::uint64_t r = rng();
        sum += (r >> 32) + (r & 0xFFFFFFFFu);
    }
    // The mean of the sum is 12 * (2^32 - 1) / 2. Its standard deviation
    // is sqrt(2^64 - 1), which is 2^32 to more digits than a double holds.
    const std::int64_t centered =
        static_cast<std::int64_t>(sum) - 6 * std::int64_t{0xFFFFFFFF};
    return static_cast<double>(centered) * 0x1p-32;
}

/// 1 / sqrt(n) from integer steps only, for scaling a draw. n must be in
/// [1, 2^62]. It is the whole-number square root of 2^62 / n, times
/// 2^-31. A floating-point square root or division may be replaced by an
/// approximation under fast-math; this cannot. The result is low by at
/// most sqrt(n) parts in 2^31: 8 correct digits for n up to 144, the
/// largest value Core passes.
[[nodiscard]] static inline double PortableInvSqrt(std::uint64_t n)
{
    const std::uint64_t x = (std::uint64_t{1} << 62) / n;
    // Largest root with root * root <= x, built one bit at a time.
    std::uint64_t root = 0;
    for (std::uint64_t bit = std::uint64_t{1} << 31; bit != 0; bit >>= 1)
    {
        const std::uint64_t trial = root | bit;
        if (trial * trial <= x)
            root = trial;
    }
    return static_cast<double>(root) * 0x1p-31;
}
