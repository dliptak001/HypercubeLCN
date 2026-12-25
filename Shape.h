// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 David Charles Liptak

#pragma once

#include <algorithm>
#include <cstddef>

namespace lcn {

/// The size of a network, and where each part of it is stored.
/// Internal to the library.
struct Shape
{
    size_t dim = 0;
    size_t n = 0;     // 2^dim
    size_t z_max = 0; // depths; z runs 0 .. z_max - 1
    size_t span = 0;  // the lookback

    /// Number of (depth z, axis, tap k).
    [[nodiscard]] size_t Tap(size_t z, size_t axis, size_t k) const
    {
        return (z * dim + axis) * span + k;
    }
    /// How many taps there are, over all depths and axes.
    [[nodiscard]] size_t Taps() const { return z_max * dim * span; }
    /// How many self-taps there are, over all depths.
    [[nodiscard]] size_t Selves() const { return z_max * span; }
    /// Where the n neighbor weights of (depth z, axis, tap k) start.
    [[nodiscard]] size_t TapOffset(size_t z, size_t axis, size_t k) const
    {
        return Tap(z, axis, k) * n;
    }
    /// Where the self-tap number for (depth z, tap k) is among the shared
    /// numbers: after the scales, one for each tap.
    [[nodiscard]] size_t SelfOffset(size_t z, size_t k) const
    {
        return Taps() + z * span + k;
    }
    /// The first tap at depth z that reads real data. History slot span - 1
    /// is the input and the slots before it are zero: the taps that read
    /// them add nothing, so they are skipped.
    [[nodiscard]] size_t FirstTap(size_t z) const
    {
        return (z + 1 < span) ? span - 1 - z : 0;
    }
    /// The vertices the threads share out come in this many equal groups of
    /// whole chunks. Sums over vertices are kept per group and added up in
    /// group order, so they do not depend on the number of threads.
    [[nodiscard]] size_t Groups() const
    {
        return std::clamp<size_t>(n / 128, 1, 256);
    }
    /// First vertex of thread @p t's share, of @p threads.
    [[nodiscard]] size_t ShareStart(size_t t, size_t threads) const
    {
        return t * Groups() / threads * (n / Groups());
    }
    /// The most threads this cube is run on. A cube of dim 8 or less is
    /// slower on two threads than on one.
    [[nodiscard]] size_t MostThreads() const
    {
        return dim <= 8 ? 1 : Groups();
    }
};

} // namespace lcn
