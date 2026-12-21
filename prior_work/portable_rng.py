# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 David Charles Liptak
"""The shuffle of the C++ examples (Rng.h), in plain Python integers.

lcn_raman orders its spectra with std::mt19937_64 and RngShuffle. This
is the same arithmetic, so a run here can see the spectra in the same
order as the C++ run it is compared with.
"""

_M64 = (1 << 64) - 1


class Mt19937_64:
    """std::mt19937_64."""

    def __init__(self, seed):
        mt = [0] * 312
        mt[0] = seed & _M64
        for i in range(1, 312):
            mt[i] = (6364136223846793005 * (mt[i - 1] ^ (mt[i - 1] >> 62)) + i) & _M64
        self._mt = mt
        self._i = 312

    def __call__(self):
        if self._i >= 312:
            mt = self._mt
            for i in range(312):
                x = (mt[i] & 0xFFFFFFFF80000000) | (mt[(i + 1) % 312] & 0x7FFFFFFF)
                mt[i] = mt[(i + 156) % 312] ^ (x >> 1) ^ (0xB5026F5AA96619E9 if x & 1 else 0)
            self._i = 0
        x = self._mt[self._i]
        self._i += 1
        x ^= (x >> 29) & 0x5555555555555555
        x ^= (x << 17) & 0x71D67FFFEDA60000
        x ^= (x << 37) & 0xFFF7EEE000000000
        x ^= x >> 43
        return x


def rng_below(rng, bound):
    """RngBelow: a whole number in [0, bound), bound < 2^32."""
    m = (rng() >> 32) * bound
    low = m & 0xFFFFFFFF
    if low < bound:
        reject = (1 << 32) % bound
        while low < reject:
            m = (rng() >> 32) * bound
            low = m & 0xFFFFFFFF
    return m >> 32


def rng_shuffle(items, rng):
    """RngShuffle: shuffles the list in place."""
    for i in range(len(items), 1, -1):
        j = rng_below(rng, i)
        items[i - 1], items[j] = items[j], items[i - 1]
