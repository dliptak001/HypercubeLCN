// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 David Charles Liptak

#pragma once

#include <algorithm>
#include <cstddef>
#include <limits>
#include <new>

namespace lcn {

/// @brief A fixed-length block of floats that starts on a cache line (64
/// bytes). Internal to the library.
///
/// The threads of Core and Training split every field into runs of whole
/// cache lines. With the blocks lined up, no two threads ever write to the
/// same line; when they do, small cubes run up to twice as slow.
class AlignedFloats
{
public:
    AlignedFloats() = default;
    ~AlignedFloats() { Free(); }
    AlignedFloats(const AlignedFloats&) = delete;
    AlignedFloats& operator=(const AlignedFloats&) = delete;

    /// Replace the block with @p count zeros. The old block is freed first,
    /// so the two are never in memory together.
    void Assign(size_t count)
    {
        Free();
        if (count > std::numeric_limits<size_t>::max() / sizeof(float))
            throw std::bad_array_new_length();
        data_ = static_cast<float*>(
            ::operator new(count * sizeof(float), std::align_val_t{64}));
        size_ = count;
        std::fill_n(data_, count, 0.f);
    }

    [[nodiscard]] float* data() { return data_; }
    [[nodiscard]] const float* data() const { return data_; }
    [[nodiscard]] size_t size() const { return size_; }

private:
    void Free()
    {
        if (data_ != nullptr)
            ::operator delete(data_, std::align_val_t{64});
        data_ = nullptr;
        size_ = 0;
    }

    float* data_ = nullptr;
    size_t size_ = 0;
};

} // namespace lcn
