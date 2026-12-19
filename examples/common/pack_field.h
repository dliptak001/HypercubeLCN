// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 David Charles Liptak

#pragma once

// Example-only packing helper: a short pattern into a length-N field.
// Not part of the Core library, and no example currently uses it: the
// dim-11 Raman spectrum is already N long, the narrow-IO example pads in
// BaselineExtractor, and MNIST packs with SpatialEmbedder.

#include <cstddef>
#include <span>
#include <stdexcept>

namespace lcn_ex {

/// Copy @p data into entries 0 .. data.size()-1 of @p out (length N) and
/// fill the rest with @p pad_value. Passed to Core::Forward as-is, those
/// entries are vertices 0 .. data.size()-1.
/// @throws std::invalid_argument if data.size() > out.size().
inline void PackPadLow(std::span<const float> data, std::span<float> out,
                       float pad_value = -1.0f)
{
    if (data.size() > out.size())
        throw std::invalid_argument(
            "PackPadLow: data longer than field N (need pad room or larger dim)");
    for (size_t i = 0; i < data.size(); ++i)
        out[i] = data[i];
    for (size_t i = data.size(); i < out.size(); ++i)
        out[i] = pad_value;
}

} // namespace lcn_ex
