// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 David Charles Liptak

#pragma once

#include "BaselineExtractor.h"

#include <cstddef>
#include <filesystem>
#include <span>
#include <vector>

/// One split held in memory: count spectra and their baseline labels,
/// each kN floats in raw counts, packed row after row.
struct RamanSplit
{
    size_t count = 0;
    std::vector<float> spectra;     // count * kN
    std::vector<float> baselines;   // count * kN

    [[nodiscard]] std::span<const float> Spectrum(size_t i) const
    {
        return {spectra.data() + i * kN, kN};
    }

    [[nodiscard]] std::span<const float> Baseline(size_t i) const
    {
        return {baselines.data() + i * kN, kN};
    }
};

/// @brief Load a split directory of "<i>.data.txt" / "<i>.label.txt"
/// pairs, each one line of kN comma-separated values.
///
/// Spectra are taken in ascending numeric order of i. @p prefix > 0 keeps
/// the first @p prefix of them; 0 keeps all.
/// @throws std::runtime_error if @p dir is missing or has no spectra,
///         @p prefix exceeds the count, or a file is unreadable or not
///         exactly kN values.
RamanSplit LoadRamanSplit(const std::filesystem::path& dir, size_t prefix);

/// @brief Load the given spectrum numbers from a split directory, in the
/// order given.
/// @throws std::invalid_argument on an empty list or a negative index.
/// @throws std::runtime_error as for @ref LoadRamanSplit.
RamanSplit LoadRamanIndices(const std::filesystem::path& dir,
                            std::span<const int> indices);
