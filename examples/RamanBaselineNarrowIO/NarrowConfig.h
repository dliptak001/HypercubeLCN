// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 David Charles Liptak

#pragma once

#include "BaselineExtractor.h"

// The narrow-IO experiment: same task, same 2048-wide IO, but the cube
// is dim 12 (N = 4096). The grid is shape {2, 2048}: row 0 is the
// spectrum, row 1 is zero-fed on input and unconstrained by the loss —
// free hidden units. AxisGray puts the slow axis in bit 11, so row 0 is
// exactly the bit-11 = 0 subcube (vertices 0 .. 2047, bins Gray-ordered
// along it, the same placement as the dim-11 baseline) and row 1 is the
// bit-11 = 1 subcube. Depth, span, seed, schedule, epochs, and batch all
// match the dim-11 baseline, so the only variable is the extra capacity.
constexpr size_t kNarrowDim = 12;
constexpr size_t kNarrowN = size_t{1} << kNarrowDim;

inline lcn::CoreConfig MakeNarrowCoreConfig()
{
    lcn::CoreConfig cfg = MakeCoreConfig();
    cfg.dim = kNarrowDim;
    return cfg;
}

// BaselineExtractor applies this placement; Core never sees it.
inline GridConfig MakeNarrowGridConfig()
{
    return GridConfig{
        .shape = {2, 2048},
        .embed = lcn_ex::EmbeddingMode::AxisGray,
    };
}

inline constexpr const char* kNarrowModelStem =
    "C:/HypercubeLCN/RamanModels/narrow12";
inline constexpr const char* kNarrowExtractDir =
    "C:/HypercubeLCN/RamanModels/extracted_narrow";
