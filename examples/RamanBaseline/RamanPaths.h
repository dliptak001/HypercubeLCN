// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 David Charles Liptak

#pragma once

// Spectra unpack from the HypercubeAIData release zip (read in place,
// ~1 GB unpacked, not in this repo). See examples/README.md for the
// download and install steps.
inline constexpr const char* kRamanDataRoot =
    "C:/HypercubeAI/data/RamanSpectraLCOHard";
// Model stem; SaveWeights / LoadWeights append ".w".
inline constexpr const char* kRamanModelStem =
    "C:/HypercubeLCN/RamanModels/lcn11";
