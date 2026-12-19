// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 David Charles Liptak

#pragma once

#include "BaselineExtractor.h"
#include "RamanDataset.h"

#include <filesystem>
#include <span>
#include <string>

// Batch extraction for the *_extract tools: load a trained model, predict
// baselines for chosen spectra, and write them as text for plot_extracted.py.

/// Load @p stem + ".w" into @p ex (see BaselineExtractor::LoadWeights).
void LoadExtractor(BaselineExtractor& ex, const std::string& stem);

/// Predict every spectrum in @p split into @p baselines_out
/// (split.count * kN floats, raw counts, row after row).
/// @throws std::invalid_argument on an empty split or a wrong-size output.
void ExtractSplit(BaselineExtractor& ex, const RamanSplit& split,
                  std::span<float> baselines_out);

/// Write one kN-value row to @p path as a single comma-separated line
/// (%.9g, enough digits to round-trip a float), the dataset's own format.
void WriteRamanRow(const std::filesystem::path& path,
                   std::span<const float> row);

/// Write "<index>.pred.txt" per spectrum into @p out_dir, plus
/// manifest.txt recording the model stem, the split directory, and the
/// indices. @p baselines_flat holds indices.size() rows of kN.
void WritePredictions(const std::filesystem::path& out_dir,
                      std::span<const int> indices,
                      std::span<const float> baselines_flat,
                      const std::string& stem,
                      const std::filesystem::path& split_dir);
