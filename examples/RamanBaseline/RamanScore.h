// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 David Charles Liptak

#pragma once

#include "BaselineExtractor.h"
#include "RamanDataset.h"

#include <cmath>
#include <span>
#include <stdexcept>
#include <vector>

/// Per-spectrum MSE of denormalized pred vs raw label.
/// Split RMSE = sqrt(mean of these).
inline double RamanPatternMse(std::span<const float> pred,
                              std::span<const float> label)
{
    if (pred.size() != label.size() || pred.empty())
    {
        throw std::invalid_argument(
            "RamanPatternMse: pred and label must be the same non-empty size");
    }
    double acc = 0.0;
    for (size_t j = 0; j < pred.size(); ++j)
    {
        const double e = static_cast<double>(label[j])
                         - static_cast<double>(pred[j]);
        acc += e * e;
    }
    return acc / static_cast<double>(pred.size());
}

/// RMSE in raw counts over a whole split: predict each spectrum, take its
/// per-bin MSE against the label, average those, then square-root.
///
/// The spectra are predicted on the extractor's worker threads. The
/// per-spectrum values are then added up in spectrum order, so the
/// result does not depend on the thread count.
inline double RamanRmse(BaselineExtractor& ex, const RamanSplit& split)
{
    if (split.count == 0)
        throw std::invalid_argument("RamanRmse: empty split");
    if (split.baselines.size() != split.count * kN)
        throw std::invalid_argument("RamanRmse: count does not match buffer size");

    std::vector<double> mse(split.count);
    ex.PredictEach(split, [&](size_t i, std::span<const float> pred) {
        mse[i] = RamanPatternMse(pred, split.Baseline(i));
    });
    // volatile keeps the additions in this order: -ffast-math would
    // otherwise be free to regroup them.
    volatile double sum_mse = 0.0;
    for (const double m : mse)
        sum_mse = sum_mse + m;
    return std::sqrt(sum_mse / static_cast<double>(split.count));
}
