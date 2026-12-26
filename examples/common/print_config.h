// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 David Charles Liptak

#pragma once

// Example-only config banners for the Core pipeline (ASCII for Windows
// consoles).

#include "Core.h"
#include "Training.h"

#include <cstdio>

namespace lcn_ex {

/// Print one "core: ..." line: the resolved Core config, and how many of
/// its threads are tied to a fast core.
inline void PrintCoreConfig(const lcn::Core& core)
{
    std::printf(
        "core: dim=%zu N=%zu z_max=%zu gather_span=%zu "
        "seed=%llu |w|=%zu shared=%zu threads=%zu pinned=%zu\n",
        core.Dim(), core.N(), core.ZMax(), core.GatherSpan(),
        static_cast<unsigned long long>(core.Seed()),
        core.Weights().size(), core.Shared().size(), core.Threads(),
        core.PinnedThreads());
    std::fflush(stdout);
}

/// Print one "train: ..." line: the run's epoch count and batch size,
/// which are host constants rather than TrainingConfig fields, then the
/// TrainingConfig fields.
inline void PrintTrainingConfig(const lcn::TrainingConfig& t, int epochs, int batch)
{
    std::printf(
        "train: epochs=%d batch=%d lr=%.6g lr_min_frac=%.6g lr_decay_epochs=%d "
        "restore_best=%s\n",
        epochs, batch,
        static_cast<double>(t.lr),
        static_cast<double>(t.lr_min_frac),
        t.lr_decay_epochs,
        t.restore_best ? "true" : "false");
    std::fflush(stdout);
}

} // namespace lcn_ex
