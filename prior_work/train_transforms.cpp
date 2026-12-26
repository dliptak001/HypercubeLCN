// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 David Charles Liptak
//
// Train the LCN on one of the transforms, one run at a time.
//
//   python train_transforms_data.py       write the data files, once
//   powershell -File train_transforms_build.ps1
//   build\train_transforms.exe TASK EPOCHS LR MIN_FRAC [SEED] [STOP_AFTER] [INPUT_MAX] [BATCH]
//
// TASK is hadamard, dct, dct_reordered or dct_outputs_reordered (see
// transforms.py). The network is the one of PROTOCOL.md, Task 2: dim 10,
// z_max 10, lookback 4, batch 24, the same data and the same example
// order. MIN_FRAC is the learning rate's floor, as a fraction of LR. The
// comparison's runs are EPOCHS 100 and MIN_FRAC 0.05, and on hadamard
// MIN_FRAC 0.0005 and INPUT_MAX 0.25.
// BATCH is 24 unless given. The settings of the 350-epoch runs are in
// PROTOCOL.md, in the entry of 2026-12-25 about them.
//
// The LCN needs inputs in [-1, 1]. The data files hold normal random
// numbers, which are not, so all inputs and targets are divided by one
// number, which brings the largest input value to INPUT_MAX (default 1). The transform is linear, so it stays
// the same transform. Every RMSE is multiplied by that number again before
// it is printed or saved: 1.0 is still the score of predicting all zeros.
//
// Every step is this repository's own Core and Training, on the library's
// own threads, the way lcn_raman uses them. Each run writes a .txt log and
// a .json file under results/transforms/lcn_two_byte/ (scores from before
// two-byte weights are in lcn_scaled/). A run whose .json exists is not
// repeated. Finished runs that are only rows of results/all_runs.csv
// would be made again. STOP_AFTER ends a run early, for timing, and
// writes nothing; 0 runs to the end.

#include "Core.h"
#include "Rng.h"
#include "Training.h"

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using lcn::Core;
using lcn::CoreConfig;
using lcn::Training;
using lcn::TrainingConfig;

namespace {

constexpr size_t kDim = 10;
constexpr size_t kN = size_t{1} << kDim;
constexpr size_t kLayers = kDim;
constexpr size_t kSpan = 4;
constexpr size_t kDefaultBatch = 24;
constexpr size_t kThreads = 8;
constexpr size_t kFit = 10000;
constexpr size_t kVal = 2000;

std::FILE* g_log = nullptr;

void Say(const char* fmt, ...)
{
    char line[512];
    va_list ap;
    va_start(ap, fmt);
    std::vsnprintf(line, sizeof line, fmt, ap);
    va_end(ap);
    for (std::FILE* f : {stdout, g_log})
    {
        if (!f)
            continue;
        std::fprintf(f, "%s\n", line);
        std::fflush(f);
    }
}

// Reads the exponent bits: -ffast-math may drop std::isfinite.
bool Finite(double x)
{
    return ((std::bit_cast<uint64_t>(x) >> 52) & 0x7FF) != 0x7FF;
}

struct Split
{
    std::vector<float> x, y;
    size_t count = 0;
};

Split ReadSplit(std::ifstream& in, size_t count)
{
    Split s{std::vector<float>(count * kN), std::vector<float>(count * kN), count};
    const auto bytes = static_cast<std::streamsize>(count * kN * sizeof(float));
    in.read(reinterpret_cast<char*>(s.x.data()), bytes);
    in.read(reinterpret_cast<char*>(s.y.data()), bytes);
    if (!in)
        throw std::runtime_error("data file is too short");
    return s;
}

// Largest input value, by size, over both splits.
float LargestInput(const Split& a, const Split& b)
{
    float m = 0.0f;
    for (const Split* s : {&a, &b})
        for (const float v : s->x)
            m = std::max(m, std::fabs(v));
    return m;
}

void Divide(Split& s, float by)
{
    for (std::vector<float>* part : {&s.x, &s.y})
        for (float& v : *part)
            v /= by;
}

// In the data's own units: scale is what the data was divided by.
double Rmse(Core& core, const Split& s, double scale)
{
    constexpr size_t kGroup = 64;
    std::vector<float> out(kGroup * kN);
    double sse = 0.0;
    for (size_t first = 0; first < s.count; first += kGroup)
    {
        const size_t count = std::min(kGroup, s.count - first) * kN;
        core.Forward(std::span(s.x).subspan(first * kN, count),
                     std::span(out).first(count));
        const float* y = s.y.data() + first * kN;
        for (size_t v = 0; v < count; ++v)
        {
            const double d = static_cast<double>(out[v]) - y[v];
            sse += d * d;
        }
    }
    return scale * std::sqrt(sse / static_cast<double>(s.count * kN));
}

int Main(int argc, char** argv)
{
    if (argc < 5)
    {
        std::fprintf(stderr, "usage: train_transforms TASK EPOCHS LR MIN_FRAC [SEED] [STOP_AFTER] "
                             "[INPUT_MAX] [BATCH]\n");
        return 2;
    }
    const std::string task = argv[1];
    if (task != "hadamard" && task != "dct" && task != "dct_reordered"
        && task != "dct_outputs_reordered")
        throw std::runtime_error(
            "TASK must be hadamard, dct, dct_reordered or dct_outputs_reordered");
    const int epochs = std::atoi(argv[2]);
    const double lr = std::atof(argv[3]);
    const double min_frac = std::atof(argv[4]);
    const uint64_t seed = argc > 5 ? std::strtoull(argv[5], nullptr, 10) : 1;
    const int stop_after = argc > 6 ? std::atoi(argv[6]) : 0;
    const double input_max = argc > 7 ? std::atof(argv[7]) : 1.0;
    const int batch_arg = argc > 8 ? std::atoi(argv[8]) : static_cast<int>(kDefaultBatch);
    if (epochs < 1)
        throw std::runtime_error("EPOCHS must be at least 1");
    if (!(input_max > 0.0 && input_max <= 1.0))
        throw std::runtime_error("INPUT_MAX must be above 0 and at most 1");
    if (batch_arg < 1 || static_cast<size_t>(batch_arg) > kFit)
        throw std::runtime_error("BATCH must be from 1 to 10000");
    const auto batch = static_cast<size_t>(batch_arg);

    const fs::path here = fs::absolute(argv[0]).parent_path().parent_path();
    const fs::path dir = here / "results" / "transforms" / "lcn_two_byte";
    char input[32] = "";
    if (input_max != 1.0)
        std::snprintf(input, sizeof input, "_in%g", input_max);
    char batch_tag[32] = "";
    if (batch != kDefaultBatch)
        std::snprintf(batch_tag, sizeof batch_tag, "_b%zu", batch);
    char name[160];
    std::snprintf(name, sizeof name, "%s_ep%d_lr%g_min%g%s%s_s%llu", task.c_str(), epochs,
                  lr, min_frac, input, batch_tag, static_cast<unsigned long long>(seed));
    const fs::path json = dir / (std::string(name) + ".json");
    if (!stop_after)
    {
        if (fs::exists(json))
            throw std::runtime_error("already done: " + json.string());
        fs::create_directories(dir);
        g_log = std::fopen((dir / (std::string(name) + ".txt")).string().c_str(), "wb");
        if (!g_log)
            throw std::runtime_error("cannot write the log");
    }

    const fs::path data = here / "cache" / (task + "_dim10.f32");
    std::ifstream in(data, std::ios::binary);
    if (!in)
        throw std::runtime_error("run train_transforms_data.py first: no " + data.string());
    Split fit = ReadSplit(in, kFit);
    Split val = ReadSplit(in, kVal);
    const float scale = LargestInput(fit, val) / static_cast<float>(input_max);
    Divide(fit, scale);
    Divide(val, scale);

    auto core = Core::Create(CoreConfig{
        .dim = kDim, .seed = seed, .z_max = kLayers, .gather_span = kSpan,
        .threads = kThreads, .pin_threads = true});
    const TrainingConfig cfg{.lr = static_cast<float>(lr),
                             .lr_min_frac = static_cast<float>(min_frac)};
    Training train(*core, cfg);

    const size_t nw = core->Threads();
    const size_t weights = core->Weights().size() + core->Shared().size();
    Say("dim=%zu z_max=%zu gather_span=%zu |w|=%zu seed=%llu batch=%zu threads=%zu pinned=%zu",
        core->Dim(), core->ZMax(), core->GatherSpan(), weights,
        static_cast<unsigned long long>(seed), batch, nw, core->PinnedThreads());
    Say("task=%s epochs=%d lr=%g lr_min_frac=%g", task.c_str(), epochs, lr, min_frac);
    Say("inputs and targets divided by %.6f; largest input now %.6f",
        static_cast<double>(scale), static_cast<double>(LargestInput(fit, val)));

    std::vector<size_t> order(kFit);
    std::iota(order.begin(), order.end(), size_t{0});
    std::mt19937_64 rng(seed);
    const size_t n_use = kFit - kFit % batch;

    std::vector<float> xs(batch * kN), ys(batch * kN);
    std::vector<double> curve;
    double best = 0.0;
    int best_epoch = -1;
    std::vector<int16_t> best_w; // the best epoch's weights
    std::vector<float> best_shared;
    bool ok = true;
    const auto t0 = std::chrono::steady_clock::now();
    const auto elapsed = [&] {
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    };
    for (int epoch = 0; epoch < epochs; ++epoch)
    {
        train.SetEpoch(epoch, epochs);
        RngShuffle(order, rng);
        for (size_t start = 0; start < n_use; start += batch)
        {
            for (size_t b = 0; b < batch; ++b)
            {
                const size_t i = order[start + b] * kN;
                std::copy_n(fit.x.data() + i, kN, xs.data() + b * kN);
                std::copy_n(fit.y.data() + i, kN, ys.data() + b * kN);
            }
            train.Step(xs, ys);
        }
        const double score = Rmse(*core, val, scale);
        if (!Finite(score))
        {
            Say("epoch=%d diverged", epoch);
            ok = false;
            break;
        }
        curve.push_back(score);
        if (best_epoch < 0 || score < best)
        {
            best = score;
            best_epoch = epoch;
            best_w.assign(core->Weights().begin(), core->Weights().end());
            best_shared.assign(core->Shared().begin(), core->Shared().end());
        }
        Say("epoch=%d/%d lr=%.3g val_rmse=%.6f t=%.1fs", epoch, epochs,
            static_cast<double>(train.Lr()), score, elapsed());
        if (stop_after && epoch + 1 >= stop_after)
        {
            Say("stopped early; nothing saved");
            return 0;
        }
    }
    const double seconds = elapsed();

    double fit_rmse = 0.0;
    if (ok)
    {
        core->LoadWeights(best_w, best_shared);
        fit_rmse = Rmse(*core, fit, scale);
        Say("done in %.1fs  best_epoch=%d  train_rmse=%.6f  val_rmse=%.6f",
            seconds, best_epoch, fit_rmse, best);
    }

    const fs::path tmp = json.string() + ".writing";
    {
        std::ofstream out(tmp, std::ios::binary);
        out.precision(17);
        out << "{\n \"task\": \"" << task << "\",\n \"net\": \"lcn\",\n \"dim\": " << kDim
            << ",\n \"z_max\": " << kLayers << ",\n \"gather_span\": " << kSpan
            << ",\n \"weights\": " << weights << ",\n \"epochs\": " << epochs
            << ",\n \"lr\": " << lr << ",\n \"lr_min_frac\": " << min_frac
            << ",\n \"divided_by\": " << scale
            << ",\n \"seed\": " << seed << ",\n \"batch\": " << batch
            << ",\n \"threads\": " << nw << ",\n \"seconds\": " << seconds
            << ",\n \"trained_by\": \"train_transforms.cpp, this repository's Core and Training\""
            << ",\n \"status\": \"" << (ok ? "ok" : "diverged")
            << "\",\n \"epochs_run\": " << curve.size()
            << ",\n \"best_epoch\": " << best_epoch;
        if (ok)
            out << ",\n \"best_score\": " << best << ",\n \"last_score\": " << curve.back()
                << ",\n \"fit_rmse_at_best\": " << fit_rmse;
        else
            out << ",\n \"best_score\": null,\n \"last_score\": null,\n \"fit_rmse_at_best\": null";
        out << ",\n \"val_curve\": [";
        for (size_t i = 0; i < curve.size(); ++i)
            out << (i ? ",\n  " : "\n  ") << curve[i];
        out << "\n ]\n}\n";
        if (!out)
            throw std::runtime_error("cannot write " + tmp.string());
    }
    fs::rename(tmp, json);
    return 0;
}

} // namespace

int main(int argc, char** argv)
{
    try
    {
        return Main(argc, argv);
    }
    catch (const std::exception& e)
    {
        std::fprintf(stderr, "train_transforms: %s\n", e.what());
        return 1;
    }
}
