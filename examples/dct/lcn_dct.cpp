// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 David Charles Liptak

#include "Core.h"
#include "Rng.h"
#include "Training.h"
#include "print_config.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <fstream>
#include <numbers>
#include <numeric>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

using lcn::Core;
using lcn::CoreConfig;
using lcn::Training;
using lcn::TrainingConfig;

// Teach the network a discrete cosine transform (DCT-II) of 1,024 values
// from examples alone. The program makes its own data: signals of random
// numbers and their exact transforms.
//
// Three sets are made. The network trains on the first. After every epoch
// it is scored on the second, and the best epoch is kept. The third is
// used once, at the end, so its score played no part in any choice.
//
// Errors are RMSE. The random signals have a size (root mean square) of
// about 1, and the transform keeps it, so always answering zero scores 1.0.

static constexpr size_t kDim = 10;
static constexpr size_t kN = size_t{1} << kDim;

static constexpr size_t kTrainCount = 10000;
static constexpr size_t kValCount = 2000;
static constexpr size_t kTestCount = 2000;
static constexpr uint64_t kDataSeed = 20261225;
static constexpr uint64_t kShuffleSeed = 1;

static constexpr int kEpochs = 350;
static constexpr size_t kBatch = 24;

// Threads the network trains and scores on. The results are the same for
// any number.
static constexpr size_t kThreads = 8;

// Signals are multiplied by this before they go in, and results are divided
// by it. It has to keep every input in [-1, 1], and it does: RngNormal never
// goes beyond 6. It is this small because the transform is linear and tanh
// is close to linear only for small values.
static constexpr float kScale = 0.02f;

// Where the file that plot_dct.py draws is written.
static constexpr const char* kOutDir = "C:/HypercubeLCN/Dct";

static CoreConfig MakeCoreConfig()
{
    return CoreConfig{
        .dim = kDim,
        .seed = 1,
        .z_max = 14, // more than dim: with 10 the error is several times larger
        .gather_span = 4,
        .threads = kThreads,
        .pin_threads = true, // steady run times on mixed fast/slow cores
    };
}

static TrainingConfig MakeTrainConfig()
{
    return TrainingConfig{
        .lr = 8e-2f,
        .lr_min_frac = 5e-4f,
        .restore_best = true,
    };
}

// Which value of the signal goes in at vertex v: the even positions going
// up, then the odd ones going down.
static size_t SignalIndex(size_t v)
{
    return v < kN / 2 ? 2 * v : 2 * (kN - v) - 1;
}

// Which coefficient comes out at vertex v: v's bits read backwards. Both
// orders are common in fast algorithms for this transform, which combine
// values whose positions differ in one bit, as the cube's edges do.
static size_t CoefficientIndex(size_t v)
{
    size_t k = 0;
    for (size_t bit = 0; bit < kDim; ++bit)
        k |= ((v >> bit) & 1) << (kDim - 1 - bit);
    return k;
}

// The exact transform, as a matrix: row k, column j. Scaled so that a
// signal and its transform have the same size.
static std::vector<double> DctMatrix()
{
    std::vector<double> m(kN * kN);
    const double n = static_cast<double>(kN);
    for (size_t k = 0; k < kN; ++k)
    {
        const double scale = std::sqrt((k == 0 ? 1.0 : 2.0) / n);
        for (size_t j = 0; j < kN; ++j)
        {
            m[k * kN + j] = scale * std::cos(
                std::numbers::pi * static_cast<double>((2 * j + 1) * k) / (2.0 * n));
        }
    }
    return m;
}

// Input and target fields, one after another, in vertex order and scaled.
struct FieldSet
{
    std::vector<float> inputs, targets;
    size_t count = 0;
};

// Add one signal and its exact transform.
static void AddSignal(FieldSet& set, const std::vector<double>& dct,
                      const std::vector<double>& signal)
{
    for (size_t v = 0; v < kN; ++v)
        set.inputs.push_back(static_cast<float>(kScale * signal[SignalIndex(v)]));
    for (size_t v = 0; v < kN; ++v)
    {
        const double* row = dct.data() + CoefficientIndex(v) * kN;
        double sum = 0.0;
        for (size_t j = 0; j < kN; ++j)
            sum += row[j] * signal[j];
        set.targets.push_back(static_cast<float>(kScale * sum));
    }
    ++set.count;
}

static FieldSet RandomSignals(size_t count, const std::vector<double>& dct,
                              std::mt19937_64& rng)
{
    FieldSet set;
    set.inputs.reserve(count * kN);
    set.targets.reserve(count * kN);
    std::vector<double> signal(kN);
    for (size_t i = 0; i < count; ++i)
    {
        for (double& x : signal)
            x = RngNormal(rng);
        AddSignal(set, dct, signal);
    }
    return set;
}

// RMSE of the network's transforms, in the signals' own units.
static double Rmse(Core& core, const FieldSet& set)
{
    std::vector<float> out(set.inputs.size());
    core.Forward(set.inputs, out);
    double sum = 0.0;
    for (size_t i = 0; i < out.size(); ++i)
    {
        const double e = static_cast<double>(out[i]) - set.targets[i];
        sum += e * e;
    }
    return std::sqrt(sum / static_cast<double>(out.size())) / kScale;
}

static void Train(Core& core, Training& train, const FieldSet& data,
                  const FieldSet& val)
{
    std::vector<size_t> order(data.count);
    std::iota(order.begin(), order.end(), size_t{0});
    std::mt19937_64 rng(kShuffleSeed);
    std::vector<float> inputs(kBatch * kN), targets(kBatch * kN);

    for (int epoch = 0; epoch < kEpochs; ++epoch)
    {
        train.SetEpoch(epoch, kEpochs);
        RngShuffle(order, rng);
        // Whole batches only. The few signals left over change every epoch.
        for (size_t start = 0; start + kBatch <= data.count; start += kBatch)
        {
            for (size_t b = 0; b < kBatch; ++b)
            {
                const size_t from = order[start + b] * kN;
                std::copy_n(data.inputs.data() + from, kN, inputs.data() + b * kN);
                std::copy_n(data.targets.data() + from, kN, targets.data() + b * kN);
            }
            train.Step(inputs, targets);
        }
        const double rmse = Rmse(core, val);
        train.Observe(static_cast<float>(rmse), epoch);
        std::printf("epoch=%d/%d lr=%.3g val_rmse=%.6f\n", epoch, kEpochs,
                    static_cast<double>(train.Lr()), rmse);
        std::fflush(stdout);
    }
    train.RestoreBest();
}

// Write one signal of a set, its exact transform and the network's, for
// plot_dct.py: one line per position or coefficient, in natural order.
static void WriteSignal(Core& core, const FieldSet& set, size_t index)
{
    const auto input = std::span(set.inputs).subspan(index * kN, kN);
    const auto target = std::span(set.targets).subspan(index * kN, kN);
    core.Forward(input);

    std::vector<float> signal(kN), exact(kN), network(kN);
    for (size_t v = 0; v < kN; ++v)
    {
        signal[SignalIndex(v)] = input[v] / kScale;
        exact[CoefficientIndex(v)] = target[v] / kScale;
        network[CoefficientIndex(v)] = core.Output()[v] / kScale;
    }

    const std::string path = std::string(kOutDir) + "/test_signal.csv";
    std::ofstream out(path);
    out.precision(9);
    out << "signal,exact,network\n";
    for (size_t i = 0; i < kN; ++i)
        out << signal[i] << ',' << exact[i] << ',' << network[i] << '\n';
    if (!out)
        throw std::runtime_error("cannot write " + path);
    std::printf("wrote %s\n", path.c_str());
}

int main()
{
    try
    {
        std::filesystem::create_directories(kOutDir);
        std::printf("making the data\n");
        std::fflush(stdout);
        const std::vector<double> dct = DctMatrix();
        std::mt19937_64 rng(kDataSeed);
        const FieldSet data = RandomSignals(kTrainCount, dct, rng);
        const FieldSet val = RandomSignals(kValCount, dct, rng);
        const FieldSet test = RandomSignals(kTestCount, dct, rng);

        const TrainingConfig train_cfg = MakeTrainConfig();
        auto core = Core::Create(MakeCoreConfig());
        Training train(*core, train_cfg);

        std::printf("train=%zu val=%zu test=%zu\n", data.count, val.count, test.count);
        lcn_ex::PrintCoreConfig(*core);
        lcn_ex::PrintTrainingConfig(train_cfg, kEpochs, static_cast<int>(kBatch));

        const auto t0 = std::chrono::steady_clock::now();
        Train(*core, train, data, val);
        const auto t1 = std::chrono::steady_clock::now();
        std::printf("trained time=%.1fs\n",
                    std::chrono::duration<double>(t1 - t0).count());
        std::printf("restore_best epoch=%d val_rmse=%.6f\n", train.BestEpoch(),
                    static_cast<double>(train.BestMetric()));
        std::printf("train_rmse=%.6f test_rmse=%.6f\n", Rmse(*core, data),
                    Rmse(*core, test));

        WriteSignal(*core, test, 0);
        return 0;
    }
    catch (const std::exception& e)
    {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
