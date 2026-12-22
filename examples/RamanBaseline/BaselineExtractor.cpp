// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 David Charles Liptak

#include "BaselineExtractor.h"
#include "RamanDataset.h"
#include "RamanNorm.h"
#include "Rng.h"
#include "worker_pool.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <system_error>
#include <vector>

namespace {

// Weight-file format tag ('LCN' + format version). 4 = the weights as
// Core::Weights orders them (neighbor weights, then self-tap numbers),
// plus the placement (embed mode and shape) the vertices were trained
// under. Per-vertex weights are only meaningful under that same map.
constexpr char kMagic[4] = {'L', 'C', 'N', '4'};

// Sanity check before training: normalize then denormalize one real
// spectrum and require it back within 0.01 counts.
void CheckRoundTrip(std::span<const float> spec)
{
    const auto nrm = RamanNorm::FromSpectrum(spec);
    std::vector<float> mapped(kN);
    std::vector<float> back(kN);
    nrm.Apply(spec, mapped);
    nrm.Invert(mapped, back);
    for (size_t j = 0; j < kN; ++j)
    {
        if (std::fabs(back[j] - spec[j]) > 1e-2f)
        {
            throw std::runtime_error(
                "BaselineExtractor: spectrum denorm round-trip failed");
        }
    }
}

// An empty shape means one axis of length N.
GridConfig ResolveGrid(GridConfig grid, size_t n)
{
    if (grid.shape.empty())
        grid.shape = {n};
    return grid;
}

} // namespace

BaselineExtractor::BaselineExtractor()
    : BaselineExtractor(MakeCoreConfig(), MakeTrainConfig(), MakeGridConfig())
{
}

BaselineExtractor::BaselineExtractor(const CoreConfig& core_cfg,
                                     const TrainingConfig& train_cfg,
                                     const GridConfig& grid_cfg)
    : core_cfg_(core_cfg), train_cfg_(train_cfg),
      core_(Core::Create(core_cfg)),
      train_(std::make_unique<Training>(*core_, train_cfg)),
      grid_cfg_(ResolveGrid(grid_cfg, core_->N())),
      embedding_(grid_cfg_.shape, grid_cfg_.embed)
{
    // IO is grid indices 0 .. kN-1. A wider cube (dim > 11) leaves the
    // rest of the grid as free hidden units: zero-fed on input,
    // unconstrained by the loss.
    const size_t n = core_->N();
    if (n < kN)
        throw std::logic_error("BaselineExtractor: cube must have N >= 2048");
    if (embedding_.N() != n)
        throw std::invalid_argument(
            "BaselineExtractor: grid shape must multiply to N");
    // Training::Loss constrains a vertex prefix, so the kN bins have to
    // sit on vertices 0 .. kN-1 (in any order within them). Under None
    // the table is empty and bin i is vertex i.
    const std::span<const uint32_t> bin_of_vertex = embedding_.GridIndexOfVertex();
    for (size_t v = 0; v < kN && !bin_of_vertex.empty(); ++v)
    {
        if (bin_of_vertex[v] >= kN)
            throw std::invalid_argument(
                "BaselineExtractor: the placement must put the spectrum "
                "(grid indices 0 .. 2047) on vertices 0 .. 2047");
    }
}

void BaselineExtractor::Train(const RamanSplit& split, EpochTick tick)
{
    if (split.spectra.size() != split.count * kN
        || split.baselines.size() != split.count * kN)
    {
        throw std::invalid_argument(
            "BaselineExtractor::Train: count does not match buffer size");
    }
    if (split.count == 0)
        throw std::invalid_argument("BaselineExtractor::Train: empty split");
    if (kBatch < 1)
        throw std::invalid_argument("BaselineExtractor::Train: kBatch must be >= 1");

    RamanNorm::Check();
    CheckRoundTrip(split.Spectrum(0));

    const size_t batch = static_cast<size_t>(kBatch);
    // dw_ is a sum. Drop a short tail so every Adam step sees `batch`
    // samples. If the split is smaller than one batch, use it as-is.
    size_t n_use = split.count - (split.count % batch);
    if (n_use == 0)
        n_use = split.count;

    std::vector<size_t> order(split.count);
    std::iota(order.begin(), order.end(), 0);
    std::mt19937_64 rng(kShuffleSeed);

    // Data-parallel workers: a private Core + Training each (the worker
    // Adam moments are never stepped), plus per-thread IO buffers. The
    // Trainings are new for every Train call and released at its end.
    EnsureWorkers();
    lcn_ex::WorkerPool& pool = *pool_;
    std::vector<Worker>& workers = workers_;
    for (Worker& wk : workers)
        wk.train = std::make_unique<Training>(*wk.core, train_cfg_);
    const size_t nw = workers.size();
    // The worker gradients, in worker order, for the merge.
    std::vector<std::span<const float>> grads;
    grads.reserve(nw);
    for (const Worker& wk : workers)
        grads.emplace_back(wk.train->Grad());

    for (int epoch = 0; epoch < kEpochs; ++epoch)
    {
        train_->SetEpoch(epoch, kEpochs);
        RngShuffle(order, rng);
        float loss_sum = 0.f;
        size_t nseen = 0;
        for (size_t start = 0; start < n_use; start += batch)
        {
            const size_t n = std::min(batch, n_use - start);
            // Workers: Forward/Loss/Backward over a strided share of the
            // batch, each into its private gradient. Their Cores read
            // the main weights directly.
            pool.Run([&](size_t wi) {
                Worker& wk = workers[wi];
                wk.train->ZeroGrad();
                wk.loss_sum = 0.f;
                for (size_t b = wi; b < n; b += nw)
                {
                    const auto spec = split.Spectrum(order[start + b]);
                    const auto lab = split.Baseline(order[start + b]);
                    const auto nrm = RamanNorm::FromSpectrum(spec);
                    // Bin order -> vertex order for both the input and
                    // the label. The bins sit on vertices 0 .. kN-1, so
                    // the kN-wide loss covers exactly the spectrum.
                    nrm.Apply(spec, std::span(wk.grid).first(kN));
                    embedding_.Transform(wk.grid, wk.x);
                    nrm.Apply(lab, std::span(wk.grid).first(kN));
                    embedding_.Transform(wk.grid, wk.y);
                    wk.core->Forward(wk.x.data());
                    wk.loss_sum += wk.train->Loss(wk.y.data(), kN);
                    wk.train->Backward();
                }
            });
            // Merge and step, also on the pool: each worker takes a
            // share of the weights, adds up the worker gradients for it
            // in fixed worker order (deterministic for a given kThreads)
            // and takes the Adam step.
            train_->BeginStep();
            pool.Run([&](size_t wi) { train_->StepPart(grads, wi, nw); });
            float batch_loss = 0.f;
            for (const Worker& wk : workers)
                batch_loss += wk.loss_sum;
            loss_sum += batch_loss;
            nseen += n;
        }
        const float mean_loss = loss_sum / static_cast<float>(nseen);
        float metric = mean_loss;
        if (tick)
            metric = tick(epoch, mean_loss);
        train_->Observe(metric, epoch);
    }
    train_->RestoreBest();
    for (Worker& wk : workers)
        wk.train.reset();
}

void BaselineExtractor::EnsureWorkers()
{
    if (pool_)
        return;
    auto pool = std::make_unique<lcn_ex::WorkerPool>(kThreads);
    std::vector<Worker> workers;
    workers.reserve(pool->Size());
    for (size_t i = 0; i < pool->Size(); ++i)
    {
        Worker wk;
        wk.core = Core::CreateBorrowing(*core_);
        wk.grid.assign(core_->N(), 0.f);
        wk.x.assign(core_->N(), 0.f);
        wk.y.assign(core_->N(), 0.f);
        wk.back.assign(core_->N(), 0.f);
        wk.pred.assign(kN, 0.f);
        workers.push_back(std::move(wk));
    }
    workers_ = std::move(workers);
    pool_ = std::move(pool);
}

size_t BaselineExtractor::Threads()
{
    EnsureWorkers();
    return pool_->Size();
}

size_t BaselineExtractor::PinnedThreads()
{
    EnsureWorkers();
    return pool_->Pinned();
}

void BaselineExtractor::PredictEach(
    const RamanSplit& split,
    const std::function<void(size_t, std::span<const float>)>& sink)
{
    if (split.spectra.size() != split.count * kN)
    {
        throw std::invalid_argument(
            "BaselineExtractor::PredictEach: count does not match buffer size");
    }
    EnsureWorkers();
    const size_t nw = workers_.size();
    pool_->Run([&](size_t wi) {
        Worker& wk = workers_[wi];
        for (size_t i = wi; i < split.count; i += nw)
        {
            // The same steps as Predict, on this thread's Core.
            const auto spectrum = split.Spectrum(i);
            const auto nrm = RamanNorm::FromSpectrum(spectrum);
            nrm.Apply(spectrum, std::span(wk.grid).first(kN));
            embedding_.Transform(wk.grid, wk.x);
            wk.core->Forward(wk.x.data());
            embedding_.InverseTransform(wk.core->Output(), wk.back);
            nrm.Invert(std::span<const float>(wk.back).first(kN), wk.pred);
            sink(i, wk.pred);
        }
    });
}

void BaselineExtractor::Predict(std::span<const float> spectrum,
                                std::span<float> baseline)
{
    if (spectrum.size() != kN || baseline.size() != kN)
    {
        throw std::invalid_argument(
            "BaselineExtractor::Predict: spectrum and baseline size must equal kN");
    }

    const auto nrm = RamanNorm::FromSpectrum(spectrum);
    std::vector<float> grid(core_->N(), 0.f); // bin order; tail stays zero
    std::vector<float> x(core_->N());         // vertex order
    nrm.Apply(spectrum, std::span(grid).first(kN));
    embedding_.Transform(grid, x);
    core_->Forward(x.data());
    embedding_.InverseTransform(core_->Output(), grid);
    nrm.Invert(std::span<const float>(grid).first(kN), baseline);
}

void BaselineExtractor::SaveWeights(const std::string& path_stem) const
{
    if (path_stem.empty())
    {
        throw std::invalid_argument(
            "BaselineExtractor::SaveWeights: empty path_stem");
    }

    namespace fs = std::filesystem;
    const fs::path stem(path_stem);
    if (stem.has_parent_path())
        fs::create_directories(stem.parent_path());

    const fs::path dst = stem.string() + ".w";
    const fs::path tmp = stem.string() + ".w.writing";

    {
        std::ofstream out(tmp, std::ios::binary);
        if (!out)
            throw std::runtime_error("cannot open " + tmp.string());
        const auto& w = core_->Weights();
        const uint32_t dim = static_cast<uint32_t>(core_->Dim());
        const uint32_t z_max = static_cast<uint32_t>(core_->ZMax());
        const uint32_t span = static_cast<uint32_t>(core_->GatherSpan());
        const uint64_t nw = static_cast<uint64_t>(w.size());
        const GridConfig& cfg = grid_cfg_;
        const auto embed = static_cast<uint32_t>(cfg.embed);
        const auto rank = static_cast<uint32_t>(cfg.shape.size());
        out.write(kMagic, 4);
        out.write(reinterpret_cast<const char*>(&dim), sizeof(dim));
        out.write(reinterpret_cast<const char*>(&z_max), sizeof(z_max));
        out.write(reinterpret_cast<const char*>(&span), sizeof(span));
        out.write(reinterpret_cast<const char*>(&embed), sizeof(embed));
        out.write(reinterpret_cast<const char*>(&rank), sizeof(rank));
        for (size_t axis : cfg.shape)
        {
            const auto a = static_cast<uint64_t>(axis);
            out.write(reinterpret_cast<const char*>(&a), sizeof(a));
        }
        out.write(reinterpret_cast<const char*>(&nw), sizeof(nw));
        out.write(reinterpret_cast<const char*>(w.data()),
                  static_cast<std::streamsize>(nw * sizeof(float)));
        if (!out)
            throw std::runtime_error("write failed " + tmp.string());
    }

    std::error_code ec;
    fs::remove(dst, ec);
    fs::rename(tmp, dst);
}

void BaselineExtractor::LoadWeights(const std::string& path_stem)
{
    if (path_stem.empty())
    {
        throw std::invalid_argument(
            "BaselineExtractor::LoadWeights: empty path_stem");
    }

    const std::filesystem::path src(path_stem + ".w");
    std::ifstream in(src, std::ios::binary);
    if (!in)
        throw std::runtime_error("cannot open " + src.string());

    char magic[4] = {};
    uint32_t dim = 0;
    uint32_t z_max = 0;
    uint32_t span = 0;
    uint32_t embed = 0;
    uint32_t rank = 0;
    uint64_t nw = 0;
    in.read(magic, 4);
    if (in && std::string(magic, magic + 3) == "LCN" && magic[3] != kMagic[3])
    {
        throw std::runtime_error(
            "LoadWeights: " + src.string() + " is format LCN" + magic[3]
            + ", not LCN" + kMagic[3] + "; retrain");
    }
    in.read(reinterpret_cast<char*>(&dim), sizeof(dim));
    in.read(reinterpret_cast<char*>(&z_max), sizeof(z_max));
    in.read(reinterpret_cast<char*>(&span), sizeof(span));
    in.read(reinterpret_cast<char*>(&embed), sizeof(embed));
    in.read(reinterpret_cast<char*>(&rank), sizeof(rank));
    if (!in || std::string(magic, magic + 4) != std::string(kMagic, kMagic + 4))
        throw std::runtime_error("LoadWeights: bad magic " + src.string());
    if (rank > 32)
        throw std::runtime_error("LoadWeights: bad shape rank " + src.string());
    std::vector<size_t> shape(rank);
    for (size_t& axis : shape)
    {
        uint64_t a = 0;
        in.read(reinterpret_cast<char*>(&a), sizeof(a));
        axis = static_cast<size_t>(a);
    }
    in.read(reinterpret_cast<char*>(&nw), sizeof(nw));
    if (!in)
        throw std::runtime_error("LoadWeights: short header " + src.string());
    const GridConfig& cfg = grid_cfg_;
    if (embed != static_cast<uint32_t>(cfg.embed) || shape != cfg.shape)
        throw std::runtime_error(
            "LoadWeights: placement mismatch (file was trained under a "
            "different embed mode or shape) " + src.string());
    if (dim != core_->Dim())
        throw std::runtime_error("LoadWeights: dim mismatch");
    if (z_max != core_->ZMax())
        throw std::runtime_error("LoadWeights: z_max mismatch");
    if (span != core_->GatherSpan())
        throw std::runtime_error("LoadWeights: gather_span mismatch");
    if (nw != core_->Weights().size())
        throw std::runtime_error("LoadWeights: weight count mismatch");

    std::vector<float> w(static_cast<size_t>(nw));
    in.read(reinterpret_cast<char*>(w.data()),
            static_cast<std::streamsize>(nw * sizeof(float)));
    if (!in)
        throw std::runtime_error("LoadWeights: short read " + src.string());
    core_->LoadWeights(w.data(), w.size());
}
