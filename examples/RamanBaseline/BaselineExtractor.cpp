// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 David Charles Liptak

#include "BaselineExtractor.h"
#include "RamanDataset.h"
#include "RamanNorm.h"
#include "Rng.h"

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

// Weight-file format tag ('LCN' + format version). 5 = Core::Weights, two
// bytes each, then Core::Shared, plus the placement (embed mode and shape)
// the vertices were trained under. Per-vertex weights are only meaningful
// under that same map.
constexpr char kMagic[4] = {'L', 'C', 'N', '5'};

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

BaselineExtractor::BaselineExtractor(const lcn::CoreConfig& core_cfg,
                                     const lcn::TrainingConfig& train_cfg,
                                     const GridConfig& grid_cfg)
    : core_cfg_(core_cfg), train_cfg_(train_cfg),
      core_(lcn::Core::Create(core_cfg)),
      train_(std::make_unique<lcn::Training>(*core_, train_cfg)),
      grid_cfg_(ResolveGrid(grid_cfg, core_->N())),
      embedding_(grid_cfg_.shape, grid_cfg_.embed),
      grid_(core_->N(), 0.f), field_(core_->N())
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
    // A target kN wide covers vertices 0 .. kN-1, so the kN bins have to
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

void BaselineExtractor::ToVertices(const RamanNorm& nrm,
                                   std::span<const float> bins,
                                   std::span<float> x)
{
    // the grid past the kN bins is never written: it stays zero
    nrm.Apply(bins, std::span(grid_).first(kN));
    embedding_.Transform(grid_, field_);
    std::copy_n(field_.begin(), x.size(), x.begin());
}

void BaselineExtractor::ToBins(const RamanNorm& nrm,
                               std::span<const float> output,
                               std::span<float> baseline)
{
    embedding_.InverseTransform(output, field_); // field_ is in bin order here
    nrm.Invert(std::span<const float>(field_).first(kN), baseline);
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
    // The gradient is a sum. Drop a short tail so every step sees `batch`
    // samples. If the split is smaller than one batch, use it as-is.
    size_t n_use = split.count - (split.count % batch);
    if (n_use == 0)
        n_use = split.count;

    std::vector<size_t> order(split.count);
    std::iota(order.begin(), order.end(), 0);
    std::mt19937_64 rng(kShuffleSeed);

    // Every spectrum and label once, as the network sees them: normalized
    // and in vertex order. The bins sit on vertices 0 .. kN-1, so a label
    // is kN wide even on a larger cube.
    const size_t n = core_->N();
    std::vector<float> fields(split.count * n);
    std::vector<float> labels(split.count * kN);
    for (size_t i = 0; i < split.count; ++i)
    {
        const auto nrm = RamanNorm::FromSpectrum(split.Spectrum(i));
        ToVertices(nrm, split.Spectrum(i), std::span(fields).subspan(i * n, n));
        ToVertices(nrm, split.Baseline(i), std::span(labels).subspan(i * kN, kN));
    }

    std::vector<float> xs(batch * n);
    std::vector<float> ys(batch * kN);
    for (int epoch = 0; epoch < kEpochs; ++epoch)
    {
        train_->SetEpoch(epoch, kEpochs);
        RngShuffle(order, rng);
        double loss_sum = 0.0;
        for (size_t start = 0; start < n_use; start += batch)
        {
            const size_t count = std::min(batch, n_use - start);
            for (size_t b = 0; b < count; ++b)
            {
                const size_t i = order[start + b];
                std::copy_n(fields.data() + i * n, n, xs.data() + b * n);
                std::copy_n(labels.data() + i * kN, kN, ys.data() + b * kN);
            }
            loss_sum += train_->Step(std::span(xs).first(count * n),
                                     std::span(ys).first(count * kN));
        }
        const auto mean_loss =
            static_cast<float>(loss_sum / static_cast<double>(n_use));
        float metric = mean_loss;
        if (tick)
            metric = tick(epoch, mean_loss);
        train_->Observe(metric, epoch);
    }
    train_->RestoreBest();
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
    // Many at a time: far quicker than one Forward for each.
    constexpr size_t kGroup = 64;
    const size_t n = core_->N();
    std::vector<float> xs(std::min(kGroup, split.count) * n);
    std::vector<float> outs(xs.size());
    std::vector<float> baseline(kN);
    for (size_t start = 0; start < split.count; start += kGroup)
    {
        const size_t count = std::min(kGroup, split.count - start);
        for (size_t b = 0; b < count; ++b)
        {
            const auto spectrum = split.Spectrum(start + b);
            ToVertices(RamanNorm::FromSpectrum(spectrum), spectrum,
                       std::span(xs).subspan(b * n, n));
        }
        core_->Forward(std::span(xs).first(count * n),
                       std::span(outs).first(count * n));
        for (size_t b = 0; b < count; ++b)
        {
            ToBins(RamanNorm::FromSpectrum(split.Spectrum(start + b)),
                   std::span(outs).subspan(b * n, n), baseline);
            sink(start + b, baseline);
        }
    }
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
    std::vector<float> x(core_->N());
    ToVertices(nrm, spectrum, x);
    core_->Forward(x);
    ToBins(nrm, core_->Output(), baseline);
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
        const auto w = core_->Weights();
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
                  static_cast<std::streamsize>(w.size_bytes()));
        const auto shared = core_->Shared();
        out.write(reinterpret_cast<const char*>(shared.data()),
                  static_cast<std::streamsize>(shared.size_bytes()));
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

    std::vector<int16_t> w(static_cast<size_t>(nw));
    std::vector<float> shared(core_->Shared().size());
    in.read(reinterpret_cast<char*>(w.data()),
            static_cast<std::streamsize>(std::span(w).size_bytes()));
    in.read(reinterpret_cast<char*>(shared.data()),
            static_cast<std::streamsize>(std::span(shared).size_bytes()));
    if (!in)
        throw std::runtime_error("LoadWeights: short read " + src.string());
    core_->LoadWeights(w, shared);
}
