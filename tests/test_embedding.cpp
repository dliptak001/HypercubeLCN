// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 David Charles Liptak

#include "Embedding.h"
#include "embedding_golden.inc"

#include <bit>
#include <cstdio>
#include <cstring>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <typeinfo>
#include <utility>
#include <vector>

namespace {

int g_passed = 0;
int g_failed = 0;

void Check(bool ok, const char* expr, int line)
{
    if (ok)
    {
        ++g_passed;
        return;
    }
    ++g_failed;
    std::fprintf(stderr, "FAIL %s:%d: %s\n", "tests/test_embedding.cpp", line, expr);
}

#define CHECK(cond) Check(static_cast<bool>(cond), #cond, __LINE__)

EmbeddingMode ModeOf(const char* name)
{
    if (std::strcmp(name, "none") == 0)
        return EmbeddingMode::None;
    if (std::strcmp(name, "axis_gray") == 0)
        return EmbeddingMode::AxisGray;
    if (std::strcmp(name, "hilbert_gray") == 0)
        return EmbeddingMode::HilbertGray;
    throw std::logic_error(name);
}

struct Locality
{
    int edges = 0;
    int h1 = 0;
    int max_h = 0;
    long long sum = 0;
};

// Grid edges: one step along an axis, stopping on the far face.
// Same edges as geom_one in lcn_kdim_embeddings.py (C-order strides).
Locality Measure(const Embedding& emb)
{
    const std::vector<size_t>& shape = emb.Shape();
    const std::vector<uint32_t>& fwd = emb.ForwardPerm();
    std::vector<size_t> stride(shape.size(), 1);
    for (size_t j = shape.size(); j > 1; --j)
        stride[j - 2] = stride[j - 1] * shape[j - 1];

    Locality loc;
    for (size_t axis = 0; axis < shape.size(); ++axis)
    {
        for (size_t i = 0; i < emb.N(); ++i)
        {
            const size_t coord = (i / stride[axis]) % shape[axis];
            if (coord + 1 >= shape[axis])
                continue;
            const uint32_t dist = std::popcount(fwd[i] ^ fwd[i + stride[axis]]);
            ++loc.edges;
            loc.sum += dist;
            if (dist == 1)
                ++loc.h1;
            if (static_cast<int>(dist) > loc.max_h)
                loc.max_h = static_cast<int>(dist);
        }
    }
    return loc;
}

void PrintLocality(const char* name, const char* mode, const Locality& loc)
{
    const double frac = loc.edges == 0 ? 0.0
                                       : static_cast<double>(loc.h1) / static_cast<double>(loc.edges);
    const double mean = loc.edges == 0 ? 0.0
                                       : static_cast<double>(loc.sum) / static_cast<double>(loc.edges);
    std::printf("locality %-10s %-13s edges=%5d h1=%5d frac=%.6f max=%d mean=%.4f\n",
                name, mode, loc.edges, loc.h1, frac, loc.max_h, mean);
}

template <class F>
void ExpectThrow(const char* label, const char* needle, F&& fn)
{
    try
    {
        std::forward<F>(fn)();
        ++g_failed;
        std::fprintf(stderr, "FAIL %s: expected std::invalid_argument containing \"%s\"\n",
                     label, needle);
    }
    catch (const std::invalid_argument& ex)
    {
        if (std::string(ex.what()).find(needle) == std::string::npos)
        {
            ++g_failed;
            std::fprintf(stderr, "FAIL %s: throw was \"%s\", wanted \"%s\"\n",
                         label, ex.what(), needle);
        }
        else
        {
            ++g_passed;
        }
    }
    catch (const std::exception& ex)
    {
        ++g_failed;
        std::fprintf(stderr, "FAIL %s: threw %s (\"%s\"), wanted invalid_argument\n",
                     label, typeid(ex).name(), ex.what());
    }
}

void CheckBijection(const Embedding& emb)
{
    const size_t n = emb.N();
    const std::vector<uint32_t>& fwd = emb.ForwardPerm();
    const std::vector<uint32_t>& inv = emb.InversePerm();
    CHECK(fwd.size() == n);
    CHECK(inv.size() == n);
    std::vector<uint8_t> seen(n, 0);
    bool bijection = true;
    bool bits_agree = true;
    bool round_trip = true;
    for (size_t i = 0; i < n; ++i)
    {
        const uint32_t v = fwd[i];
        if (v >= n || seen[v] != 0)
            bijection = false;
        else
            seen[v] = 1;
        if (v < n && inv[v] != i)
            round_trip = false;
        if (emb.DataToVertex(i) != v)
            bits_agree = false;
        if (emb.VertexToData(emb.DataToVertex(i)) != i)
            round_trip = false;
    }
    for (size_t v = 0; v < n; ++v)
    {
        if (emb.VertexToData(v) != inv[v])
            bits_agree = false;
        if (emb.DataToVertex(emb.VertexToData(v)) != v)
            round_trip = false;
    }
    CHECK(bijection);
    CHECK(bits_agree);
    CHECK(round_trip);
}

void CheckAgainstGolden(const EmbeddingGolden& g)
{
    const Embedding emb(std::span<const size_t>(g.shape, static_cast<size_t>(g.rank)),
                        ModeOf(g.mode));
    CHECK(emb.N() == static_cast<size_t>(g.n));
    CHECK(emb.Dim() == static_cast<size_t>(std::bit_width(static_cast<unsigned>(g.n)) - 1));
    CHECK(emb.Shape().size() == static_cast<size_t>(g.rank));
    CheckBijection(emb);

    int mismatches = 0;
    int first = -1;
    uint32_t got = 0;
    uint32_t want = 0;
    for (int i = 0; i < g.n; ++i)
    {
        if (emb.ForwardPerm()[static_cast<size_t>(i)] != g.forward[i])
        {
            if (first < 0)
            {
                first = i;
                got = emb.ForwardPerm()[static_cast<size_t>(i)];
                want = g.forward[i];
            }
            ++mismatches;
        }
    }
    if (mismatches != 0)
    {
        ++g_failed;
        std::fprintf(stderr,
                     "FAIL golden %s %s: %d mismatches, first index %d got %u want %u\n",
                     g.name, g.mode, mismatches, first, got, want);
    }
    else
    {
        ++g_passed;
    }

    const Locality loc = Measure(emb);
    PrintLocality(g.name, g.mode, loc);
    CHECK(loc.edges == g.edges);
    CHECK(loc.h1 == g.h1);
    CHECK(loc.max_h == g.max_h);
    if (std::strcmp(g.mode, "axis_gray") == 0)
        CHECK(loc.h1 == loc.edges);
}

void CheckOneDimensionalMatch()
{
    for (int i = 0; i < kEmbeddingGoldenCount; ++i)
    {
        const EmbeddingGolden& g = kEmbeddingGoldens[i];
        if (g.rank != 1 || std::strcmp(g.mode, "axis_gray") != 0)
            continue;
        const Embedding axis(std::span<const size_t>(g.shape, 1), EmbeddingMode::AxisGray);
        const Embedding hilbert(std::span<const size_t>(g.shape, 1),
                                EmbeddingMode::HilbertGray);
        bool same = axis.ForwardPerm().size() == hilbert.ForwardPerm().size();
        for (size_t k = 0; same && k < axis.N(); ++k)
            same = axis.ForwardPerm()[k] == hilbert.ForwardPerm()[k]
                   && axis.InversePerm()[k] == hilbert.InversePerm()[k];
        CHECK(same);
        std::printf("1d-equal %s AxisGray == HilbertGray\n", g.name);
    }
}

void CheckHands()
{
    // Reflected Gray code on 16 bins, both 1D modes.
    const uint32_t gray16[] = {0, 1, 3, 2, 6, 7, 5, 4, 12, 13, 15, 14, 10, 11, 9, 8};
    const Embedding axis16({16});
    const Embedding hilbert16({16}, EmbeddingMode::HilbertGray);
    CHECK(axis16.Mode() == EmbeddingMode::AxisGray);
    bool hand16 = true;
    for (uint32_t i = 0; i < 16; ++i)
    {
        hand16 = hand16 && axis16.ForwardPerm()[i] == gray16[i]
                 && hilbert16.ForwardPerm()[i] == gray16[i];
    }
    CHECK(hand16);

    // 4x2 AxisGray by hand: (gray(row) << 1) | gray(col), row slow.
    // gray(0..3) = 0, 1, 3, 2 and the column is one bit.
    const uint32_t axis4x2[] = {0, 1, 2, 3, 6, 7, 4, 5};
    const Embedding thin({4, 2});
    bool hand42 = thin.N() == 8 && thin.Dim() == 3;
    for (uint32_t i = 0; i < 8; ++i)
        hand42 = hand42 && thin.ForwardPerm()[i] == axis4x2[i];
    CHECK(hand42);
    const Locality thin_loc = Measure(thin);
    CHECK(thin_loc.h1 == thin_loc.edges);

    // m = 1 cube: both Gray modes are the identity (Gray of a 1-bit axis
    // is that bit; the Hilbert walk has an empty Q loop).
    const Embedding cube2({2, 2}, EmbeddingMode::HilbertGray);
    const Embedding cube2_axis({2, 2}, EmbeddingMode::AxisGray);
    bool id = true;
    for (uint32_t i = 0; i < 4; ++i)
        id = id && cube2.ForwardPerm()[i] == i && cube2_axis.ForwardPerm()[i] == i;
    CHECK(id);

    // 2D/3D Hilbert is not AxisGray. Guards a 1D special-case applied too wide.
    const Embedding a2({16, 16}, EmbeddingMode::AxisGray);
    const Embedding h2({16, 16}, EmbeddingMode::HilbertGray);
    CHECK(a2.ForwardPerm() != h2.ForwardPerm());
    const Embedding a3({8, 8, 8}, EmbeddingMode::AxisGray);
    const Embedding h3({8, 8, 8}, EmbeddingMode::HilbertGray);
    CHECK(a3.ForwardPerm() != h3.ForwardPerm());
}

void CheckInvalid()
{
    ExpectThrow("empty", "empty", [] { Embedding emb(std::initializer_list<size_t>{}); });
    ExpectThrow("axis 0", "power of two", [] { Embedding emb({0}); });
    ExpectThrow("axis 1", "power of two", [] { Embedding emb({1}); });
    ExpectThrow("axis 3", "power of two", [] { Embedding emb({3}); });
    ExpectThrow("axis 6", "power of two", [] { Embedding emb({4, 6}); });
    ExpectThrow("dim 25", "24", [] { Embedding emb({1u << 20, 32}); });
    ExpectThrow("hilbert rectangle", "HilbertGray", [] {
        Embedding emb({8, 4}, EmbeddingMode::HilbertGray);
    });
    ExpectThrow("unknown mode", "unknown mode", [] {
        const size_t shape[] = {16};
        Embedding emb(shape, static_cast<EmbeddingMode>(99));
    });

    const Embedding emb({16});
    ExpectThrow("data index", "data index", [&] { (void)emb.DataToVertex(emb.N()); });
    ExpectThrow("vertex", "vertex", [&] { (void)emb.VertexToData(emb.N()); });

    std::vector<float> a(emb.N()), b(emb.N() + 1);
    ExpectThrow("scatter length", "length N", [&] { emb.Scatter(a, b); });
    ExpectThrow("scatter overlap", "overlap", [&] { emb.Scatter(a, a); });
    std::vector<float> wide(emb.N() + emb.N() / 2);
    ExpectThrow("scatter partial overlap", "overlap", [&] {
        emb.Scatter(std::span<const float>(wide.data(), emb.N()),
                    std::span<float>(wide.data() + emb.N() / 2, emb.N()));
    });
    ExpectThrow("batch length", "batch * N", [&] {
        emb.ScatterBatch(a, 2, b);
    });
    ExpectThrow("batch 0 nonempty", "batch is 0", [&] {
        emb.ScatterBatch(a, 0, std::span<float>(b.data(), a.size()));
    });
    emb.ScatterBatch({}, 0, {});
    emb.GatherBatch({}, 0, {});
    ++g_passed;
}

void CheckReorderOne(const Embedding& emb, std::mt19937& rng)
{
    const size_t n = emb.N();
    std::vector<float> data(n), vertex(n), back(n), round(n);
    for (size_t i = 0; i < n; ++i)
        data[i] = static_cast<float>(i) + 0.25f;
    emb.Scatter(data, vertex);
    bool placed = true;
    for (size_t i = 0; i < n; ++i)
        placed = placed && vertex[emb.ForwardPerm()[i]] == data[i];
    CHECK(placed);
    emb.Gather(vertex, back);
    CHECK(back == data);
    emb.Gather(data, back);
    emb.Scatter(back, round);
    CHECK(round == data);

    std::uniform_real_distribution<float> dist(-4.f, 4.f);
    for (float& x : data)
        x = dist(rng);
    emb.Scatter(data, vertex);
    emb.Gather(vertex, back);
    CHECK(back == data);

    constexpr size_t kBatch = 5;
    std::vector<float> batch_in(kBatch * n), batch_vertex(kBatch * n), batch_back(kBatch * n);
    for (size_t b = 0; b < kBatch; ++b)
        for (size_t i = 0; i < n; ++i)
            batch_in[b * n + i] = dist(rng);
    emb.ScatterBatch(batch_in, kBatch, batch_vertex);
    bool rows = true;
    for (size_t b = 0; b < kBatch; ++b)
        for (size_t i = 0; i < n; ++i)
            rows = rows && batch_vertex[b * n + emb.ForwardPerm()[i]] == batch_in[b * n + i];
    CHECK(rows);
    emb.GatherBatch(batch_vertex, kBatch, batch_back);
    CHECK(batch_back == batch_in);
}

void CheckReorder()
{
    std::mt19937 rng(0xC0FFEE);
    const EmbeddingMode modes[] = {
        EmbeddingMode::None, EmbeddingMode::AxisGray, EmbeddingMode::HilbertGray};
    for (EmbeddingMode mode : modes)
    {
        const Embedding emb({16, 16}, mode);
        CheckReorderOne(emb, rng);
    }
    const Embedding thin({8, 4}, EmbeddingMode::AxisGray);
    CheckReorderOne(thin, rng);
    const Embedding cube({8, 8, 8}, EmbeddingMode::HilbertGray);
    CheckReorderOne(cube, rng);
}

} // namespace

int main()
{
    for (int i = 0; i < kEmbeddingGoldenCount; ++i)
        CheckAgainstGolden(kEmbeddingGoldens[i]);
    CheckOneDimensionalMatch();
    CheckHands();
    CheckInvalid();
    CheckReorder();

    std::printf("passed=%d failed=%d\n", g_passed, g_failed);
    return g_failed == 0 ? 0 : 1;
}
