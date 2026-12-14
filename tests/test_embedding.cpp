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

// Scatter 0,1,...,N-1. placed[vertex] = data index, so the slot that
// holds i is the vertex the map sends i to.
std::vector<float> ScatterIota(const Embedding& emb)
{
    const size_t n = emb.N();
    std::vector<float> in(n), placed(n);
    for (size_t i = 0; i < n; ++i)
        in[i] = static_cast<float>(i);
    emb.Scatter(in, placed);
    return placed;
}

// vertex_of[data] = vertex. False if placed is not a permutation of 0..N-1.
bool VertexOf(const std::vector<float>& placed, std::vector<uint32_t>& vertex_of)
{
    const size_t n = placed.size();
    vertex_of.assign(n, 0);
    std::vector<uint8_t> seen(n, 0);
    for (size_t v = 0; v < n; ++v)
    {
        const float x = placed[v];
        const auto data = static_cast<uint32_t>(x);
        if (x != static_cast<float>(data) || data >= n || seen[data] != 0)
            return false;
        seen[data] = 1;
        vertex_of[data] = static_cast<uint32_t>(v);
    }
    return true;
}

struct Locality
{
    int edges = 0;
    int h1 = 0;
    int max_h = 0;
    long long sum = 0;
};

// Grid edges along the shape the test constructed. vertex_of came from Scatter.
Locality Measure(const size_t* shape, int rank, const std::vector<uint32_t>& vertex_of)
{
    std::vector<size_t> stride(static_cast<size_t>(rank), 1);
    for (int j = rank; j > 1; --j)
        stride[static_cast<size_t>(j - 2)] =
            stride[static_cast<size_t>(j - 1)] * shape[j - 1];

    Locality loc;
    const size_t n = vertex_of.size();
    for (int axis = 0; axis < rank; ++axis)
    {
        const size_t side = shape[axis];
        const size_t step = stride[static_cast<size_t>(axis)];
        for (size_t i = 0; i < n; ++i)
        {
            const size_t coord = (i / step) % side;
            if (coord + 1 >= side)
                continue;
            const uint32_t dist = std::popcount(vertex_of[i] ^ vertex_of[i + step]);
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

bool MatchesGolden(const std::vector<float>& placed, const uint32_t* forward, int n,
                   int& first, uint32_t& got, uint32_t& want)
{
    first = -1;
    for (int i = 0; i < n; ++i)
    {
        const auto vertex = forward[i];
        if (vertex >= static_cast<uint32_t>(n)
            || placed[vertex] != static_cast<float>(i))
        {
            first = i;
            got = vertex < static_cast<uint32_t>(placed.size())
                      ? static_cast<uint32_t>(placed[vertex])
                      : 0xffffffffu;
            want = static_cast<uint32_t>(i);
            return false;
        }
    }
    return true;
}

void CheckRoundTrip(const Embedding& emb, const std::vector<float>& data)
{
    const size_t n = emb.N();
    std::vector<float> vertex(n), back(n), round(n);
    emb.Scatter(data, vertex);
    emb.Gather(vertex, back);
    CHECK(back == data);
    emb.Gather(data, back);
    emb.Scatter(back, round);
    CHECK(round == data);
}

void CheckAgainstGolden(const EmbeddingGolden& g)
{
    const Embedding emb(std::span<const size_t>(g.shape, static_cast<size_t>(g.rank)),
                        ModeOf(g.mode));
    CHECK(emb.N() == static_cast<size_t>(g.n));

    const std::vector<float> placed = ScatterIota(emb);
    std::vector<uint32_t> vertex_of;
    CHECK(VertexOf(placed, vertex_of));

    int first = -1;
    uint32_t got = 0;
    uint32_t want = 0;
    if (!MatchesGolden(placed, g.forward, g.n, first, got, want))
    {
        ++g_failed;
        std::fprintf(stderr,
                     "FAIL golden %s %s: index %d landed as %u, want data %u at vertex %u\n",
                     g.name, g.mode, first, got, want, g.forward[first]);
    }
    else
    {
        ++g_passed;
    }

    const Locality loc = Measure(g.shape, g.rank, vertex_of);
    PrintLocality(g.name, g.mode, loc);
    CHECK(loc.edges == g.edges);
    CHECK(loc.h1 == g.h1);
    CHECK(loc.max_h == g.max_h);
    if (std::strcmp(g.mode, "axis_gray") == 0)
        CHECK(loc.h1 == loc.edges);

    std::vector<float> data(static_cast<size_t>(g.n));
    for (int i = 0; i < g.n; ++i)
        data[static_cast<size_t>(i)] = static_cast<float>(i) + 0.25f;
    CheckRoundTrip(emb, data);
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
        CHECK(ScatterIota(axis) == ScatterIota(hilbert));
        std::printf("1d-equal %s AxisGray == HilbertGray\n", g.name);
    }
}

bool LandsOn(const Embedding& emb, const uint32_t* forward, size_t n)
{
    const std::vector<float> placed = ScatterIota(emb);
    for (size_t i = 0; i < n; ++i)
    {
        if (placed[forward[i]] != static_cast<float>(i))
            return false;
    }
    return true;
}

void CheckHands()
{
    // Default mode is AxisGray: same placement as an explicit AxisGray.
    const Embedding def({16});
    const Embedding axis16({16}, EmbeddingMode::AxisGray);
    CHECK(ScatterIota(def) == ScatterIota(axis16));

    const uint32_t gray16[] = {0, 1, 3, 2, 6, 7, 5, 4, 12, 13, 15, 14, 10, 11, 9, 8};
    const Embedding hilbert16({16}, EmbeddingMode::HilbertGray);
    CHECK(LandsOn(axis16, gray16, 16));
    CHECK(LandsOn(hilbert16, gray16, 16));

    // 4x2 AxisGray by hand: (gray(row) << 1) | gray(col), row slow.
    const uint32_t axis4x2[] = {0, 1, 2, 3, 6, 7, 4, 5};
    const size_t thin_shape[] = {4, 2};
    const Embedding thin(thin_shape);
    CHECK(thin.N() == 8);
    CHECK(LandsOn(thin, axis4x2, 8));
    std::vector<uint32_t> thin_vertex;
    CHECK(VertexOf(ScatterIota(thin), thin_vertex));
    const Locality thin_loc = Measure(thin_shape, 2, thin_vertex);
    CHECK(thin_loc.h1 == thin_loc.edges);

    // m = 1 cube: both Gray modes are the identity.
    const Embedding cube2({2, 2}, EmbeddingMode::HilbertGray);
    const Embedding cube2_axis({2, 2}, EmbeddingMode::AxisGray);
    const uint32_t id4[] = {0, 1, 2, 3};
    CHECK(LandsOn(cube2, id4, 4));
    CHECK(LandsOn(cube2_axis, id4, 4));

    // 2D/3D Hilbert is not AxisGray.
    CHECK(ScatterIota(Embedding({16, 16}, EmbeddingMode::AxisGray))
          != ScatterIota(Embedding({16, 16}, EmbeddingMode::HilbertGray)));
    CHECK(ScatterIota(Embedding({8, 8, 8}, EmbeddingMode::AxisGray))
          != ScatterIota(Embedding({8, 8, 8}, EmbeddingMode::HilbertGray)));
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
    std::vector<float> a(emb.N()), b(emb.N() + 1);
    ExpectThrow("scatter length", "length N", [&] { emb.Scatter(a, b); });
    ExpectThrow("gather length", "length N", [&] { emb.Gather(a, b); });
    ExpectThrow("scatter overlap", "overlap", [&] { emb.Scatter(a, a); });
    ExpectThrow("gather overlap", "overlap", [&] { emb.Gather(a, a); });
    std::vector<float> wide(emb.N() + emb.N() / 2);
    ExpectThrow("scatter partial overlap", "overlap", [&] {
        emb.Scatter(std::span<const float>(wide.data(), emb.N()),
                    std::span<float>(wide.data() + emb.N() / 2, emb.N()));
    });
}

void CheckReorder()
{
    std::mt19937 rng(0xC0FFEE);
    std::uniform_real_distribution<float> dist(-4.f, 4.f);
    const EmbeddingMode modes[] = {
        EmbeddingMode::None, EmbeddingMode::AxisGray, EmbeddingMode::HilbertGray};
    for (EmbeddingMode mode : modes)
    {
        const Embedding emb({16, 16}, mode);
        std::vector<float> data(emb.N());
        for (float& x : data)
            x = dist(rng);
        CheckRoundTrip(emb, data);
    }
    const Embedding thin({8, 4}, EmbeddingMode::AxisGray);
    std::vector<float> data(thin.N());
    for (float& x : data)
        x = dist(rng);
    CheckRoundTrip(thin, data);
    const Embedding cube({8, 8, 8}, EmbeddingMode::HilbertGray);
    data.assign(cube.N(), 0.f);
    for (float& x : data)
        x = dist(rng);
    CheckRoundTrip(cube, data);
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
