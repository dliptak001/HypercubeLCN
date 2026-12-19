// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 David Charles Liptak

// The example helper examples/common/Embedding against golden permutations
// generated independently in Python (tests/gen_embedding_golden.py,
// regenerate with it; never hand-edit the .inc). Checks that each map is a
// bijection, matches the golden table, and has the expected locality
// (AxisGray: every grid edge is a cube edge; HilbertGray: the golden
// count), that InverseTransform undoes Transform, that the two Gray modes
// agree in 1D, and that bad shapes and lengths throw. Exit code 0 when
// every check passes.

#include "Embedding.h"
#include "embedding_golden.inc"

#include <bit>
#include <cstdio>
#include <cstring>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using lcn_ex::Embedding;
using lcn_ex::EmbeddingMode;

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

// Transform of 0, 1, ..., n-1: out[v] is the grid index placed on vertex v.
std::vector<float> TransformIota(const Embedding& emb, size_t n)
{
    std::vector<float> in(n), out(n);
    for (size_t i = 0; i < n; ++i)
        in[i] = static_cast<float>(i);
    emb.Transform(in, out);
    return out;
}

// placed[vertex] = grid index. Inverts it into vertex_of[grid index] =
// vertex. False if placed is not a permutation of 0 .. n-1.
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

// True if every grid index i sits on the vertex the golden table gives.
bool MatchesGolden(const std::vector<float>& placed, const uint32_t* forward, int n)
{
    for (int i = 0; i < n; ++i)
    {
        const uint32_t vertex = forward[i];
        if (vertex >= static_cast<uint32_t>(n) || placed[vertex] != static_cast<float>(i))
        {
            std::fprintf(stderr, "FAIL golden index %d: out[%u]=%g, want %d\n",
                         i, vertex, vertex < placed.size() ? placed[vertex] : -1.0,
                         i);
            return false;
        }
    }
    return true;
}

// Counts grid edges (cells one step apart on one axis) and h1, the ones
// whose two vertices differ in exactly one bit.
void Locality(const size_t* shape, int rank, const std::vector<uint32_t>& vertex_of,
              int& edges, int& h1)
{
    std::vector<size_t> stride(static_cast<size_t>(rank), 1);
    for (int j = rank; j > 1; --j)
        stride[static_cast<size_t>(j - 2)] =
            stride[static_cast<size_t>(j - 1)] * shape[j - 1];

    edges = 0;
    h1 = 0;
    const size_t n = vertex_of.size();
    for (int axis = 0; axis < rank; ++axis)
    {
        const size_t side = shape[axis];
        const size_t step = stride[static_cast<size_t>(axis)];
        for (size_t i = 0; i < n; ++i)
        {
            if ((i / step) % side + 1 >= side)
                continue;
            ++edges;
            if (std::popcount(vertex_of[i] ^ vertex_of[i + step]) == 1)
                ++h1;
        }
    }
}

// Passes if fn throws std::invalid_argument whose message contains needle.
template <class F>
void ExpectThrow(const char* label, const char* needle, F&& fn)
{
    try
    {
        std::forward<F>(fn)();
        ++g_failed;
        std::fprintf(stderr, "FAIL %s: expected throw containing \"%s\"\n", label, needle);
    }
    catch (const std::invalid_argument& ex)
    {
        if (std::string(ex.what()).find(needle) == std::string::npos)
        {
            ++g_failed;
            std::fprintf(stderr, "FAIL %s: \"%s\", wanted \"%s\"\n", label, ex.what(), needle);
        }
        else
            ++g_passed;
    }
    catch (const std::exception& ex)
    {
        ++g_failed;
        std::fprintf(stderr, "FAIL %s: threw \"%s\"\n", label, ex.what());
    }
}

void CheckGolden(const EmbeddingGolden& g)
{
    const size_t n = static_cast<size_t>(g.n);
    const Embedding emb(std::span<const size_t>(g.shape, static_cast<size_t>(g.rank)),
                        ModeOf(g.mode));
    const std::vector<float> placed = TransformIota(emb, n);
    std::vector<uint32_t> vertex_of;
    CHECK(VertexOf(placed, vertex_of));
    CHECK(MatchesGolden(placed, g.forward, g.n));
    CHECK(emb.N() == n);

    // InverseTransform puts the vertex-order field back in grid order.
    std::vector<float> back(n, -1.f);
    emb.InverseTransform(placed, back);
    bool round_trip = true;
    for (size_t i = 0; i < n; ++i)
        round_trip = round_trip && back[i] == static_cast<float>(i);
    CHECK(round_trip);

    if (std::strcmp(g.mode, "none") == 0)
        return;
    int edges = 0;
    int h1 = 0;
    Locality(g.shape, g.rank, vertex_of, edges, h1);
    std::printf("locality %-10s %-13s edges=%d h1=%d frac=%.6f\n",
                g.name, g.mode, edges, h1, edges == 0 ? 0.0 : double(h1) / edges);
    CHECK(edges == g.edges);
    if (std::strcmp(g.mode, "axis_gray") == 0)
        CHECK(h1 == edges);
    else
        CHECK(h1 == g.h1);
}

void CheckOneDimensional()
{
    for (int i = 0; i < kEmbeddingGoldenCount; ++i)
    {
        const EmbeddingGolden& g = kEmbeddingGoldens[i];
        if (g.rank != 1 || std::strcmp(g.mode, "axis_gray") != 0)
            continue;
        const auto shape = std::span<const size_t>(g.shape, 1);
        const size_t n = static_cast<size_t>(g.n);
        CHECK(TransformIota(Embedding(shape, EmbeddingMode::AxisGray), n)
              == TransformIota(Embedding(shape, EmbeddingMode::HilbertGray), n));
        std::printf("1d-equal %s\n", g.name);
    }
}

void CheckInvalid()
{
    ExpectThrow("empty", "empty", [] { const size_t* shape = nullptr; Embedding emb(std::span<const size_t>(shape, 0)); });
    ExpectThrow("axis 0", "power of two", [] { const size_t s[] = {0}; Embedding emb(s); });
    ExpectThrow("axis 1", "power of two", [] { const size_t s[] = {1}; Embedding emb(s); });
    ExpectThrow("axis 3", "power of two", [] { const size_t s[] = {3}; Embedding emb(s); });
    ExpectThrow("axis 6", "power of two", [] { const size_t s[] = {4, 6}; Embedding emb(s); });
    ExpectThrow("dim 25", "24", [] { const size_t s[] = {1u << 20, 32}; Embedding emb(s); });
    ExpectThrow("hilbert rectangle", "HilbertGray", [] {
        const size_t s[] = {8, 4};
        Embedding emb(s, EmbeddingMode::HilbertGray);
    });
    ExpectThrow("unknown mode", "unknown mode", [] {
        const size_t s[] = {16};
        Embedding emb(s, static_cast<EmbeddingMode>(99));
    });

    const size_t s[] = {16};
    const Embedding emb(s, EmbeddingMode::None);
    std::vector<float> in(16), short_out(15);
    ExpectThrow("length", "length N", [&] { emb.Transform(in, short_out); });
    ExpectThrow("inverse length", "length N",
                [&] { emb.InverseTransform(in, short_out); });
}

} // namespace

int main()
{
    for (int i = 0; i < kEmbeddingGoldenCount; ++i)
        CheckGolden(kEmbeddingGoldens[i]);
    CheckOneDimensional();
    CheckInvalid();
    std::printf("passed=%d failed=%d\n", g_passed, g_failed);
    return g_failed == 0 ? 0 : 1;
}
