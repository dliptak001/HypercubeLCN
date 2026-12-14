// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 David Charles Liptak

#include "Embedding.h"

#include <bit>
#include <functional>
#include <limits>
#include <stdexcept>
#include <string>

namespace {

// Binary-reflected Gray code. Neighbors n and n+1 differ by one bit.
uint32_t GrayEncode(uint32_t n)
{
    return n ^ (n >> 1);
}

uint32_t GrayDecode(uint32_t g)
{
    uint32_t n = g;
    for (uint32_t m = g >> 1; m != 0; m >>= 1)
        n ^= m;
    return n;
}

// Row-major index -> per-axis coordinates. bits[0] is the slowest axis.
void CoordsOf(uint32_t data, const uint32_t* bits, uint32_t rank, uint32_t* coord)
{
    for (uint32_t j = rank; j > 0; --j)
    {
        const uint32_t b = bits[j - 1];
        const uint32_t mask = (uint32_t{1} << b) - 1u;
        coord[j - 1] = data & mask;
        data >>= b;
    }
}

uint32_t IndexOf(const uint32_t* coord, const uint32_t* bits, uint32_t rank)
{
    uint32_t data = 0;
    for (uint32_t j = 0; j < rank; ++j)
    {
        data <<= bits[j];
        data |= coord[j];
    }
    return data;
}

// Skilling (2004) "Programming the Hilbert curve", the body of
// skilling_index in lcn_kdim_embeddings.py: axes -> transpose, then
// interleave with the slowest axis's bit in front of each level.
// coord[0] is the slowest axis. m is the shared bit width (a cube).
uint32_t HilbertIndex(const uint32_t* coord, uint32_t rank, uint32_t m)
{
    uint32_t x[32];
    for (uint32_t i = 0; i < rank; ++i)
        x[i] = coord[i];

    const uint32_t high = uint32_t{1} << (m - 1);
    for (uint32_t q = high; q > 1; q >>= 1)
    {
        const uint32_t p = q - 1;
        for (uint32_t i = 0; i < rank; ++i)
        {
            if ((x[i] & q) != 0)
            {
                x[0] ^= p;
            }
            else
            {
                const uint32_t t = (x[0] ^ x[i]) & p;
                x[0] ^= t;
                x[i] ^= t;
            }
        }
    }
    for (uint32_t i = 1; i < rank; ++i)
        x[i] ^= x[i - 1];

    uint32_t t = 0;
    for (uint32_t q = high; q > 1; q >>= 1)
    {
        if ((x[rank - 1] & q) != 0)
            t ^= q - 1;
    }
    for (uint32_t i = 0; i < rank; ++i)
        x[i] ^= t;

    uint32_t h = 0;
    for (int level = static_cast<int>(m) - 1; level >= 0; --level)
    {
        for (uint32_t i = 0; i < rank; ++i)
            h = (h << 1) | ((x[i] >> static_cast<uint32_t>(level)) & 1u);
    }
    return h;
}

// Inverse of y = x ^ excess(x), where excess(x) xors bit b once for each
// set bit of x above b (the t-loop in skilling_index). Bit m-1 of excess
// is always 0, so the preimage is recovered from the top bit down.
uint32_t UndoExcess(uint32_t y, uint32_t m)
{
    uint32_t x = 0;
    uint32_t parity = 0;
    for (int b = static_cast<int>(m) - 1; b >= 0; --b)
    {
        const uint32_t xb = ((y >> static_cast<uint32_t>(b)) & 1u) ^ parity;
        x |= xb << static_cast<uint32_t>(b);
        parity ^= xb;
    }
    return x;
}

// Inverse of HilbertIndex. Each Skilling step is an involution, so the
// Q walk is replayed from the low bit upward and from the last axis
// backward. The prefix XOR undoes as x[i] = y[i] ^ y[i-1], high to low.
void HilbertCoords(uint32_t h, uint32_t rank, uint32_t m, uint32_t* coord)
{
    uint32_t x[32] = {};
    for (int level = static_cast<int>(m) - 1; level >= 0; --level)
    {
        for (uint32_t i = 0; i < rank; ++i)
        {
            const uint32_t shift =
                static_cast<uint32_t>(level) * rank + (rank - 1 - i);
            const uint32_t bit = (h >> shift) & 1u;
            x[i] |= bit << static_cast<uint32_t>(level);
        }
    }

    const uint32_t pre = UndoExcess(x[rank - 1], m);
    const uint32_t t = pre ^ x[rank - 1];
    for (uint32_t i = 0; i < rank; ++i)
        x[i] ^= t;
    for (uint32_t i = rank; i > 1; --i)
        x[i - 1] ^= x[i - 2];

    const uint32_t high = uint32_t{1} << (m - 1);
    for (uint32_t q = 2; q <= high; q <<= 1)
    {
        const uint32_t p = q - 1;
        for (uint32_t n = rank; n > 0; --n)
        {
            const uint32_t i = n - 1;
            if ((x[i] & q) != 0)
            {
                x[0] ^= p;
            }
            else
            {
                const uint32_t s = (x[0] ^ x[i]) & p;
                x[0] ^= s;
                x[i] ^= s;
            }
        }
    }
    for (uint32_t i = 0; i < rank; ++i)
        coord[i] = x[i];
}

bool Overlap(std::span<const float> a, std::span<const float> b)
{
    if (a.empty() || b.empty() || a.data() == nullptr || b.data() == nullptr)
        return false;
    const float* a0 = a.data();
    const float* a1 = a0 + a.size();
    const float* b0 = b.data();
    const float* b1 = b0 + b.size();
    // std::less gives a total order on pointers from unrelated arrays.
    return std::less<>{}(a0, b1) && std::less<>{}(b0, a1);
}

std::string ShapeText(const std::vector<size_t>& shape)
{
    std::string text;
    for (size_t j = 0; j < shape.size(); ++j)
    {
        if (j != 0)
            text += 'x';
        text += std::to_string(shape[j]);
    }
    return text;
}

} // namespace

Embedding::Embedding(std::span<const size_t> shape, EmbeddingMode mode)
    : mode_(mode)
{
    switch (mode_)
    {
    case EmbeddingMode::None:
    case EmbeddingMode::AxisGray:
    case EmbeddingMode::HilbertGray:
        break;
    default:
        throw std::invalid_argument("Embedding: unknown mode");
    }
    if (shape.empty())
        throw std::invalid_argument("Embedding: shape is empty");

    shape_.assign(shape.begin(), shape.end());
    bits_.resize(shape_.size());
    uint32_t dim = 0;
    for (size_t j = 0; j < shape_.size(); ++j)
    {
        const size_t axis = shape_[j];
        // 1 is 2^0. Reject it: a zero-width axis breaks the Hilbert walk,
        // and a grid axis of one cell is not a side we pack.
        if (axis < 2 || (axis & (axis - 1)) != 0)
        {
            throw std::invalid_argument(
                "Embedding: axis " + std::to_string(j) + " has size "
                + std::to_string(axis)
                + "; each axis must be a power of two >= 2");
        }
        const auto width = static_cast<uint32_t>(std::countr_zero(axis));
        if (width > 24 || dim > 24u - width)
        {
            throw std::invalid_argument(
                "Embedding: shape " + ShapeText(shape_)
                + " has dimension above 24 (Core's maximum)");
        }
        bits_[j] = width;
        dim += width;
    }
    if (dim < 1 || dim > 24)
    {
        throw std::invalid_argument(
            "Embedding: shape " + ShapeText(shape_)
            + " has dimension " + std::to_string(dim) + ", outside [1, 24]");
    }

    if (mode_ == EmbeddingMode::HilbertGray)
    {
        for (size_t j = 1; j < shape_.size(); ++j)
        {
            if (shape_[j] != shape_[0])
            {
                throw std::invalid_argument(
                    "Embedding: HilbertGray requires every axis to have the "
                    "same size, got " + ShapeText(shape_));
            }
        }
    }

    dim_ = dim;
    n_ = uint32_t{1} << dim_;
    BuildPermutations();
}

void Embedding::BuildPermutations()
{
    forward_.assign(n_, 0);
    inverse_.assign(n_, 0);
    std::vector<uint8_t> seen(n_, 0);
    for (uint32_t i = 0; i < n_; ++i)
    {
        const uint32_t v = BitsForward(i);
        if (v >= n_ || seen[v] != 0)
            throw std::logic_error("Embedding: forward map is not a bijection");
        seen[v] = 1;
        forward_[i] = v;
        inverse_[v] = i;
    }
    for (uint32_t v = 0; v < n_; ++v)
    {
        if (BitsInverse(v) != inverse_[v])
        {
            throw std::logic_error(
                "Embedding: inverse bit map does not match the forward permutation");
        }
    }
}

uint32_t Embedding::BitsForward(uint32_t data_index) const
{
    if (mode_ == EmbeddingMode::None)
        return data_index;

    uint32_t coord[32];
    const auto rank = static_cast<uint32_t>(bits_.size());
    CoordsOf(data_index, bits_.data(), rank, coord);

    if (mode_ == EmbeddingMode::AxisGray)
    {
        uint32_t v = 0;
        for (uint32_t j = 0; j < rank; ++j)
            v = (v << bits_[j]) | GrayEncode(coord[j]);
        return v;
    }

    // 1-D Hilbert curve in the reference is the identity path, not Skilling.
    const uint32_t h = (rank == 1) ? coord[0]
                                   : HilbertIndex(coord, rank, bits_[0]);
    return GrayEncode(h);
}

uint32_t Embedding::BitsInverse(uint32_t vertex) const
{
    if (mode_ == EmbeddingMode::None)
        return vertex;

    const auto rank = static_cast<uint32_t>(bits_.size());
    if (mode_ == EmbeddingMode::AxisGray)
    {
        uint32_t coord[32];
        uint32_t shift = dim_;
        for (uint32_t j = 0; j < rank; ++j)
        {
            shift -= bits_[j];
            const uint32_t mask = (uint32_t{1} << bits_[j]) - 1u;
            coord[j] = GrayDecode((vertex >> shift) & mask);
        }
        return IndexOf(coord, bits_.data(), rank);
    }

    const uint32_t h = GrayDecode(vertex);
    if (rank == 1)
        return h;
    uint32_t coord[32];
    HilbertCoords(h, rank, bits_[0], coord);
    return IndexOf(coord, bits_.data(), rank);
}

size_t Embedding::DataToVertex(size_t data_index) const
{
    if (data_index >= n_)
        throw std::invalid_argument("Embedding: data index out of range");
    return BitsForward(static_cast<uint32_t>(data_index));
}

size_t Embedding::VertexToData(size_t vertex) const
{
    if (vertex >= n_)
        throw std::invalid_argument("Embedding: vertex out of range");
    return BitsInverse(static_cast<uint32_t>(vertex));
}

void Embedding::CheckPair(const char* what, std::span<const float> in,
                          std::span<float> out) const
{
    if (in.size() != n_ || out.size() != n_)
    {
        throw std::invalid_argument(std::string(what)
                                    + ": buffers must both have length N");
    }
    if (in.data() == nullptr || out.data() == nullptr)
        throw std::invalid_argument(std::string(what) + ": null buffer");
    if (Overlap(in, out))
    {
        throw std::invalid_argument(std::string(what)
                                    + ": input and output must not overlap");
    }
}

void Embedding::Scatter(std::span<const float> in, std::span<float> out) const
{
    CheckPair("Embedding::Scatter", in, out);
    const uint32_t* perm = forward_.data();
    const float* src = in.data();
    float* dst = out.data();
    for (uint32_t i = 0; i < n_; ++i)
        dst[perm[i]] = src[i];
}

void Embedding::Gather(std::span<const float> in, std::span<float> out) const
{
    CheckPair("Embedding::Gather", in, out);
    const uint32_t* perm = forward_.data();
    const float* src = in.data();
    float* dst = out.data();
    for (uint32_t i = 0; i < n_; ++i)
        dst[i] = src[perm[i]];
}

void Embedding::ReorderBatch(const char* what, std::span<const float> in,
                             size_t batch, std::span<float> out, bool scatter) const
{
    if (batch == 0)
    {
        if (!in.empty() || !out.empty())
        {
            throw std::invalid_argument(std::string(what)
                                        + ": batch is 0 but a buffer is not empty");
        }
        return;
    }
    if (batch > std::numeric_limits<size_t>::max() / n_)
    {
        throw std::invalid_argument(std::string(what)
                                    + ": batch * N overflows");
    }
    const size_t n = n_;
    const size_t need = batch * n;
    if (in.size() != need || out.size() != need)
    {
        throw std::invalid_argument(std::string(what)
                                    + ": buffers must have length batch * N");
    }
    if (in.data() == nullptr || out.data() == nullptr)
        throw std::invalid_argument(std::string(what) + ": null buffer");
    if (Overlap(in, out))
    {
        throw std::invalid_argument(std::string(what)
                                    + ": input and output must not overlap");
    }
    for (size_t b = 0; b < batch; ++b)
    {
        const auto src = in.subspan(b * n, n);
        const auto dst = out.subspan(b * n, n);
        if (scatter)
            Scatter(src, dst);
        else
            Gather(src, dst);
    }
}

void Embedding::ScatterBatch(std::span<const float> in, size_t batch,
                             std::span<float> out) const
{
    ReorderBatch("Embedding::ScatterBatch", in, batch, out, true);
}

void Embedding::GatherBatch(std::span<const float> in, size_t batch,
                            std::span<float> out) const
{
    ReorderBatch("Embedding::GatherBatch", in, batch, out, false);
}
