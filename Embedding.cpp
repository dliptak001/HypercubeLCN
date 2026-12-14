// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 David Charles Liptak

#include "Embedding.h"

#include <bit>
#include <functional>
#include <stdexcept>
#include <string>

namespace {

// Binary-reflected Gray code. Neighbors n and n+1 differ by one bit.
uint32_t GrayEncode(uint32_t n)
{
    return n ^ (n >> 1);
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

    const std::vector<size_t> axes(shape.begin(), shape.end());
    bits_.resize(axes.size());
    uint32_t dim = 0;
    for (size_t j = 0; j < axes.size(); ++j)
    {
        const size_t axis = axes[j];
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
                "Embedding: shape " + ShapeText(axes)
                + " has dimension above 24 (Core's maximum)");
        }
        bits_[j] = width;
        dim += width;
    }

    if (mode_ == EmbeddingMode::HilbertGray)
    {
        for (size_t j = 1; j < axes.size(); ++j)
        {
            if (axes[j] != axes[0])
            {
                throw std::invalid_argument(
                    "Embedding: HilbertGray requires every axis to have the "
                    "same size, got " + ShapeText(axes));
            }
        }
    }

    n_ = uint32_t{1} << dim;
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
    // inverse_[vertex] = data index, filled by inverting forward_.
    const uint32_t* inv = inverse_.data();
    const float* src = in.data();
    float* dst = out.data();
    for (uint32_t v = 0; v < n_; ++v)
        dst[inv[v]] = src[v];
}
