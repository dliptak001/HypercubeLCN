// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 David Charles Liptak

#include "Embedding.h"

#include <algorithm>
#include <bit>
#include <stdexcept>
#include <string>

namespace lcn_ex {

namespace {

// Binary-reflected Gray code: n and n+1 differ in exactly one bit.
uint32_t GrayEncode(uint32_t n)
{
    return n ^ (n >> 1);
}

// Grid index -> per-axis coordinates, row-major. Axis j has bits[j] bits;
// bits[0] is the slowest axis (high bits), so coordinates are peeled off
// from the low end, last axis first. rank <= 24 (each axis has >= 1 bit,
// dim <= 24), so callers' 32-entry buffers suffice.
void CoordsOf(uint32_t index, const uint32_t* bits, uint32_t rank, uint32_t* coord)
{
    for (uint32_t j = rank; j > 0; --j)
    {
        const uint32_t b = bits[j - 1];
        coord[j - 1] = index & ((uint32_t{1} << b) - 1u);
        index >>= b;
    }
}

// Hilbert index of a cell, after J. Skilling, "Programming the Hilbert
// curve", AIP Conf. Proc. 707 (2004): AxesToTranspose, then the transposed
// bits are interleaved into one integer, axis 0 first within each level.
// coord[0] is the slowest axis; m is the bit width shared by every axis
// (HilbertGray requires equal axes). tests/gen_embedding_golden.py holds
// the Python reference this is checked against.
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
                x[0] ^= p;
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
        if ((x[rank - 1] & q) != 0)
            t ^= q - 1;
    for (uint32_t i = 0; i < rank; ++i)
        x[i] ^= t;

    uint32_t h = 0;
    for (int level = static_cast<int>(m) - 1; level >= 0; --level)
        for (uint32_t i = 0; i < rank; ++i)
            h = (h << 1) | ((x[i] >> static_cast<uint32_t>(level)) & 1u);
    return h;
}

// Grid index -> vertex for AxisGray or HilbertGray. None does not call
// this. AxisGray: concatenate gray(coord[j]) with axis 0 in the high bits.
// HilbertGray: gray(Hilbert index); in 1D the Hilbert index is the
// coordinate itself, so the two modes coincide.
uint32_t VertexOf(EmbeddingMode mode, const uint32_t* bits, uint32_t rank, uint32_t index)
{
    uint32_t coord[32];
    CoordsOf(index, bits, rank, coord);
    if (mode == EmbeddingMode::AxisGray)
    {
        uint32_t v = 0;
        for (uint32_t j = 0; j < rank; ++j)
            v = (v << bits[j]) | GrayEncode(coord[j]);
        return v;
    }

    const uint32_t h = (rank == 1) ? coord[0] : HilbertIndex(coord, rank, bits[0]);
    return GrayEncode(h);
}

// "8x4"-style shape text for error messages.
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
{
    switch (mode)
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
    std::vector<uint32_t> bits(axes.size());
    uint32_t dim = 0;
    for (size_t j = 0; j < axes.size(); ++j)
    {
        const size_t axis = axes[j];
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
        bits[j] = width;
        dim += width;
    }

    if (mode == EmbeddingMode::HilbertGray)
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

    // Invert while building: both transforms walk the vertices and read
    // inverse_[v].
    const auto rank = static_cast<uint32_t>(bits.size());
    n_ = uint32_t{1} << dim;
    mode_ = mode;
    if (mode == EmbeddingMode::None)
        return;

    inverse_.resize(n_);
    for (uint32_t i = 0; i < n_; ++i)
        inverse_[VertexOf(mode, bits.data(), rank, i)] = i;
}

void Embedding::Transform(std::span<const float> in, std::span<float> out) const
{
    if (in.size() != n_ || out.size() != n_)
        throw std::invalid_argument("Embedding::Transform: buffers must both have length N");

    const float* src = in.data();
    float* dst = out.data();
    if (mode_ == EmbeddingMode::None)
    {
        std::copy(src, src + n_, dst);
        return;
    }

    const uint32_t* inv = inverse_.data();
    for (uint32_t v = 0; v < n_; ++v)
        dst[v] = src[inv[v]];
}

void Embedding::InverseTransform(std::span<const float> in, std::span<float> out) const
{
    if (in.size() != n_ || out.size() != n_)
        throw std::invalid_argument(
            "Embedding::InverseTransform: buffers must both have length N");

    const float* src = in.data();
    float* dst = out.data();
    if (mode_ == EmbeddingMode::None)
    {
        std::copy(src, src + n_, dst);
        return;
    }

    const uint32_t* inv = inverse_.data();
    for (uint32_t v = 0; v < n_; ++v)
        dst[inv[v]] = src[v];
}

} // namespace lcn_ex
