// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 David Charles Liptak

#pragma once

// Example-only helper: a permutation between row-major grid order and
// hypercube vertex order. Not part of the Core library. Core works in
// vertex order only; a caller that wants grid neighbors to be cube
// neighbors permutes its own buffers with this class: Transform on the
// input and the target before Core::Forward / Training::Loss, and
// InverseTransform on Core::Output afterwards.

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace lcn_ex {

/// @brief How a row-major grid is placed onto hypercube vertices.
///
/// A grid index i is the C-order (row-major) flat index of a grid cell;
/// axis 0 is the slowest. Each mode is a bijection from grid index to
/// vertex address on the N = 2^dim cube.
///
/// - None: vertex = grid index (identity).
/// - AxisGray (the default for @ref Embedding): each axis coordinate is
///   Gray-coded in its own bit group, and the groups are concatenated
///   with axis 0 in the high bits. Every pair of grid neighbors (cells
///   one step apart on one axis) lands on cube neighbors (addresses one
///   bit apart). Axis sizes may differ.
/// - HilbertGray: Gray code of the Skilling Hilbert index of the cell.
///   Consecutive cells along the Hilbert curve land on cube neighbors;
///   grid neighbors in general do not. Requires every axis to be the
///   same size.
///
/// In 1D both Gray modes reduce to vertex = gray(i), the same map.
/// gray(n) = n XOR (n >> 1).
enum class EmbeddingMode
{
    None,
    AxisGray,
    HilbertGray,
};

/// @brief Permutation between a length-N row-major grid and vertex order.
///
/// The shape lists the grid's axis sizes, slowest first. Each axis is a
/// power of two >= 2, and N is their product, 2^dim with dim in [1, 24].
/// (Core further requires dim in [4, 24].) The permutation is built once
/// at construction; @ref Transform applies it and @ref InverseTransform
/// undoes it.
///
/// Because it is a pure permutation, it never changes what the network
/// computes for a given vertex-order field: it only decides which vertex
/// each grid cell is written to. Weights trained under one embedding are
/// meaningless under another.
class Embedding
{
public:
    /// @brief Build the permutation for @p shape under @p mode.
    /// @param shape Axis sizes, slowest first. N is their product.
    /// @param mode  Placement rule. Defaults to AxisGray.
    /// @throws std::invalid_argument if @p mode is not a known value,
    ///         @p shape is empty, an axis is not a power of two >= 2,
    ///         the total dimension exceeds 24, or @p mode is HilbertGray
    ///         and the axes are not all the same size.
    explicit Embedding(std::span<const size_t> shape,
                       EmbeddingMode mode = EmbeddingMode::AxisGray);

    /// Field length N, the product of the shape.
    [[nodiscard]] size_t N() const noexcept { return n_; }

    /// @brief Write a grid-order field into vertex order.
    ///
    /// For every grid index i, out[v] = in[i] where v is the vertex this
    /// embedding assigns to i. Under None this is a plain copy.
    /// @param in  Length-N field in grid order.
    /// @param out Length-N field in vertex order. Must not overlap @p in.
    /// @throws std::invalid_argument if @p in or @p out is not length N.
    void Transform(std::span<const float> in, std::span<float> out) const;

    /// @brief Write a vertex-order field back into grid order: the
    /// inverse of @ref Transform.
    ///
    /// For every grid index i, out[i] = in[v] where v is the vertex this
    /// embedding assigns to i. Under None this is a plain copy.
    /// @param in  Length-N field in vertex order.
    /// @param out Length-N field in grid order. Must not overlap @p in.
    /// @throws std::invalid_argument if @p in or @p out is not length N.
    void InverseTransform(std::span<const float> in, std::span<float> out) const;

    /// @brief Grid index held by each vertex: entry v is the grid index
    /// that @ref Transform writes to vertex v.
    ///
    /// Length N for AxisGray and HilbertGray. Empty for None, where the
    /// grid index is the vertex address.
    [[nodiscard]] std::span<const uint32_t> GridIndexOfVertex() const noexcept
    {
        return inverse_;
    }

private:
    uint32_t n_ = 0;                              // N, the product of the shape
    EmbeddingMode mode_ = EmbeddingMode::None;
    std::vector<uint32_t> inverse_;               // vertex -> grid index; empty for None
};

} // namespace lcn_ex
