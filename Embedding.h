// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 David Charles Liptak

#pragma once

#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <span>
#include <vector>

/// @brief How a row-major grid is written onto hypercube vertices.
///
/// Axis 0 is the slowest axis (C order, the same order as
/// numpy.unravel_index). None is the identity. AxisGray is the default:
/// binary-reflected Gray code on each axis, concatenated, slowest axis in
/// the high bits. HilbertGray is the Skilling Hilbert index of those
/// coordinates, then the same Gray code on that index. In 1D the Hilbert
/// curve is the identity path, so HilbertGray and AxisGray match.
enum class EmbeddingMode
{
    None,        ///< Data index i maps to vertex i.
    AxisGray,    ///< Per-axis reflected Gray code. Default.
    HilbertGray, ///< Skilling Hilbert index, then reflected Gray code.
};

/// @brief Permutation of a power-of-two grid onto the 2^dim hypercube vertices.
///
/// Standalone. Core does not call it and its forward pass is unchanged.
/// The host scatters a row-major field into vertex order, passes that to
/// Core::Forward, and gathers the output back when it wants grid order.
///
/// The index map is pure bit operations (Gray, shifts, the Skilling
/// walk). Construction stores the forward permutation and its inverse so
/// a whole field can be reordered without recomputing them. Scatter and
/// Gather do not allocate.
///
/// @code
/// const size_t shape[] = {16, 16};          // AxisGray by default
/// Embedding emb(shape);
/// std::vector<float> grid(emb.N()), field(emb.N());
/// // fill grid in row-major order, then:
/// emb.Scatter(grid, field);                 // field[vertex] = grid[i]
/// // core->Forward(field);
/// emb.Gather(field, grid);                  // grid order again
/// @endcode
///
/// One instance is safe for concurrent const calls after construction.
/// Copy and move copy the tables; this is a value, not a Core.
class Embedding
{
public:
    /// @brief Validate @p shape and build both permutations.
    ///
    /// Each axis must be a power of two and at least 2. The product N
    /// is 2^dim with dim in [1, 24] (the same upper bound as Core).
    /// HilbertGray additionally requires every axis to have the same
    /// size: the reference curve is defined on a cube.
    /// @param shape Axis sizes, slowest first.
    /// @param mode  Map to build. Default AxisGray.
    /// @throws std::invalid_argument if @p mode is not one of the three,
    ///         @p shape is empty, an axis is not a power of two >= 2,
    ///         dim is outside [1, 24], or HilbertGray is asked for a
    ///         non-cube.
    explicit Embedding(std::span<const size_t> shape,
                       EmbeddingMode mode = EmbeddingMode::AxisGray);

    /// Same as the span constructor. `Embedding emb({16, 16})`.
    explicit Embedding(std::initializer_list<size_t> shape,
                       EmbeddingMode mode = EmbeddingMode::AxisGray)
        : Embedding(std::span<const size_t>(shape.begin(), shape.size()), mode)
    {
    }

    [[nodiscard]] EmbeddingMode Mode() const { return mode_; }

    /// Sum of per-axis bit widths. N = 2^Dim().
    [[nodiscard]] size_t Dim() const { return dim_; }

    /// Vertex count, and the length of one field.
    [[nodiscard]] size_t N() const { return n_; }

    /// Axis sizes, slowest first. Valid for the life of this Embedding.
    [[nodiscard]] const std::vector<size_t>& Shape() const { return shape_; }

    /// Data index -> vertex. Length N. Entry i is DataToVertex(i).
    [[nodiscard]] const std::vector<uint32_t>& ForwardPerm() const { return forward_; }

    /// Vertex -> data index. Length N. Inverse of ForwardPerm().
    [[nodiscard]] const std::vector<uint32_t>& InversePerm() const { return inverse_; }

    /// Closed-form data index -> vertex. Does not read the permutation.
    /// @throws std::invalid_argument if @p data_index is not in [0, N).
    [[nodiscard]] size_t DataToVertex(size_t data_index) const;

    /// Closed-form vertex -> data index. Does not read the permutation.
    /// @throws std::invalid_argument if @p vertex is not in [0, N).
    [[nodiscard]] size_t VertexToData(size_t vertex) const;

    /// Data order -> vertex order: @c out[ForwardPerm()[i]] = in[i].
    /// Both spans have length N and must not overlap.
    /// @throws std::invalid_argument on a wrong length, a null span, or
    ///         an overlap.
    void Scatter(std::span<const float> in, std::span<float> out) const;

    /// Vertex order -> data order: @c out[i] = in[ForwardPerm()[i]].
    /// Both spans have length N and must not overlap.
    /// @throws std::invalid_argument on a wrong length, a null span, or
    ///         an overlap.
    void Gather(std::span<const float> in, std::span<float> out) const;

    /// @ref Scatter for @p batch samples, sample-major, stride N.
    /// @p batch == 0 with empty spans is a no-op.
    /// @throws std::invalid_argument if the spans are not @p batch * N,
    ///         a span is null, the ranges overlap, or @p batch * N overflows.
    void ScatterBatch(std::span<const float> in, size_t batch,
                      std::span<float> out) const;

    /// @ref Gather for @p batch samples, sample-major, stride N.
    /// @p batch == 0 with empty spans is a no-op.
    /// @throws std::invalid_argument if the spans are not @p batch * N,
    ///         a span is null, the ranges overlap, or @p batch * N overflows.
    void GatherBatch(std::span<const float> in, size_t batch,
                     std::span<float> out) const;

private:
    [[nodiscard]] uint32_t BitsForward(uint32_t data_index) const;
    [[nodiscard]] uint32_t BitsInverse(uint32_t vertex) const;
    void BuildPermutations();
    void CheckPair(const char* what, std::span<const float> in,
                   std::span<float> out) const;
    void ReorderBatch(const char* what, std::span<const float> in, size_t batch,
                      std::span<float> out, bool scatter) const;

    EmbeddingMode mode_;
    uint32_t dim_ = 0;
    uint32_t n_ = 0;
    std::vector<size_t> shape_;
    std::vector<uint32_t> bits_;      // log2 of each axis, slowest first
    std::vector<uint32_t> forward_;   // data index -> vertex
    std::vector<uint32_t> inverse_;   // vertex -> data index
};
