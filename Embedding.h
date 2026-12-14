// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 David Charles Liptak

#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

/// @brief How a row-major grid is written onto hypercube vertices.
///
/// Axis 0 is the slowest (C order). None is the identity. AxisGray, the
/// default, Gray-codes each axis and concatenates the fields, slowest axis
/// in the high bits. HilbertGray Gray-codes the Skilling Hilbert index.
/// In 1D the two Gray modes are the same map.
enum class EmbeddingMode
{
    None,
    AxisGray,
    HilbertGray,
};

/// @brief Reorders one length-N field into vertex order.
///
/// Each axis is a power of two >= 2. N = 2^dim with dim in [1, 24].
/// HilbertGray requires every axis to have the same size.
/// @ref Transform writes out[vertex(i)] = in[i].
class Embedding
{
public:
    /// @throws std::invalid_argument on a bad mode or shape.
    explicit Embedding(std::span<const size_t> shape,
                       EmbeddingMode mode = EmbeddingMode::AxisGray);

    /// @throws std::invalid_argument if @p in or @p out is not length N.
    void Transform(std::span<const float> in, std::span<float> out) const;

private:
    std::vector<uint32_t> forward_; // data index -> vertex
};
