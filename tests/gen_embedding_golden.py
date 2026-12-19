#!/usr/bin/env python3
"""Golden permutations for Embedding.

The reference is lcn_kdim_embeddings.py, an external research script that
is not in this repo; `skilling_index` and `emb` below are copied from it,
so this file stands on its own. The C++ Embedding is checked against these
tables, never against itself.

The cube maps (`binary`, `axis_gray`, `hilbert_gray`; `binary` is this
library's `none`) are the reference `emb()` with the binary-reflected Gray
code that script imports:

    gray(n) = n ^ (n >> 1)

`axis_gray` on a non-cube (8x4) is the same per-axis concatenation with
each axis's own bit width. The reference script only builds cubes
(every side 2^m); the generator checks the generalization against `emb`
on every cube it emits. HilbertGray is not generated for non-cubes:
Skilling's curve, as used by the reference, needs equal bit widths.

Neighbor counts use the reference's grid edges (geom_one): along axis j,
flat index steps by the C-order stride, and only while that coordinate
is not on the far face. h1 counts the grid edges whose two vertices differ
in exactly one bit (cube neighbors).

Run `python tests/gen_embedding_golden.py` to rewrite embedding_golden.inc.
"""

from __future__ import annotations

import os

import numpy as np


def gray(n):
    return n ^ (n >> 1)


def coords_shape(shape):
    """Per-cell coordinates of a C-order grid, one row per grid index."""
    n = int(np.prod(shape))
    return np.stack(np.unravel_index(np.arange(n), shape), 1)


def coords(k, m):
    return coords_shape((1 << m,) * k)


def skilling_index(x, m, k):
    """Skilling (2004), copied from lcn_kdim_embeddings.py."""
    x = [int(v) for v in x]
    mask = 1 << (m - 1)
    q = mask
    while q > 1:
        p = q - 1
        for i in range(k):
            if x[i] & q:
                x[0] ^= p
            else:
                t = (x[0] ^ x[i]) & p
                x[0] ^= t
                x[i] ^= t
        q >>= 1
    for i in range(1, k):
        x[i] ^= x[i - 1]
    t = 0
    q = mask
    while q > 1:
        if x[k - 1] & q:
            t ^= q - 1
        q >>= 1
    for i in range(k):
        x[i] ^= t
    h = 0
    for lvl in range(m - 1, -1, -1):
        for i in range(k):
            h = (h << 1) | ((x[i] >> lvl) & 1)
    return h


def hilbert(k, m):
    c = coords(k, m)
    if k == 1:
        return c[:, 0].copy()
    h = np.array([skilling_index(row, m, k) for row in c])
    assert sorted(h.tolist()) == list(range(len(h)))
    return h


def emb(k, m, name):
    """Reference emb() for the three modes this library keeps."""
    c = coords(k, m)
    n = 1 << (k * m)
    i = np.arange(n)
    if name == "binary":
        v = i
    elif name == "axis_gray":
        v = np.zeros(n, dtype=np.int64)
        for j in range(k):
            v = (v << m) | gray(c[:, j])
    elif name == "hilbert_gray":
        v = gray(hilbert(k, m))
    else:
        raise ValueError(name)
    v = np.asarray(v, dtype=np.int64)
    assert sorted(v.tolist()) == list(range(n))
    return v


def axis_gray_shape(shape):
    """Per-axis Gray concatenation. Equals emb(..., 'axis_gray') on cubes."""
    bits = [int(np.log2(s)) for s in shape]
    n = int(np.prod(shape))
    c = coords_shape(shape)
    v = np.zeros(n, dtype=np.int64)
    for j, m in enumerate(bits):
        v = (v << m) | gray(c[:, j])
    assert sorted(v.tolist()) == list(range(n))
    return v


def locality(shape, perm):
    """Hamming distance between the vertices of every grid edge: edge
    count, h1 (distance 1), max, and mean. perm[i] is grid index i's
    vertex. Stride form of geom_one's edges."""
    c = coords_shape(shape)
    n = len(perm)
    strides = [1] * len(shape)
    for j in range(len(shape) - 2, -1, -1):
        strides[j] = strides[j + 1] * shape[j + 1]
    ham = []
    for j, side in enumerate(shape):
        src = np.where(c[:, j] < side - 1)[0]
        dst = src + strides[j]
        ham.append(perm[src] ^ perm[dst])
    h = np.concatenate(ham)
    # popcount
    bits = np.zeros(len(h), dtype=np.int64)
    x = h.copy()
    while np.any(x):
        bits += x & 1
        x >>= 1
    return {
        "edges": int(len(bits)),
        "h1": int((bits == 1).sum()),
        "max": int(bits.max()) if len(bits) else 0,
        "mean": float(bits.mean()) if len(bits) else 0.0,
    }


def reference_perm(shape, mode):
    """Grid index -> vertex for one golden case, cross-checked against the
    reference emb() wherever the shape is a cube."""
    sides = list(shape)
    cube = len(set(sides)) == 1 and (sides[0] & (sides[0] - 1)) == 0
    if mode == "none":
        return np.arange(int(np.prod(shape)), dtype=np.int64)
    if mode == "axis_gray":
        v = axis_gray_shape(shape)
        if cube:
            m = int(np.log2(sides[0]))
            assert np.array_equal(v, emb(len(sides), m, "axis_gray"))
        return v
    if mode == "hilbert_gray":
        if not cube:
            raise ValueError("hilbert_gray golden is cube-only")
        m = int(np.log2(sides[0]))
        return np.asarray(emb(len(sides), m, "hilbert_gray"), dtype=np.int64)
    raise ValueError(mode)


CASES = [
    ("1d16", (16,), ("none", "axis_gray", "hilbert_gray")),
    ("1d256", (256,), ("none", "axis_gray", "hilbert_gray")),
    ("2d16x16", (16, 16), ("none", "axis_gray", "hilbert_gray")),
    ("3d8x8x8", (8, 8, 8), ("none", "axis_gray", "hilbert_gray")),
    # Reference script has no non-cube. Same axis_gray formula, own bit widths.
    ("2d8x4", (8, 4), ("none", "axis_gray")),
]


def emit(path):
    lines = []
    w = lines.append
    w("// Generated by tests/gen_embedding_golden.py. Do not edit.")
    w("// Cube maps match the external reference lcn_kdim_embeddings.py emb()")
    w("// (copied into the generator) with gray(n) = n ^ (n >> 1).")
    w("// 2d8x4 is the same axis_gray concatenation on unequal power-of-two sides;")
    w("// the reference script only emits cubes, so there is no hilbert_gray row.")
    w("#pragma once")
    w("")
    w("#include <cstddef>")
    w("#include <cstdint>")
    w("")
    w("struct EmbeddingGolden {")
    w("    const char* name;")
    w("    const char* mode; // none, axis_gray, hilbert_gray")
    w("    const size_t* shape;")
    w("    int rank;")
    w("    const uint32_t* forward; // grid index -> vertex")
    w("    int n;     // N, the product of the shape")
    w("    int edges; // grid edges (cells one step apart on one axis)")
    w("    int h1;    // grid edges whose vertices are cube neighbors")
    w("    int max_h; // largest Hamming distance across a grid edge")
    w("};")
    w("")

    records = []
    for name, shape, modes in CASES:
        ident_shape = f"kShape_{name}"
        w(f"static const size_t {ident_shape}[] = {{" +
          ", ".join(str(s) for s in shape) + "};")
        for mode in modes:
            perm = reference_perm(shape, mode)
            loc = locality(shape, perm)
            ident = f"kFwd_{name}_{mode}"
            w(f"static const uint32_t {ident}[] = {{")
            nums = [str(int(v)) for v in perm]
            for i in range(0, len(nums), 12):
                w("    " + ", ".join(nums[i:i + 12]) + ",")
            w("};")
            records.append((name, mode, ident_shape, len(shape), ident, len(perm), loc))
            print(f"{name:10} {mode:13} edges={loc['edges']:5} "
                  f"h1={loc['h1']:5} frac={loc['h1'] / loc['edges']:.6f} "
                  f"max={loc['max']} mean={loc['mean']:.4f}")
        w("")

    # 1-D identity of the two Gray modes, as the reference asserts.
    for name, shape, modes in CASES:
        if len(shape) == 1 and "hilbert_gray" in modes:
            a = reference_perm(shape, "axis_gray")
            h = reference_perm(shape, "hilbert_gray")
            assert np.array_equal(a, h), name

    w("static const EmbeddingGolden kEmbeddingGoldens[] = {")
    for name, mode, shape_ident, rank, fwd, n, loc in records:
        w(f'    {{"{name}", "{mode}", {shape_ident}, {rank}, {fwd}, {n}, '
          f'{loc["edges"]}, {loc["h1"]}, {loc["max"]}}},')
    w("};")
    w("")
    w(f"static constexpr int kEmbeddingGoldenCount = {len(records)};")
    w("")

    text = "\n".join(lines)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
    print(f"wrote {path} ({len(records)} rows)")


if __name__ == "__main__":
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "embedding_golden.inc")
    emit(out)
