# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 David Charles Liptak
"""Task 2 of PROTOCOL.md: learn a fixed linear transform from examples.

Inputs are vectors of normal random numbers. The target is the
transform of the input. Both transforms are orthonormal, so the target
has the same size as the input and predicting all zeros scores an RMSE
of 1.0.
"""

import numpy as np

DIM = 10
N = 1 << DIM
N_FIT, N_VAL = 10000, 2000
DATA_SEED = 20261220
TASKS = ('hadamard', 'dct')


def hadamard_matrix(n):
    """Walsh-Hadamard matrix in natural (Sylvester) order, scaled by 1 / sqrt(n)."""
    h = np.array([[1.0]])
    while h.shape[0] < n:
        h = np.block([[h, h], [h, -h]])
    return h / np.sqrt(n)


def dct_matrix(n):
    """Orthonormal DCT-II matrix: row k, column j."""
    k = np.arange(n)[:, None]
    j = np.arange(n)[None, :]
    m = np.sqrt(2.0 / n) * np.cos(np.pi * (2 * j + 1) * k / (2 * n))
    m[0, :] = np.sqrt(1.0 / n)
    return m


def transform_matrix(task, n=N):
    if task == 'hadamard':
        return hadamard_matrix(n)
    if task == 'dct':
        return dct_matrix(n)
    raise ValueError(f"unknown task {task!r}")


def make_data(task):
    """Returns {'fit': (x, y), 'val': (x, y)} as float32 arrays.

    The inputs are the same for both tasks; only the targets differ.
    """
    rng = np.random.default_rng(DATA_SEED)
    x = rng.standard_normal((N_FIT + N_VAL, N))
    y = x @ transform_matrix(task).T
    x = x.astype(np.float32)
    y = y.astype(np.float32)
    return {'fit': (x[:N_FIT], y[:N_FIT]), 'val': (x[N_FIT:], y[N_FIT:])}
