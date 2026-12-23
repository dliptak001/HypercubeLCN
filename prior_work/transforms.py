# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 David Charles Liptak
"""Task 2 of PROTOCOL.md: learn a fixed linear transform from examples.

Inputs are vectors of normal random numbers. The target is the
transform of the input. Both transforms are orthonormal, so the target
has the same size as the input and predicting all zeros scores an RMSE
of 1.0.

The discrete cosine transform is also made with its values in another
order. The numbers are the same ones; only their positions change:

  dct_reordered          inputs: the even positions going up, then the
                         odd positions going down; outputs: bit-reversed
  dct_outputs_reordered  outputs bit-reversed, inputs left as they are
"""

import numpy as np

DIM = 10
N = 1 << DIM
N_FIT, N_VAL = 10000, 2000
DATA_SEED = 20261220
TASKS = ('hadamard', 'dct', 'dct_reordered', 'dct_outputs_reordered')

NATURAL = np.arange(N)
EVENS_UP_ODDS_DOWN = np.concatenate([np.arange(0, N, 2), np.arange(N - 1, 0, -2)])
BIT_REVERSED = np.array([int(f'{i:0{DIM}b}'[::-1], 2) for i in range(N)])
# task -> (order of the inputs, order of the outputs)
ORDERS = {'dct_reordered': (EVENS_UP_ODDS_DOWN, BIT_REVERSED),
          'dct_outputs_reordered': (NATURAL, BIT_REVERSED)}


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
    """The transform in natural order, whichever order the task uses."""
    if task == 'hadamard':
        return hadamard_matrix(n)
    if task == 'dct' or task in ORDERS:
        return dct_matrix(n)
    raise ValueError(f"unknown task {task!r}")


def make_data(task):
    """Returns {'fit': (x, y), 'val': (x, y)} as float32 arrays.

    Every task starts from the same inputs. The targets are computed in
    natural order, and a reordered task then moves both to their places.
    """
    rng = np.random.default_rng(DATA_SEED)
    x = rng.standard_normal((N_FIT + N_VAL, N))
    y = x @ transform_matrix(task).T
    if task in ORDERS:
        order_in, order_out = ORDERS[task]
        x, y = x[:, order_in], y[:, order_out]
    x = np.ascontiguousarray(x, dtype=np.float32)
    y = np.ascontiguousarray(y, dtype=np.float32)
    return {'fit': (x[:N_FIT], y[:N_FIT]), 'val': (x[N_FIT:], y[N_FIT:])}
