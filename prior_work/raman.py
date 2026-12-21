# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 David Charles Liptak
"""The Raman task's data path in Python, following lcn_raman step for step.

  - loading:   RamanDataset.cpp: the first `count` spectra of a folder in
               numeric file order, 2048 comma-separated values on the
               first line of <n>.data.txt (spectrum) and <n>.label.txt
               (baseline);
  - scaling:   RamanNorm.h: each spectrum to [-1, 1] by its own minimum
               and maximum, and its baseline by the same two numbers;
  - placement: Embedding.cpp AxisGray on one axis: bin i sits on
               position gray(i) = i ^ (i >> 1);
  - scoring:   RamanScore.h: predictions scaled back to counts, the mean
               squared error of each spectrum, the mean of those, then
               the square root.

check_raman.py confirms the four against lcn_raman's own printed score.

The spectra are read once and kept as .npy files under cache/, because
24,000 text files take a while to parse.
"""

import math
import os
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DATA_ROOT = Path(os.environ.get('RAMAN_DATA_ROOT',
                                'C:/HypercubeAI/data/RamanSpectraLCOHard'))
CACHE = HERE / 'cache'

DIM = 11
N = 1 << DIM
TRAIN_COUNT = 10000          # lcn_raman kTrainSamples
VAL_COUNT = 2000             # lcn_raman kTestSamples
ORDERS = ('natural', 'gray')

# Position of bin i under AxisGray on one axis.
GRAY = np.arange(N) ^ (np.arange(N) >> 1)


def _read_values(path):
    with open(path) as f:
        line = f.readline()
    values = np.array([float(t) for t in line.split(',')], dtype=np.float32)
    if values.size != N:
        raise ValueError(f"expected {N} values in {path}, got {values.size}")
    return values


def load_split(name, count):
    """(spectra, baselines) as float32 arrays of shape (count, 2048), in counts."""
    spec_file = CACHE / f"{name}_{count}_spectra.npy"
    base_file = CACHE / f"{name}_{count}_baselines.npy"
    if spec_file.exists() and base_file.exists():
        return np.load(spec_file), np.load(base_file)

    folder = DATA_ROOT / name
    suffix = '.data.txt'
    numbers = sorted(int(p.name[:-len(suffix)]) for p in folder.iterdir()
                     if p.name.endswith(suffix) and p.name[:-len(suffix)].isdigit())
    if len(numbers) < count:
        raise ValueError(f"{folder} has {len(numbers)} spectra, need {count}")
    spectra = np.empty((count, N), dtype=np.float32)
    baselines = np.empty((count, N), dtype=np.float32)
    for row, number in enumerate(numbers[:count]):
        spectra[row] = _read_values(folder / f"{number}.data.txt")
        baselines[row] = _read_values(folder / f"{number}.label.txt")
    CACHE.mkdir(exist_ok=True)
    np.save(spec_file, spectra)
    np.save(base_file, baselines)
    return spectra, baselines


def scale(spectra, baselines):
    """RamanNorm: returns (x, y, lo, span). A flat spectrum scales to zeros."""
    lo = spectra.min(axis=1)
    span = spectra.max(axis=1) - lo
    safe = np.where(span == 0, np.float32(1), span)
    s = (np.float32(2) / safe)[:, None]
    x = (spectra - lo[:, None]) * s - np.float32(1)
    y = (baselines - lo[:, None]) * s - np.float32(1)
    flat = span == 0
    x[flat] = 0
    y[flat] = 0
    return x.astype(np.float32), y.astype(np.float32), lo, span


def place(values, order):
    """Bin order -> the order the network sees."""
    if order == 'natural':
        return values
    out = np.empty_like(values)
    out[:, GRAY] = values
    return out


def unplace(values, order):
    """The network's order -> bin order."""
    if order == 'natural':
        return values
    return values[:, GRAY]


def to_counts(scaled, lo, span):
    """RamanNorm::Invert."""
    return (scaled + np.float32(1)) * (np.float32(0.5) * span)[:, None] + lo[:, None]


def rmse_counts(predicted, baselines):
    """RamanRmse: per-spectrum mean squared error, averaged, then the root."""
    d = baselines.astype(np.float64) - predicted.astype(np.float64)
    per_spectrum = (d * d).mean(axis=1)
    return math.sqrt(float(per_spectrum.mean()))


class Split:
    """One split, scaled and placed: x and y feed a network, score() rates it."""

    def __init__(self, name, count, order):
        spectra, self.baselines = load_split(name, count)
        x, y, self.lo, self.span = scale(spectra, self.baselines)
        self.order = order
        self.x = place(x, order)
        self.y = place(y, order)

    def score(self, outputs):
        """RMSE in counts of a network's outputs for self.x, shape (count, 2048)."""
        return rmse_counts(to_counts(unplace(outputs, self.order), self.lo, self.span),
                           self.baselines)


def make_data(order):
    """{'fit': Split, 'val': Split} for one input order."""
    return {'fit': Split('Training', TRAIN_COUNT, order),
            'val': Split('Validation', VAL_COUNT, order)}
