# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 David Charles Liptak
"""The Butterfly networks of PROTOCOL.md.

Each maps a batch of fields, shape (batch, N), to a batch of fields.
N = 2^dim.

  ButterflyLinear  a product of Butterfly blocks, no tanh, no bias
                   (the transform task, and one matrix on Raman);
                   on the transform task also with skips
  ButterflyNet     Butterfly matrices with an activation between them
                   (the weight-matched network on Raman)

The multiply is the authors' own compiled routine, built from their
repository (see PROTOCOL.md). Nothing here re-implements it. The
starting weights come from butterfly_ref.py, which follows their code.

The LCN is not in this file. It is this repository's C++ library, trained
by lcn_raman and train_transforms.cpp.
"""

import glob
import importlib.util
import math
import os

import torch
from torch import nn

from butterfly_ref import butterfly_init

AUTHORS_COMMIT = '7217b5d93bc78e1229fed3761bcc70d943f604b7'


def _load_authors_multiply():
    """Load the authors' compiled library and return its multiply operator.

    The library is loaded directly, not through `import torch_butterfly`:
    that package's other modules need scipy, and the multiply does not.
    """
    spec = importlib.util.find_spec('torch_butterfly')
    if spec is None:
        raise ImportError("torch_butterfly is not installed; see PROTOCOL.md")
    folder = list(spec.submodule_search_locations)[0]
    found = glob.glob(os.path.join(folder, '_butterfly.*'))
    if not found:
        raise ImportError(f"no compiled _butterfly library in {folder}")
    torch.ops.load_library(found[0])
    return torch.ops.torch_butterfly.butterfly_multiply


_authors_multiply = _load_authors_multiply()


def butterfly_multiply(twiddle, x, increasing_stride=True):
    """The authors' compiled Butterfly multiply.

    twiddle: (1, blocks, dim, N/2, 2, 2), their layout. x: (batch, N).
    """
    return _authors_multiply(twiddle, x.unsqueeze(1), increasing_stride, None).squeeze(1)


class ButterflyLinear(nn.Module):
    """A product of Butterfly blocks with no nonlinearity.

    blocks = 1 is one Butterfly matrix. With more, the blocks alternate
    between rising and falling bit order, which is how the authors'
    routine builds a Kaleidoscope-style product.
    Weights: blocks * 2 * N * dim, with or without skips.

    With skips=True each block B maps h to (h + B h) / sqrt(2). The
    division keeps h the same size from block to block. Without it, 20
    blocks make the untrained network's output 650 to 1,000 times too
    large, because there is no tanh here to hold it.
    """

    def __init__(self, dim, blocks, init, generator, skips=False):
        super().__init__()
        n = 1 << dim
        shape = (1, blocks, dim, n // 2, 2, 2)
        self.twiddle = nn.Parameter(butterfly_init(shape, init, generator))
        self.skips = skips

    def forward(self, x):
        if not self.skips:
            return butterfly_multiply(self.twiddle, x)
        h = x
        for k in range(self.twiddle.shape[1]):
            # Rising order for blocks 0, 2, ..., falling for the rest, as
            # in the authors' product.
            u = butterfly_multiply(self.twiddle[:, k:k + 1], h, k % 2 == 0)
            h = (h + u) * math.sqrt(0.5)
        return h


class ButterflyNet(nn.Module):
    """Butterfly matrices with an activation between them.

    A chain of `units` stages. Each stage multiplies by one Butterfly
    matrix, or with pairs=True by a Butterfly matrix times a
    transposed-order one (the authors' two-block product, the building
    block of a Kaleidoscope matrix). The activation follows every stage
    but the last.

    With h the stage's input and B its multiply:
      no extras              h -> act(B h)
      bias                   h -> act(B h + b)
      bias, residual         h -> h + act(B h + b)
      bias, residual, norm   h -> h + act(B LayerNorm(h) + b)
    The last stage is the same with act left out.

    Weights: units * 2 * N * dim, doubled by pairs. Each bias adds N,
    each layer normalization 2 * N. Biases start at zero and layer
    normalization at its PyTorch default (scale 1, shift 0), so only
    the Butterfly weights draw from the seed.
    """

    def __init__(self, dim, units, init, generator, pairs=False, act='tanh',
                 bias=False, residual=False, norm=False):
        super().__init__()
        if norm and not residual:
            raise ValueError("layer normalization is only run with residual connections")
        n = 1 << dim
        shape = (1, 2 if pairs else 1, dim, n // 2, 2, 2)
        self.twiddles = nn.ParameterList(
            nn.Parameter(butterfly_init(shape, init, generator)) for _ in range(units))
        self.biases = nn.ParameterList(
            nn.Parameter(torch.zeros(n)) for _ in range(units)) if bias else None
        self.norms = nn.ModuleList(
            nn.LayerNorm(n) for _ in range(units)) if norm else None
        self.residual = residual
        self.act = {'tanh': torch.tanh, 'relu': torch.relu}[act]

    def forward(self, x):
        h = x
        last = len(self.twiddles) - 1
        for k, twiddle in enumerate(self.twiddles):
            u = h if self.norms is None else self.norms[k](h)
            u = butterfly_multiply(twiddle, u)
            if self.biases is not None:
                u = u + self.biases[k]
            if k < last:
                u = self.act(u)
            h = h + u if self.residual else u
        return h


def count_weights(model):
    return sum(p.numel() for p in model.parameters())
