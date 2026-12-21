# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 David Charles Liptak
"""The Butterfly network of PROTOCOL.md, for the transform task.

It maps a batch of fields, shape (batch, N), to a batch of fields.
N = 2^dim. It has no bias.

  ButterflyLinear  a product of Butterfly blocks, no tanh  (prior work)

The multiply is the authors' own compiled routine, built from their
repository (see PROTOCOL.md). Nothing here re-implements it. The
starting weights come from butterfly_ref.py, which follows their code.

The LCN is not in this file. It is the published hypercube-lcn package,
trained by lcn_package.py.
"""

import glob
import importlib.util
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
    Weights: blocks * 2 * N * dim.
    """

    def __init__(self, dim, blocks, init, generator):
        super().__init__()
        n = 1 << dim
        shape = (1, blocks, dim, n // 2, 2, 2)
        self.twiddle = nn.Parameter(butterfly_init(shape, init, generator))

    def forward(self, x):
        return butterfly_multiply(self.twiddle, x)


def count_weights(model):
    return sum(p.numel() for p in model.parameters())
