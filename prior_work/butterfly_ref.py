# SPDX-License-Identifier: Apache-2.0
#
# The Butterfly multiply and starting weights of Dao et al.
#
# Source: https://github.com/HazyResearch/butterfly (Apache-2.0),
# commit 7217b5d93bc78e1229fed3761bcc70d943f604b7:
#   torch_butterfly/multiply.py   butterfly_multiply_torch
#   torch_butterfly/butterfly.py  Butterfly.reset_parameters
#
# Changes from the source:
#   - butterfly_multiply_torch is copied unchanged.
#   - The two starting-weight schemes ('randn' and 'ortho') are taken
#     out of the Butterfly class into butterfly_init. They draw from a
#     seeded generator passed in, where the source uses the global one.
#     Only the real-valued case is kept.
#
# The source package's default path is a compiled extension. This file
# uses the pure-PyTorch routine the same authors ship beside it.

import math

import torch
from torch.nn import functional as F


def butterfly_multiply_torch(twiddle, input, increasing_stride=True, output_size=None):
    batch_size, nstacks, input_size = input.shape
    nblocks = twiddle.shape[1]
    log_n = twiddle.shape[2]
    n = 1 << log_n
    assert twiddle.shape == (nstacks, nblocks, log_n, n // 2, 2, 2)
    # Pad or trim input to size n
    input = F.pad(input, (0, n - input_size)) if input_size < n else input[:, :, :n]
    output_size = n if output_size is None else output_size
    assert output_size <= n
    output = input.contiguous()
    cur_increasing_stride = increasing_stride
    for block in range(nblocks):
        for idx in range(log_n):
            log_stride = idx if cur_increasing_stride else log_n - 1 - idx
            stride = 1 << log_stride
            # shape (nstacks, n // (2 * stride), 2, 2, stride)
            t = twiddle[:, block, idx].view(
                nstacks, n // (2 * stride), stride, 2, 2).permute(0, 1, 3, 4, 2)
            output_reshape = output.view(
                batch_size, nstacks, n // (2 * stride), 1, 2, stride)
            output = (t * output_reshape).sum(dim=4)
        cur_increasing_stride = not cur_increasing_stride
    return output.view(batch_size, nstacks, n)[:, :, :output_size]


def butterfly_init(shape, init, generator):
    """Starting weights for a real twiddle tensor whose last two axes are 2 x 2.

    'randn': normal, scaled by 1 / sqrt(2).
    'ortho': each 2 x 2 block a random rotation or reflection.
    """
    if init == 'randn':
        scaling = 1.0 / math.sqrt(2)
        return torch.randn(shape, generator=generator) * scaling
    if init == 'ortho':
        core_shape = shape[:-2]
        theta = torch.rand(core_shape, generator=generator) * math.pi * 2
        c, s = torch.cos(theta), torch.sin(theta)
        # Rotation (+1) or reflection (-1)
        det = torch.randint(0, 2, core_shape, generator=generator).to(c.dtype) * 2 - 1
        return torch.stack((torch.stack((det * c, -det * s), dim=-1),
                            torch.stack((s, c), dim=-1)), dim=-2)
    raise ValueError(f"unknown init {init!r}")
