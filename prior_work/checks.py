# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 David Charles Liptak
"""Correctness checks for the networks. Run before any result counts.

    python checks.py

Each check prints PASS or FAIL. The process exits non-zero on any FAIL.
"""

import math
import sys

import numpy as np
import torch

import networks
import run_transforms
import transforms
from butterfly_ref import butterfly_init, butterfly_multiply_torch

failures = []


def check(name, ok, detail=''):
    print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}")
    if not ok:
        failures.append(name)


def dense_stage(t, log_stride, n):
    """One Butterfly stage written out as an ordinary n x n matrix."""
    stride = 1 << log_stride
    m = np.zeros((n, n))
    t = t.reshape(n // (2 * stride), stride, 2, 2)
    for g in range(n // (2 * stride)):
        for k in range(stride):
            for i in range(2):
                for j in range(2):
                    m[g * 2 * stride + i * stride + k,
                      g * 2 * stride + j * stride + k] = t[g, k, i, j]
    return m


def dense_butterfly(twiddle, increasing_stride=True):
    """The whole product, stage by stage, as an ordinary matrix."""
    _, nblocks, log_n, half, _, _ = twiddle.shape
    n = 2 * half
    m = np.eye(n)
    inc = increasing_stride
    for block in range(nblocks):
        for idx in range(log_n):
            log_stride = idx if inc else log_n - 1 - idx
            m = dense_stage(twiddle[0, block, idx], log_stride, n) @ m
        inc = not inc
    return m


def main():
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float64)
    gen = torch.Generator().manual_seed(7)

    # 1. The copied multiply against the stages multiplied out as matrices.
    for dim, blocks in ((4, 1), (6, 1), (5, 3)):
        n = 1 << dim
        tw = butterfly_init((1, blocks, dim, n // 2, 2, 2), 'randn', gen).double()
        x = torch.randn((5, n), generator=gen, dtype=torch.float64)
        got = butterfly_multiply_torch(tw, x.unsqueeze(1), True).squeeze(1).numpy()
        want = x.numpy() @ dense_butterfly(tw.numpy()).T
        err = np.abs(got - want).max()
        check(f"butterfly multiply = dense product (dim {dim}, {blocks} block)",
              err < 1e-10, f"max error {err:.1e}")

    # 2. Every 2 x 2 block set to the Hadamard block gives the Hadamard matrix.
    dim = 6
    n = 1 << dim
    block = torch.tensor([[1.0, 1.0], [1.0, -1.0]]) / math.sqrt(2)
    tw = block.expand(1, 1, dim, n // 2, 2, 2).contiguous()
    got = butterfly_multiply_torch(tw, torch.eye(n).unsqueeze(1), True).squeeze(1).numpy().T
    err = np.abs(got - transforms.hadamard_matrix(n)).max()
    check("Hadamard blocks give the Hadamard matrix", err < 1e-12, f"max error {err:.1e}")

    # 3. 'ortho' starting weights: every 2 x 2 block is orthogonal.
    tw = butterfly_init((1, 2, 5, 16, 2, 2), 'ortho', gen).double()
    eye = tw @ tw.transpose(-1, -2)
    err = (eye - torch.eye(2)).abs().max().item()
    check("'ortho' blocks are orthogonal", err < 1e-6, f"max error {err:.1e}")

    # 4. The authors' compiled multiply, which the runs use, against the
    #    copied routine: outputs and gradients, one block and several.
    worst_out = worst_grad = 0.0
    for dim, blocks in ((5, 1), (7, 1), (6, 4), (10, 3)):
        n = 1 << dim
        tw = butterfly_init((1, blocks, dim, n // 2, 2, 2), 'randn', gen).double()
        x = torch.randn((4, n), generator=gen, dtype=torch.float64)
        a = tw.clone().requires_grad_(True)
        b = tw.clone().requires_grad_(True)
        got = networks.butterfly_multiply(a, x)
        want = butterfly_multiply_torch(b, x.unsqueeze(1), True).squeeze(1)
        worst_out = max(worst_out, ((got - want).abs().max() / want.abs().max()).item())
        (got ** 2).sum().backward()
        (want ** 2).sum().backward()
        worst_grad = max(worst_grad,
                         ((a.grad - b.grad).abs().max() / b.grad.abs().max()).item())
    check("the compiled multiply = the copied routine, outputs", worst_out < 1e-12,
          f"largest relative difference {worst_out:.1e}")
    check("the compiled multiply = the copied routine, gradients", worst_grad < 1e-12,
          f"largest relative difference {worst_grad:.1e}")

    #    The Butterfly network itself, built the way the runs build it.
    net = networks.ButterflyLinear(6, 3, 'randn', gen).double()
    x = torch.randn((4, 64), generator=gen, dtype=torch.float64)
    want = butterfly_multiply_torch(net.twiddle, x.unsqueeze(1), True).squeeze(1)
    err = (net(x) - want).abs().max().item()
    check("the Butterfly network = the copied routine", err < 1e-12, f"max error {err:.1e}")

    #    With skips: each block's matrix written out by the copied routine,
    #    M = (I + B) / sqrt(2), and their product. Gradients by autograd
    #    through that product.
    net = networks.ButterflyLinear(6, 4, 'randn', gen, skips=True).double()
    tw = net.twiddle.detach().clone().requires_grad_(True)
    eye = torch.eye(64, dtype=torch.float64)
    want = x
    for k in range(4):
        b = butterfly_multiply_torch(tw[:, k:k + 1], eye.unsqueeze(1), k % 2 == 0).squeeze(1)
        want = want @ ((eye + b) / math.sqrt(2))
    got = net(x)
    (got ** 2).sum().backward()
    (want ** 2).sum().backward()
    err = max((got - want).abs().max().item() / want.abs().max().item(),
              (net.twiddle.grad - tw.grad).abs().max().item() / tw.grad.abs().max().item())
    check("the Butterfly network with skips = its matrices multiplied out", err < 1e-12,
          f"largest relative difference, outputs and gradients {err:.1e}")

    torch.set_default_dtype(torch.float32)

    # 5. The LCN is the published package, at the version the protocol names.
    import hypercube_lcn
    shape = run_transforms.SHAPES['lcn'][20]
    lcn = hypercube_lcn.LCN(run_transforms.DIM, seed=1, z_max=shape['z_max'],
                            gather_span=shape['span'])
    check("the LCN is hypercube-lcn 1.4.0 from PyPI",
          hypercube_lcn.__version__ == '1.4.0' and 'site-packages' in hypercube_lcn.__file__,
          f"{hypercube_lcn.__version__} at {hypercube_lcn.__file__}")
    check("the LCN's weight count matches the protocol", lcn.num_weights == 409600,
          str(lcn.num_weights))
    shape8 = run_transforms.SHAPES['lcn'][16]
    lcn8 = hypercube_lcn.LCN(run_transforms.DIM, seed=1, z_max=shape8['z_max'],
                             gather_span=shape8['span'])
    check("the 8-layer LCN's weight count matches the protocol",
          shape8['z_max'] == 8 and lcn8.num_weights == 327680, str(lcn8.num_weights))

    #    How far one input reaches. Change input 0 alone and count the
    #    outputs that move: with 10 layers all 1024 can, with 8 layers the
    #    11 outputs that are 9 or 10 bits away cannot.
    rng = np.random.default_rng(7)
    base = rng.standard_normal(lcn.N).astype(np.float32)
    bumped = base.copy()
    bumped[0] += 1.0
    far = np.array([bin(v).count('1') >= 9 for v in range(lcn.N)])
    moved10 = lcn.forward(base).copy() != lcn.forward(bumped)
    moved8 = lcn8.forward(base).copy() != lcn8.forward(bumped)
    check("10-layer LCN: one input reaches every output", bool(moved10.all()),
          f"{int(moved10.sum())} of {lcn.N} outputs moved")
    check("8-layer LCN: one input reaches all but the 11 outputs 9 or 10 bits away",
          int(far.sum()) == 11 and not moved8[far].any() and bool(moved8[~far].all()),
          f"{int(moved8.sum())} of {lcn.N} outputs moved")

    # 6. The package's loss is half the sum of squared errors, as train.py's is.
    x = np.linspace(-1, 1, lcn.N, dtype=np.float32)
    target = np.zeros(lcn.N, dtype=np.float32)
    out = lcn.forward(x).astype(np.float64)
    got = lcn.loss(target)
    want = 0.5 * float(out @ out)
    check("the package's loss = half the sum of squared errors",
          abs(got - want) <= 1e-4 * max(1.0, abs(want)), f"{got:.6f} against {want:.6f}")

    # 7. Weight counts match PROTOCOL.md.
    want_weights = {('butterfly', 1): 20480, ('butterfly', 20): 409600,
                    ('butterfly_skips', 20): 409600}
    bad = []
    for (net_name, units), want in want_weights.items():
        option = run_transforms.OPTIONS.get(net_name, ('none',))[0]
        got = networks.count_weights(run_transforms.build(net_name, units, option, 1))
        if got != want or got > units * run_transforms.UNIT:
            bad.append((net_name, units, got, want))
    check("the Butterfly network's weight counts match the protocol", not bad, str(bad) if bad else "")

    # 8. Both transforms are orthonormal, with one known value each.
    n = transforms.N
    for task in transforms.TASKS:
        m = transforms.transform_matrix(task)
        err = np.abs(m @ m.T - np.eye(n)).max()
        check(f"{task} matrix is orthonormal", err < 1e-10, f"max error {err:.1e}")
    ones = np.ones(n)
    d = transforms.dct_matrix(n) @ ones
    check("DCT of a constant is one spike",
          abs(d[0] - math.sqrt(n)) < 1e-9 and np.abs(d[1:]).max() < 1e-9)
    h = transforms.hadamard_matrix(n)
    check("Hadamard first row is constant", np.allclose(h[0], 1 / math.sqrt(n)))

    # 9. The shuffle's engine is std::mt19937_64: the C++ standard gives
    #    the 10000th output of the default seed.
    from portable_rng import Mt19937_64, rng_shuffle
    eng = Mt19937_64(5489)
    for _ in range(9999):
        eng()
    check("shuffle engine = std::mt19937_64", eng() == 9981545732273789042)
    items = list(range(1000))
    rng_shuffle(items, Mt19937_64(1))
    check("shuffle gives a permutation", sorted(items) == list(range(1000))
          and items != list(range(1000)))

    # 10. The Raman network (ButterflyNet): weight counts, and each form's
    #     output against the same sum written out with the copied multiply.
    import run_raman
    torch.set_default_dtype(torch.float64)

    def raman_net(extras, variant, seed=3):
        job = {'units': run_raman.MATCHED, 'extras': extras, 'variant': variant,
               'init': 'randn', 'order': 'natural'}
        return run_raman.build(job, torch.Generator().manual_seed(seed))

    n11 = 1 << run_raman.DIM
    want_counts = {('none', 'base'): 540672, ('none', 'pairs'): 540672,
                   ('bias', 'base'): 540672 + 12 * n11,
                   ('bias', 'pairs'): 540672 + 6 * n11,
                   ('bias-res', 'base'): 540672 + 12 * n11,
                   ('bias-res-norm', 'base'): 540672 + 12 * n11 + 24 * n11}
    bad = [(k, networks.count_weights(raman_net(*k)), w)
           for k, w in want_counts.items() if networks.count_weights(raman_net(*k)) != w]
    check("the Raman Butterfly network's weight counts match the protocol",
          not bad, str(bad) if bad else "")
    check("the pairs form has 6 stages of 2 blocks, the others 12 stages of 1",
          [tuple(t.shape[:2]) for t in raman_net('none', 'pairs').twiddles] == [(1, 2)] * 6
          and [tuple(t.shape[:2]) for t in raman_net('none', 'base').twiddles] == [(1, 1)] * 12)

    one = run_raman.build({'units': 1, 'init': 'ortho', 'order': 'gray'},
                          torch.Generator().manual_seed(5))
    same = networks.ButterflyLinear(run_raman.DIM, 1, 'ortho',
                                    torch.Generator().manual_seed(5))
    check("the single-matrix Raman network is ButterflyLinear with one block",
          torch.equal(one.twiddle, same.twiddle))

    x11 = torch.randn(3, n11, generator=torch.Generator().manual_seed(8))
    worst = 0.0
    for extras in run_raman.EXTRAS:
        for variant in run_raman.VARIANTS:
            net = raman_net(extras, variant)
            g = torch.Generator().manual_seed(9)
            with torch.no_grad():                 # so bias and scale are not all 0 and 1
                if net.biases is not None:
                    for b in net.biases:
                        b.copy_(0.1 * torch.randn(b.shape, generator=g))
                if net.norms is not None:
                    for m in net.norms:
                        m.weight.copy_(1 + 0.1 * torch.randn(m.weight.shape, generator=g))
                        m.bias.copy_(0.1 * torch.randn(m.bias.shape, generator=g))
            act = torch.relu if 'relu' in variant else torch.tanh
            h = x11
            stages = len(net.twiddles)
            for k in range(stages):
                u = h
                if 'norm' in extras:
                    mean = u.mean(dim=1, keepdim=True)
                    var = ((u - mean) ** 2).mean(dim=1, keepdim=True)
                    u = (u - mean) / torch.sqrt(var + 1e-5) * net.norms[k].weight + net.norms[k].bias
                u = butterfly_multiply_torch(net.twiddles[k].detach(), u.unsqueeze(1)).squeeze(1)
                if 'bias' in extras:
                    u = u + net.biases[k]
                if k < stages - 1:
                    u = act(u)
                h = h + u if 'res' in extras else u
            with torch.no_grad():
                worst = max(worst, float((net(x11) - h).abs().max()))
    check("every Raman Butterfly form = the same sum written out",
          worst < 1e-9, f"max difference {worst:.1e} over 16 forms")

    print()
    print("all checks passed" if not failures else f"{len(failures)} FAILED: {failures}")
    return 1 if failures else 0


if __name__ == '__main__':
    sys.exit(main())
