"""Basic tests for the hypercube_lcn package.

Small cubes (dim 4-6) keep every test fast; the goal is contract
coverage, not benchmark scores.
"""

import math
import pickle

import numpy as np
import pytest

import hypercube_lcn as hl


def make_net(**kw):
    """A small LCN: dim 4, span 2, everything else the package defaults
    unless overridden."""
    args = dict(dim=4, gather_span=2)
    args.update(kw)
    return hl.LCN(**args)


# ── Construction / validation ──

def test_version():
    assert isinstance(hl.__version__, str) and hl.__version__
    assert hl.__version__ == hl._core.__version__


def test_sizes():
    net = make_net(dim=5, z_max=3, gather_span=2)
    assert net.dim == 5
    assert net.N == 32
    assert net.z_max == 3
    assert net.gather_span == 2
    assert net.num_weights == (32 * 5 + 1) * 2 * 3


def test_default_gather_span():
    # Same default as CoreConfig in Core.h.
    assert hl.LCN(dim=4).gather_span == 3
    assert hl._core._Core(4).gather_span == 3


def test_z_max_zero_resolves_to_dim():
    net = make_net(dim=4, z_max=0)
    assert net.z_max == 4


def test_dim_bounds():
    with pytest.raises(ValueError):
        hl.LCN(dim=3)
    with pytest.raises(ValueError):
        hl.LCN(dim=25)


def test_dim_accepts_any_integer_type():
    # A NumPy integer is an integer; a float or a bool is not.
    net = hl.LCN(dim=np.int64(4))
    assert net.dim == 4 and net.N == 16
    assert type(pickle.loads(pickle.dumps(net))._ctor["dim"]) is int
    for bad in (4.0, np.float32(4), True, "4", None):
        with pytest.raises(ValueError):
            hl.LCN(dim=bad)


def test_bad_config_throws():
    with pytest.raises(ValueError):
        make_net(gather_span=1)
    with pytest.raises(ValueError):
        make_net(gather_span=7)
    with pytest.raises(ValueError):
        make_net(z_max=1)
    with pytest.raises(ValueError):
        make_net(lr=-1.0)
    with pytest.raises(ValueError):
        make_net(lr_min_frac=2.0)
    with pytest.raises(ValueError):
        make_net(beta1=1.0)
    with pytest.raises(ValueError):
        make_net(beta2=-0.1)
    with pytest.raises(ValueError):
        make_net(eps=0.0)
    with pytest.raises(ValueError):
        make_net(lr_decay_epochs=-1)
    # NaN must be rejected even under fast-math (bit-level guard)
    with pytest.raises(ValueError):
        make_net(lr=float("nan"))
    with pytest.raises(ValueError):
        make_net(lr_min_frac=float("nan"))
    with pytest.raises(ValueError):
        make_net(eps=float("inf"))


# ── Starting weights are the same on every platform ──

def _mt19937_64(seed):
    """std::mt19937_64 as the C++ standard defines it, in plain Python
    integers. Yields its 64-bit outputs."""
    mask = (1 << 64) - 1
    n, m = 312, 156
    mt = [seed & mask]
    for i in range(1, n):
        prev = mt[-1]
        mt.append((6364136223846793005 * (prev ^ (prev >> 62)) + i) & mask)
    while True:
        for i in range(n):
            x = (mt[i] & 0xFFFFFFFF80000000) | (mt[(i + 1) % n] & 0x7FFFFFFF)
            xa = x >> 1
            if x & 1:
                xa ^= 0xB5026F5AA96619E9
            mt[i] = mt[(i + m) % n] ^ xa
        for y in mt:
            y ^= (y >> 29) & 0x5555555555555555
            y ^= (y << 17) & 0x71D67FFFEDA60000
            y ^= (y << 37) & 0xFFF7EEE000000000
            y ^= y >> 43
            yield y


def test_reference_engine_matches_the_standard():
    # The C++ standard gives this check value: the 10000th output of a
    # default-seeded std::mt19937_64.
    gen = _mt19937_64(5489)
    for _ in range(9999):
        next(gen)
    assert next(gen) == 9981545732273789042


@pytest.mark.parametrize("dim,span,seed", [
    (4, 2, 7),
    (5, 3, 934791766227647176),
    (6, 6, 2**64 - 1),
])
def test_starting_weights_are_portable(dim, span, seed):
    # Core draws each weight as RngNormal times PortableInvSqrt(dim *
    # gather_span) (both in Rng.h), then narrows it to float. The same
    # steps in Python integers must give the same bits, on every
    # compiler and platform.
    net = hl.LCN(dim=dim, gather_span=span, seed=seed)
    gen = _mt19937_64(seed)
    sd = math.isqrt((1 << 62) // (dim * span)) * 2.0**-31
    count = net.num_weights
    want = np.empty(count, dtype=np.float32)
    for k in range(count):
        total = 0
        for _ in range(6):
            r = next(gen)
            total += (r >> 32) + (r & 0xFFFFFFFF)
        centered = total - 6 * 0xFFFFFFFF
        want[k] = np.float32(centered * 2.0**-32 * sd)
    np.testing.assert_array_equal(net.weights, want)


# ── Forward ──

def test_forward_shape_and_determinism():
    net1 = make_net(seed=7)
    net2 = make_net(seed=7)
    x = np.linspace(-1, 1, net1.N, dtype=np.float32)
    y1 = net1.forward(x)
    y2 = net2.forward(x)
    assert y1.shape == (net1.N,)
    assert y1.dtype == np.float32
    np.testing.assert_array_equal(y1, y2)


def test_forward_seed_changes_output():
    x = np.linspace(-1, 1, 16, dtype=np.float32)
    y1 = make_net(seed=1).forward(x)
    y2 = make_net(seed=2).forward(x)
    assert not np.array_equal(y1, y2)


def test_forward_wrong_length_throws():
    net = make_net()
    with pytest.raises(ValueError):
        net.forward(np.zeros(net.N + 1, dtype=np.float32))


def test_output_is_unbounded():
    # The last depth writes its raw sum: no tanh confines the output.
    # All-ones weights on a saturating input: every earlier depth writes
    # tanh(large) = 1, so the last depth sums (dim + 1) * gather_span
    # ones, self-tap included.
    net = make_net(dim=4, gather_span=2)
    net.weights = np.ones(net.num_weights, dtype=np.float32)
    y = net.forward(100.0 * np.ones(net.N, dtype=np.float32))
    np.testing.assert_allclose(
        y, (net.dim + 1) * net.gather_span, rtol=1e-5)


def test_tanh_last_option_is_gone():
    with pytest.raises(TypeError):
        make_net(tanh_last=False)


# ── Training ──

def test_fit_reduces_loss():
    rng = np.random.default_rng(0)
    net = make_net(dim=4, lr=1e-2)
    n = net.N
    fields = rng.standard_normal((64, n)).astype(np.float32)
    targets = np.roll(fields, 1, axis=1) * 0.5  # a learnable local-ish map

    first = 0.0
    for i in range(64):
        net.forward(fields[i])
        first += net.loss(targets[i])

    net.fit(fields, targets, epochs=30, batch_size=16)

    last = 0.0
    for i in range(64):
        net.forward(fields[i])
        last += net.loss(targets[i])
    assert last < first * 0.5


def test_fit_rejects_empty_sample_set():
    net = make_net(dim=4)
    with pytest.raises(ValueError, match="at least one sample"):
        net.fit(np.zeros((0, net.N), dtype=np.float32),
                np.zeros((0, net.N), dtype=np.float32), epochs=1)


def test_fit_smaller_than_one_batch_trains():
    # Fewer samples than batch_size is one short batch, not an error.
    net = make_net(dim=4)
    before = net.weights
    net.fit(np.ones((5, net.N), dtype=np.float32),
            np.zeros((5, 4), dtype=np.float32), epochs=1, batch_size=32)
    assert not np.array_equal(net.weights, before)


def test_masked_loss_width():
    # Target width must be 1 .. N.
    net = make_net(dim=4)
    x = np.zeros(net.N, dtype=np.float32)
    net.forward(x)
    assert net.loss(np.zeros(4, dtype=np.float32)) >= 0.0
    with pytest.raises(ValueError):
        net.loss(np.zeros(net.N + 1, dtype=np.float32))
    with pytest.raises(ValueError):
        net.loss(np.zeros(0, dtype=np.float32))


def test_grad_accumulates_and_zeroes():
    net = make_net(dim=4)
    x = np.ones(net.N, dtype=np.float32)
    t = np.zeros(net.N, dtype=np.float32)
    net.zero_grad()
    net.forward(x)
    net.loss(t)
    net.backward()
    g1 = net.grad.copy()
    assert np.any(g1 != 0.0)
    net.forward(x)
    net.loss(t)
    net.backward()
    g2 = net.grad
    np.testing.assert_allclose(g2, 2.0 * g1, rtol=1e-4)
    net.zero_grad()
    assert not np.any(net.grad)


def test_adam_tiny_gradient_keeps_weights_finite():
    # A gradient this small squares to a number too small to be a normal
    # float. The step must still leave every weight finite. It is also
    # far too small to move a weight.
    net = make_net(dim=4)
    before = net.weights
    net.zero_grad()
    net.accumulate_grad(np.full(net.num_weights, 1e-20, dtype=np.float32))
    net.adam()
    after = net.weights
    assert np.all(np.isfinite(after))
    np.testing.assert_allclose(after, before, rtol=0, atol=1e-6)


def test_accumulate_grad_merges_workers():
    # Data-parallel contract: worker gradients merged into the master
    # match the same samples run serially on one instance.
    master = make_net(dim=4)
    workers = [make_net(dim=4) for _ in range(2)]
    rng = np.random.default_rng(7)
    xs = rng.standard_normal((4, master.N)).astype(np.float32)
    ts = rng.standard_normal((4, master.N)).astype(np.float32)

    serial = make_net(dim=4)
    serial.zero_grad()
    for i in range(4):
        serial.forward(xs[i])
        serial.loss(ts[i])
        serial.backward()
    g_serial = serial.grad

    for k, w in enumerate(workers):
        w.weights = master.weights
        w.zero_grad()
        for i in range(k, 4, 2):  # strided share
            w.forward(xs[i])
            w.loss(ts[i])
            w.backward()
    master.zero_grad()
    for w in workers:
        master.accumulate_grad(w.grad)
    np.testing.assert_allclose(master.grad, g_serial, rtol=1e-4, atol=1e-6)


def test_accumulate_grad_wrong_length_throws():
    net = make_net(dim=4)
    with pytest.raises(ValueError):
        net.accumulate_grad(np.zeros(net.num_weights - 1, dtype=np.float32))


def test_backward_requires_fresh_loss():
    net = make_net(dim=4)
    x = np.zeros(net.N, dtype=np.float32)
    t = np.zeros(net.N, dtype=np.float32)
    net.forward(x)
    with pytest.raises(ValueError):
        net.backward()          # no loss against this forward
    net.loss(t)
    net.backward()              # in order: fine
    with pytest.raises(ValueError):
        net.backward()          # seed consumed: needs a fresh loss
    net.forward(x)
    with pytest.raises(ValueError):
        net.backward()          # stale: new forward, no new loss


def test_backward_rejected_before_any_forward():
    net = make_net(dim=4)
    with pytest.raises(ValueError):
        net.backward()


def test_backward_rejected_after_weight_mutation():
    net = make_net(dim=4)
    x = np.zeros(net.N, dtype=np.float32)
    t = np.zeros(net.N, dtype=np.float32)

    # adam between loss and backward: activations no longer match weights
    net.zero_grad()
    net.forward(x)
    net.loss(t)
    net.adam()
    with pytest.raises(ValueError):
        net.backward()

    # same for a weights load
    net.forward(x)
    net.loss(t)
    net.weights = net.weights.copy()
    with pytest.raises(ValueError):
        net.backward()


def test_restore_best():
    rng = np.random.default_rng(1)
    net = make_net(dim=4, restore_best=True)
    w0 = net.weights
    net.observe(1.0, 0)
    assert net.has_best and net.best_epoch == 0
    # worsen the weights, then a worse metric must NOT snapshot
    net.weights = rng.standard_normal(net.num_weights).astype(np.float32)
    net.observe(2.0, 1)
    assert net.best_epoch == 0
    net.restore_best()
    np.testing.assert_array_equal(net.weights, w0)


def test_reset_clears_optimizer():
    net = make_net(dim=4, restore_best=True)
    net.observe(1.0, 3)
    assert net.has_best
    net.reset()
    assert not net.has_best
    assert net.best_epoch == -1
    assert net.best_metric == float("inf")


def test_no_best_before_any_observe():
    net = make_net(dim=4, restore_best=True)
    assert not net.has_best
    assert net.best_epoch == -1
    assert net.best_metric == float("inf")


def test_observe_ignores_non_finite_metrics():
    net = make_net(dim=4, restore_best=True)
    for bad in (float("nan"), float("inf"), float("-inf")):
        net.observe(bad, 0)
        assert not net.has_best
    net.observe(1.0, 1)
    assert net.has_best and net.best_epoch == 1
    for bad in (float("nan"), float("inf"), float("-inf")):
        net.observe(bad, 2)
        assert net.best_epoch == 1 and net.best_metric == 1.0


# ── Weights / persistence ──

def test_weights_roundtrip():
    net = make_net(dim=4)
    w = net.weights
    assert w.size == net.num_weights
    w2 = np.arange(w.size, dtype=np.float32) / w.size
    net.weights = w2
    np.testing.assert_array_equal(net.weights, w2)
    with pytest.raises(ValueError):
        net.weights = w2[:-1]


def test_pickle_roundtrip(tmp_path):
    rng = np.random.default_rng(2)
    net = make_net(dim=5, z_max=3, gather_span=3, seed=99)
    net.weights = rng.standard_normal(net.num_weights).astype(np.float32)
    x = rng.standard_normal(net.N).astype(np.float32)
    y_before = net.forward(x)

    path = tmp_path / "model.pkl"
    net.save(path)
    loaded = hl.LCN.load(path)

    assert loaded.dim == 5 and loaded.z_max == 3 and loaded.gather_span == 3
    assert loaded.seed == 99
    np.testing.assert_array_equal(loaded.forward(x), y_before)


def test_repr():
    r = repr(make_net(dim=4))
    assert "LCN(dim=4" in r


# ── Layout identity (depth, axis, tap, vertex; then depth, tap) ──

def _tap_offset(z, axis, k, dim, span, n):
    """Start of the n-weight table for (depth z, axis, tap k)."""
    return ((z * dim + axis) * span + k) * n


def _self_offset(z, k, dim, span, n, z_max):
    """The self-tap number for (depth z, tap k)."""
    return z_max * dim * span * n + z * span + k


def _numpy_forward(x, w, dim, n, z_max, span):
    """Independent float64 forward pass: tanh on every depth but the
    last. Returns the output and the whole history stack."""
    s = np.zeros((z_max + span) * n, dtype=np.float64)
    s[(span - 1) * n : span * n] = x
    for z in range(z_max):
        out = np.zeros(n, dtype=np.float64)
        for axis in range(dim):
            idx = np.arange(n) ^ (1 << axis)
            for k in range(span):
                src = s[(z + k) * n : (z + k + 1) * n]
                off = _tap_offset(z, axis, k, dim, span, n)
                out += w[off : off + n] * src[idx]
        for k in range(span):
            src = s[(z + k) * n : (z + k + 1) * n]
            out += w[_self_offset(z, k, dim, span, n, z_max)] * src
        if z + 1 < z_max:
            out = np.tanh(out)
        s[(z + span) * n : (z + span + 1) * n] = out
    o = s[(z_max + span - 1) * n : (z_max + span) * n].copy()
    return o.astype(np.float32), s


def _numpy_backward(s, w, o, target, dim, n, z_max, span):
    """Independent float64 weight gradient of 0.5 x SSE (a short target
    covers vertices 0 .. len-1)."""
    dw = np.zeros_like(w, dtype=np.float64)
    ds = np.zeros_like(s, dtype=np.float64)
    base = (z_max + span - 1) * n
    ds[base : base + target.size] = o[: target.size] - target
    for z in range(z_max - 1, -1, -1):
        inc = ds[(z + span) * n : (z + span + 1) * n].copy()
        if z + 1 < z_max:
            y = s[(z + span) * n : (z + span + 1) * n]
            inc *= 1.0 - y * y
        for axis in range(dim):
            idx = np.arange(n) ^ (1 << axis)
            for k in range(span):
                src = s[(z + k) * n : (z + k + 1) * n]
                off = _tap_offset(z, axis, k, dim, span, n)
                wv = w[off : off + n]
                dw[off : off + n] += inc * src[idx]
                dsrc = ds[(z + k) * n : (z + k + 1) * n]
                dsrc[idx] += inc * wv
        for k in range(span):
            off = _self_offset(z, k, dim, span, n, z_max)
            dw[off] += inc @ s[(z + k) * n : (z + k + 1) * n]
            ds[(z + k) * n : (z + k + 1) * n] += w[off] * inc
    return dw.astype(np.float32)


@pytest.mark.parametrize(
    "dim, z_max, span, width",
    [(4, 3, 2, 16), (5, 5, 4, 32), (5, 7, 6, 10), (4, 2, 2, 1)],
)
def test_forward_backward_match_numpy_reference(dim, z_max, span, width):
    # Independent gather: out[v] += w[z, axis, k, v] * src[v XOR mask],
    # plus g[z, k] * src[v] for the self-tap.
    # width < N is the masked loss (vertices 0 .. width-1).
    net = make_net(dim=dim, z_max=z_max, gather_span=span, seed=11)
    rng = np.random.default_rng(3)
    x = rng.standard_normal(net.N).astype(np.float32)
    t = rng.standard_normal(width).astype(np.float32)
    w = net.weights.astype(np.float64)

    y_ref, s = _numpy_forward(
        x, w, net.dim, net.N, net.z_max, net.gather_span)
    y = net.forward(x)
    np.testing.assert_allclose(y, y_ref, rtol=1e-5, atol=1e-6)

    net.zero_grad()
    net.loss(t)
    net.backward()
    dw_ref = _numpy_backward(
        s, w, y_ref.astype(np.float64), t.astype(np.float64),
        net.dim, net.N, net.z_max, net.gather_span)
    np.testing.assert_allclose(net.grad, dw_ref, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("version", [1, 2])
def test_older_pickles_rejected(version):
    net = make_net(dim=4)
    state = net.__getstate__()
    state["_version"] = version
    fresh = hl.LCN.__new__(hl.LCN)
    with pytest.raises(ValueError, match="Retrain"):
        fresh.__setstate__(state)
