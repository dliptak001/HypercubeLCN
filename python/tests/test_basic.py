"""Basic tests for the hypercube_lcn package.

Small cubes keep every test fast; the goal is contract
coverage, not benchmark scores.
"""

import math
import pickle

import numpy as np
import pytest

import hypercube_lcn as hl


def make_net(**kw):
    """A small LCN: dim 7, 4 depths, span 2, everything else the package
    defaults unless overridden."""
    args = dict(dim=7, z_max=4, gather_span=2)
    args.update(kw)
    return hl.LCN(**args)


def random_weights(net, rng):
    return rng.integers(-32767, 32768, net.num_weights).astype(np.int16)


# ── Construction / validation ──

def test_version():
    assert isinstance(hl.__version__, str) and hl.__version__
    assert hl.__version__ == hl._core.__version__


def test_sizes():
    net = make_net(z_max=3)
    assert net.dim == 7
    assert net.N == 128
    assert net.z_max == 3
    assert net.gather_span == 2
    assert net.num_weights == net.weights.size == 128 * 7 * 2 * 3
    assert net.shared.size == (7 + 1) * 2 * 3
    assert net.weights.dtype == np.int16 and net.shared.dtype == np.float32


def test_default_gather_span():
    # Same default as CoreConfig in Core.h.
    assert hl.LCN(dim=7).gather_span == 3
    assert hl._core._Core(7).gather_span == 3


def test_z_max_zero_resolves_to_dim():
    net = make_net(z_max=0)
    assert net.z_max == 7


def test_dim_bounds():
    with pytest.raises(ValueError):
        hl.LCN(dim=6)
    with pytest.raises(ValueError):
        hl.LCN(dim=25)


def test_dim_accepts_any_integer_type():
    # A NumPy integer is an integer; a float or a bool is not.
    net = hl.LCN(dim=np.int64(7))
    assert net.dim == 7 and net.N == 128
    assert type(pickle.loads(pickle.dumps(net))._ctor["dim"]) is int
    for bad in (7.0, np.float32(7), True, "7", None):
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
        make_net(lr_decay_epochs=-1)
    # NaN must be rejected even under fast-math (bit-level guard)
    with pytest.raises(ValueError):
        make_net(lr=float("nan"))
    with pytest.raises(ValueError):
        make_net(lr_min_frac=float("nan"))
    with pytest.raises(ValueError):
        make_net(lr=float("inf"))


@pytest.mark.parametrize("name", ["beta1", "beta2", "eps"])
def test_adam_settings_are_gone(name):
    with pytest.raises(TypeError):
        make_net(**{name: 0.5})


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
    (7, 2, 7),
    (8, 3, 934791766227647176),
])
def test_starting_weights_are_portable(dim, span, seed):
    # Core draws RngNormal (in Rng.h) for each weight. It stores a neighbor
    # weight as that times 512, rounded, and a self-tap as that times
    # PortableInvSqrt(dim * gather_span). The same steps in Python integers
    # must give the same bits, on every compiler and platform.
    net = hl.LCN(dim=dim, gather_span=span, seed=seed, z_max=2)
    gen = _mt19937_64(seed)
    sd = math.isqrt((1 << 62) // (dim * span)) * 2.0**-31

    def draw():
        total = 0
        for _ in range(6):
            r = next(gen)
            total += (r >> 32) + (r & 0xFFFFFFFF)
        return total - 6 * 0xFFFFFFFF  # RngNormal times 2^32

    want = [(draw() + (1 << 22)) >> 23 for _ in range(net.num_weights)]
    np.testing.assert_array_equal(net.weights, want)
    taps = 2 * dim * span
    selves = [np.float32(draw() * 2.0**-32 * sd) for _ in range(2 * span)]
    np.testing.assert_array_equal(
        net.shared, np.array([np.float32(sd * 64)] * taps + selves))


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
    x = np.linspace(-1, 1, 128, dtype=np.float32)
    y1 = make_net(seed=1).forward(x)
    y2 = make_net(seed=2).forward(x)
    assert not np.array_equal(y1, y2)


def test_forward_wrong_length_throws():
    net = make_net()
    with pytest.raises(ValueError):
        net.forward(np.zeros(net.N + 1, dtype=np.float32))


def test_forward_many_matches_one_at_a_time():
    rng = np.random.default_rng(4)
    net = make_net()
    xs = rng.uniform(-1, 1, (20, net.N)).astype(np.float32)
    ys = net.forward(xs)
    assert ys.shape == xs.shape and ys.dtype == np.float32
    for x, y in zip(xs, ys):
        np.testing.assert_array_equal(net.forward(x), y)
    # one row is still a batch; any other shape of N values is one field
    assert net.forward(xs[:1]).shape == (1, net.N)
    np.testing.assert_array_equal(net.forward(xs[0].reshape(8, 16)), ys[0])
    for bad in (np.zeros((0, net.N)), np.zeros((2, net.N + 1)), np.zeros(0)):
        with pytest.raises(ValueError):
            net.forward(bad)


def test_output_is_unbounded():
    # The last depth writes its raw sum: no tanh confines the output.
    # All-ones weights on a saturating input: every earlier depth writes
    # tanh(large) = 1, so the last depth sums (dim + 1) * gather_span
    # ones, self-tap included.
    net = make_net()
    taps = net.z_max * net.dim * net.gather_span
    shared = np.ones(net.shared.size, dtype=np.float32)
    shared[:taps] = 2.0  # half of this scale is 16384 / 32768
    net.load_weights(np.full(net.num_weights, 16384, dtype=np.int16), shared)
    y = net.forward(100.0 * np.ones(net.N, dtype=np.float32))
    np.testing.assert_allclose(
        y, (net.dim + 1) * net.gather_span, rtol=1e-5)


def test_tanh_last_option_is_gone():
    with pytest.raises(TypeError):
        make_net(tanh_last=False)


# ── Training ──

def test_fit_reduces_loss():
    rng = np.random.default_rng(0)
    net = make_net(lr=1e-2)
    n = net.N
    fields = rng.uniform(-1, 1, (256, n)).astype(np.float32)
    targets = 0.5 * fields[:, np.arange(n) ^ 1]  # a cube neighbor's value

    first = np.sum((net.forward(fields) - targets) ** 2)
    net.fit(fields, targets, epochs=30, batch_size=16)
    last = np.sum((net.forward(fields) - targets) ** 2)
    assert last < first * 0.5


def test_fit_rejects_empty_sample_set():
    net = make_net()
    with pytest.raises(ValueError, match="at least one sample"):
        net.fit(np.zeros((0, net.N), dtype=np.float32),
                np.zeros((0, net.N), dtype=np.float32), epochs=1)


def test_fit_smaller_than_one_batch_trains():
    # Fewer samples than batch_size is one short batch, not an error.
    net = make_net()
    before, shared = net.weights, net.shared
    x, t = np.ones((5, net.N), dtype=np.float32), np.zeros((5, 4), dtype=np.float32)
    # the first step measures, and moves only the shared numbers
    net.fit(x, t, epochs=1, batch_size=32)
    np.testing.assert_array_equal(net.weights, before)
    assert not np.array_equal(net.shared, shared)
    net.fit(x, t, epochs=1, batch_size=32)
    assert not np.array_equal(net.weights, before)


def test_target_shapes():
    # Target width must be 1 .. N, with one target per field.
    net = make_net()
    x = np.zeros((2, net.N), dtype=np.float32)
    assert net.step(x, np.zeros((2, 4))) >= 0.0
    assert net.step(x[0], np.zeros(4)) >= 0.0
    for bad in (np.zeros((2, net.N + 1)), np.zeros((2, 0)), np.zeros((3, 4)),
                np.zeros(8)):
        with pytest.raises(ValueError):
            net.step(x, bad)
        with pytest.raises(ValueError):
            net.gradient(x, bad)
    with pytest.raises(ValueError):
        net.step(np.zeros((2, net.N - 1)), np.zeros((2, 4)))


def test_gradient_sums_over_the_batch_and_changes_nothing():
    rng = np.random.default_rng(7)
    net = make_net()
    before, shared = net.weights, net.shared
    xs = rng.uniform(-1, 1, (4, net.N)).astype(np.float32)
    ts = rng.uniform(-1, 1, (4, net.N)).astype(np.float32)
    loss, *grads = net.gradient(xs, ts)
    assert [g.shape for g in grads] == [before.shape, shared.shape]
    singles = [net.gradient(x, t) for x, t in zip(xs, ts)]
    np.testing.assert_allclose(loss, sum(s[0] for s in singles), rtol=1e-5)
    for part, grad in enumerate(grads, start=1):
        assert np.any(grad != 0.0)
        np.testing.assert_allclose(
            grad, sum(s[part] for s in singles), rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(
        loss, 0.5 * np.sum((net.forward(xs) - ts) ** 2), rtol=1e-5)
    np.testing.assert_array_equal(net.weights, before)
    np.testing.assert_array_equal(net.shared, shared)


def test_step_moves_weights_against_the_gradient():
    # The C++ smoke test checks the size of the steps. Here: the loss is the
    # one gradient() gives, the shared numbers get an Adam step, and from the
    # second step on the weights go down the gradient.
    rng = np.random.default_rng(8)
    net = make_net(lr=0.01)
    xs = rng.uniform(-1, 1, (5, net.N)).astype(np.float32)
    ts = rng.uniform(-1, 1, (5, net.N)).astype(np.float32)
    loss, _, shared_grad = net.gradient(xs, ts)
    before = net.shared
    assert net.step(xs, ts) == loss
    np.testing.assert_allclose(
        net.shared, before - 0.01 * np.sign(shared_grad), atol=3e-6)

    weights = net.weights.astype(np.int64)
    scales = np.repeat(net.shared[: -net.z_max * net.gather_span], net.N)
    loss, grad, _ = net.gradient(xs, ts)
    assert net.step(xs, ts) == loss
    moved = (net.weights - weights) * scales
    assert np.corrcoef(moved, -grad)[0, 1] > 0.5
    # a gradient of zero moves nothing: the taps that read before the input
    assert np.all(moved[grad == 0.0] == 0) and np.any(grad == 0.0)


def test_tiny_gradient_keeps_weights_finite():
    # Gradients this small square to numbers too small to be normal floats.
    # The step must still leave every number finite, and it has nothing to
    # move a neighbor weight by.
    net = make_net()
    before = net.weights
    net.load_weights(before, net.shared * np.float32(1e-20))
    net.step(np.ones(net.N), np.zeros(net.N))
    assert np.all(np.isfinite(net.shared))
    np.testing.assert_array_equal(net.weights, before)


def test_threads_do_not_change_the_result():
    rng = np.random.default_rng(9)
    xs = rng.uniform(-1, 1, (12, 1024)).astype(np.float32)
    ts = rng.uniform(-1, 1, (12, 1024)).astype(np.float32)
    nets = [make_net(dim=10, z_max=3, threads=t) for t in (1, 3)]
    assert [net.threads for net in nets] == [1, 3]
    for net in nets:
        net.fit(xs, ts, epochs=3, batch_size=5)
    np.testing.assert_array_equal(nets[0].weights, nets[1].weights)
    np.testing.assert_array_equal(nets[0].shared, nets[1].shared)
    np.testing.assert_array_equal(nets[0].forward(xs), nets[1].forward(xs))


def test_thread_limits():
    assert make_net().threads == 1
    assert make_net(dim=8, z_max=2, threads=4).threads == 1
    assert make_net(dim=9, z_max=2, threads=64).threads == 4
    assert make_net(dim=9, z_max=2, threads=0).threads >= 1


@pytest.mark.parametrize("name", [
    "zero_grad", "loss", "backward", "adam", "accumulate_grad", "grad"])
def test_per_sample_calls_are_gone(name):
    assert not hasattr(make_net(), name)


def test_restore_best():
    rng = np.random.default_rng(1)
    net = make_net(restore_best=True)
    w0, s0 = net.weights, net.shared
    net.observe(1.0, 0)
    assert net.has_best and net.best_epoch == 0
    # worsen the weights, then a worse metric must NOT snapshot
    net.load_weights(random_weights(net, rng), 2 * s0)
    net.observe(2.0, 1)
    assert net.best_epoch == 0
    net.restore_best()
    np.testing.assert_array_equal(net.weights, w0)
    np.testing.assert_array_equal(net.shared, s0)


def test_reset_clears_optimizer():
    net = make_net(restore_best=True)
    net.observe(1.0, 3)
    assert net.has_best
    net.reset()
    assert not net.has_best
    assert net.best_epoch == -1
    assert net.best_metric == float("inf")


def test_no_best_before_any_observe():
    net = make_net(restore_best=True)
    assert not net.has_best
    assert net.best_epoch == -1
    assert net.best_metric == float("inf")


def test_observe_ignores_non_finite_metrics():
    net = make_net(restore_best=True)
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
    net = make_net()
    w = random_weights(net, np.random.default_rng(6))
    shared = np.arange(net.shared.size, dtype=np.float32)
    net.load_weights(w, shared)
    np.testing.assert_array_equal(net.weights, w)
    np.testing.assert_array_equal(net.shared, shared)
    for bad in ((w[:-1], shared), (w, shared[:-1])):
        with pytest.raises(ValueError):
            net.load_weights(*bad)
    # plain numbers would lose everything below 1 if they were taken as int16
    with pytest.raises(TypeError, match="int16"):
        net.load_weights(w.astype(np.float32), shared)
    np.testing.assert_array_equal(net.weights, w)
    np.testing.assert_array_equal(net.shared, shared)


def test_pickle_roundtrip(tmp_path):
    rng = np.random.default_rng(2)
    net = make_net(z_max=3, gather_span=3, seed=99)
    x = rng.uniform(-1, 1, (4, net.N)).astype(np.float32)
    for _ in range(3):
        net.step(x, -x)
    y_before = net.forward(x)

    path = tmp_path / "model.pkl"
    net.save(path)
    loaded = hl.LCN.load(path)

    assert loaded.dim == 7 and loaded.z_max == 3 and loaded.gather_span == 3
    assert loaded.seed == 99
    np.testing.assert_array_equal(loaded.weights, net.weights)
    np.testing.assert_array_equal(loaded.shared, net.shared)
    np.testing.assert_array_equal(loaded.forward(x), y_before)
    # two bytes for each weight, and little else
    assert path.stat().st_size < 2 * net.num_weights + 4 * net.shared.size + 2000


def test_load_with_another_thread_count(tmp_path):
    rng = np.random.default_rng(5)
    net = make_net(dim=10, z_max=3, threads=3)
    net.load_weights(random_weights(net, rng), net.shared * 0.1)
    x = rng.uniform(-1, 1, (3, net.N)).astype(np.float32)
    path = tmp_path / "model.pkl"
    net.save(path)
    assert hl.LCN.load(path).threads == 3
    loaded = hl.LCN.load(path, threads=1)
    assert loaded.threads == 1
    np.testing.assert_array_equal(loaded.weights, net.weights)
    np.testing.assert_array_equal(loaded.shared, net.shared)
    np.testing.assert_array_equal(loaded.forward(x), net.forward(x))
    # the new number is the one a later save keeps
    loaded.save(path)
    assert hl.LCN.load(path).threads == 1


def test_repr():
    r = repr(make_net())
    assert "LCN(dim=7" in r


# ── Layout identity (depth, axis, tap, vertex; then depth, tap) ──

def _tap_offset(z, axis, k, dim, span, n):
    """Start of the n-weight table for (depth z, axis, tap k)."""
    return ((z * dim + axis) * span + k) * n


def _plain_weights(net):
    """All weights as float64: the neighbor weights with their scales
    applied, then the self-tap numbers."""
    taps = net.z_max * net.dim * net.gather_span
    shared = net.shared.astype(np.float64)
    w = shared[:taps, None] * net.weights.reshape(taps, net.N) / 32768
    return np.concatenate([w.ravel(), shared[taps:]])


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
    [(7, 3, 2, 128), (8, 5, 4, 256), (7, 7, 6, 10), (7, 2, 2, 1)],
)
def test_forward_backward_match_numpy_reference(dim, z_max, span, width):
    # Independent gather: out[v] += w[z, axis, k, v] * src[v XOR mask],
    # plus g[z, k] * src[v] for the self-tap.
    # width < N is the masked loss (vertices 0 .. width-1).
    net = make_net(dim=dim, z_max=z_max, gather_span=span, seed=11)
    rng = np.random.default_rng(3)
    # other scales than the starting one, some of them negative
    net.load_weights(net.weights,
                     net.shared * rng.uniform(-1.5, 1.5, net.shared.size))
    x = rng.uniform(-1, 1, net.N).astype(np.float32)
    t = rng.uniform(-1, 1, width).astype(np.float32)
    w = _plain_weights(net)

    y_ref, s = _numpy_forward(
        x, w, net.dim, net.N, net.z_max, net.gather_span)
    y = net.forward(x)
    np.testing.assert_allclose(y, y_ref, rtol=1e-5, atol=1e-6)

    _, grad, shared_grad = net.gradient(x, t)
    dw_ref = _numpy_backward(
        s, w, y_ref.astype(np.float64), t.astype(np.float64),
        net.dim, net.N, net.z_max, net.gather_span)
    count, taps = net.num_weights, net.num_weights // net.N
    top = 1e-6 * np.max(np.abs(dw_ref))
    np.testing.assert_allclose(grad, dw_ref[:count], rtol=1e-4, atol=top)
    # a scale's gradient: its weights' gradients times what they would be at
    # scale 1, added up
    scale_ref = np.sum(dw_ref[:count].reshape(taps, net.N)
                       * (net.weights.reshape(taps, net.N) / 32768), axis=1)
    np.testing.assert_allclose(
        shared_grad, np.concatenate([scale_ref, dw_ref[count:]]),
        rtol=1e-4, atol=top)


@pytest.mark.parametrize("version", [1, 3, 4])
def test_older_pickles_rejected(version):
    state = make_net().__getstate__()
    state["_version"] = version
    fresh = hl.LCN.__new__(hl.LCN)
    with pytest.raises(ValueError, match="Retrain"):
        fresh.__setstate__(state)
