"""Basic tests for the hypercube_lcn package.

Small cubes (dim 4-5) keep every test fast; the goal is contract
coverage, not benchmark scores.
"""

import numpy as np
import pytest

import hypercube_lcn as hl


def make_net(**kw):
    """A small LCN: dim 4, span 2, everything else the package defaults
    (embed='axis_gray') unless overridden."""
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
    assert net.num_weights == 32 * 5 * 2 * 3


def test_z_max_zero_resolves_to_dim():
    net = make_net(dim=4, z_max=0)
    assert net.z_max == 4


def test_dim_bounds():
    with pytest.raises(ValueError):
        hl.LCN(dim=3)
    with pytest.raises(ValueError):
        hl.LCN(dim=25)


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


def test_tanh_last_bounds_output():
    x = 100.0 * np.ones(16, dtype=np.float32)
    y = make_net(tanh_last=True).forward(x)
    assert np.all(np.abs(y) <= 1.0)


# ── Embedding ──

def _gray_decode(g):
    # 1D axis-gray inverse: vertex v holds grid index gray_decode(v).
    g = int(g)
    g ^= g >> 1
    g ^= g >> 2
    g ^= g >> 4
    g ^= g >> 8
    g ^= g >> 16
    return g


def test_default_embed_is_axis_gray():
    net = make_net(dim=4)
    assert net.embed == "axis_gray"
    assert net.shape == (net.N,)


def test_axis_gray_differs_from_none():
    x = np.arange(16, dtype=np.float32)
    y_none = make_net(seed=1, embed="none").forward(x)
    y_gray = make_net(seed=1, embed="axis_gray").forward(x)
    assert not np.array_equal(y_none, y_gray)


def test_grid_index_of_vertex_is_the_gray_map():
    net = make_net(dim=4, embed="axis_gray")
    expect = np.array([_gray_decode(v) for v in range(net.N)])
    np.testing.assert_array_equal(net.grid_index_of_vertex, expect)
    np.testing.assert_array_equal(
        make_net(dim=4, embed="none").grid_index_of_vertex, np.arange(16))
    # shape (2, 8): row 0 is the bit-3 = 0 subcube, Gray-ordered.
    two = make_net(dim=4, shape=(2, 8)).grid_index_of_vertex
    np.testing.assert_array_equal(two[:8], expect[:8])
    np.testing.assert_array_equal(two[8:], 8 + expect[:8])


def test_forward_is_grid_order():
    # Same weights, same vertex-order compute: the axis_gray output in
    # grid order equals the none output on the pre-embedded input,
    # mapped back through the table.
    rng = np.random.default_rng(5)
    gray = make_net(dim=4, embed="axis_gray", seed=8)
    none = make_net(dim=4, embed="none", seed=8)
    x = rng.standard_normal(16).astype(np.float32)
    idx = gray.grid_index_of_vertex
    y_vertex = none.forward(x[idx])          # x placed by hand
    expect = np.empty(16, dtype=np.float32)
    expect[idx] = y_vertex
    np.testing.assert_array_equal(gray.forward(x), expect)


def test_axis_gray_loss_is_grid_order():
    net = make_net(dim=4, embed="axis_gray", seed=3)
    rng = np.random.default_rng(0)
    x = rng.standard_normal(net.N).astype(np.float32)
    t = rng.standard_normal(net.N).astype(np.float32)
    y = net.forward(x)
    got = net.loss(t)
    expect = 0.5 * float(np.sum((y.astype(np.float64) - t) ** 2))
    assert got == pytest.approx(expect, rel=1e-5, abs=1e-6)


def test_short_target_masks_grid_prefix_under_embedding():
    net = make_net(dim=4, shape=(2, 8), embed="axis_gray", seed=4)
    rng = np.random.default_rng(1)
    x = rng.standard_normal(net.N).astype(np.float32)
    t = rng.standard_normal(8).astype(np.float32)
    y = net.forward(x)
    got = net.loss(t)
    expect = 0.5 * float(np.sum((y[:8].astype(np.float64) - t) ** 2))
    assert got == pytest.approx(expect, rel=1e-5, abs=1e-6)
    fields = rng.standard_normal((2, net.N)).astype(np.float32)
    net.fit(fields, rng.standard_normal((2, 8)).astype(np.float32),
            epochs=1, batch_size=2)


def test_grid_shaped_arrays():
    net = make_net(dim=4, shape=(4, 4), seed=6)
    rng = np.random.default_rng(2)
    img = rng.standard_normal((4, 4)).astype(np.float32)
    np.testing.assert_array_equal(net.forward(img), net.forward(img.ravel()))
    with pytest.raises(ValueError, match="shaped"):
        net.forward(np.zeros((2, 8), dtype=np.float32))
    net.forward(img)
    assert net.loss(img) == pytest.approx(net.loss(img.ravel()))
    fields = rng.standard_normal((4, 4, 4)).astype(np.float32)
    net.fit(fields, fields, epochs=1, batch_size=2)
    with pytest.raises(ValueError, match="fields"):
        net.fit(np.zeros((4, 2, 8), np.float32), np.zeros((4, 16), np.float32),
                epochs=1)


def test_shape_axes_must_be_positive_integers():
    with pytest.raises(ValueError, match="integers"):
        make_net(dim=4, shape=(4.7, 4))
    with pytest.raises(ValueError, match="positive"):
        make_net(dim=4, shape=(-4, -4))
    assert make_net(dim=4, shape=(np.int64(4), np.int32(4))).shape == (4, 4)


def test_shape_must_cover_n():
    with pytest.raises(ValueError):
        make_net(dim=4, shape=(8, 4))
    with pytest.raises(ValueError):
        make_net(dim=4, shape=(8, 2), embed="hilbert_gray")
    with pytest.raises(ValueError, match="embed"):
        make_net(embed="gray")
    net = make_net(dim=4, shape=(4, 4), embed="hilbert_gray")
    assert net.shape == (4, 4)
    assert net.embed == "hilbert_gray"


def test_pickle_restores_embed(tmp_path):
    rng = np.random.default_rng(2)
    net = make_net(dim=4, shape=(4, 4), embed="axis_gray", seed=99)
    net.weights = rng.standard_normal(net.num_weights).astype(np.float32)
    x = rng.standard_normal(net.N).astype(np.float32)
    y_before = net.forward(x)

    path = tmp_path / "embed.pkl"
    net.save(path)
    loaded = hl.LCN.load(path)

    assert loaded.shape == (4, 4)
    assert loaded.embed == "axis_gray"
    np.testing.assert_array_equal(loaded.forward(x), y_before)


def test_v2_pickle_without_embed_keys_is_none():
    net = make_net(dim=4, seed=5)
    state = net.__getstate__()
    assert state["_version"] == 3
    state["_version"] = 2
    state["ctor"].pop("shape")
    state["ctor"].pop("embed")
    fresh = hl.LCN.__new__(hl.LCN)
    fresh.__setstate__(state)
    assert fresh.embed == "none"
    assert fresh.shape == (net.N,)
    np.testing.assert_array_equal(fresh.weights, net.weights)


def test_v3_pickle_requires_embed_keys():
    state = make_net(dim=4).__getstate__()
    state["ctor"].pop("embed")
    with pytest.raises(ValueError, match="embed"):
        hl.LCN.__new__(hl.LCN).__setstate__(state)


# ── Training ──

def test_fit_reduces_loss():
    rng = np.random.default_rng(0)
    net = make_net(dim=4, tanh_last=False, lr=1e-2)
    n = net.N
    fields = rng.standard_normal((64, n)).astype(np.float32)
    # Each grid cell's target is half its predecessor's input: under the
    # default axis_gray, grid neighbors are cube neighbors, so this is a
    # local map (except at the wraparound).
    targets = np.roll(fields, 1, axis=1) * 0.5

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
    net = make_net(dim=5, z_max=3, gather_span=3, tanh_last=False, seed=99)
    net.weights = rng.standard_normal(net.num_weights).astype(np.float32)
    x = rng.standard_normal(net.N).astype(np.float32)
    y_before = net.forward(x)

    path = tmp_path / "model.pkl"
    net.save(path)
    loaded = hl.LCN.load(path)

    assert loaded.dim == 5 and loaded.z_max == 3 and loaded.gather_span == 3
    assert loaded.tanh_last is False and loaded.seed == 99
    np.testing.assert_array_equal(loaded.forward(x), y_before)


def test_repr():
    r = repr(make_net(dim=4))
    assert "LCN(dim=4" in r


# ── Layout identity (depth, axis, tap, vertex) ──

def _tap_offset(z, axis, k, dim, span, n):
    """Start of the n-weight table for (depth z, axis, tap k)."""
    return ((z * dim + axis) * span + k) * n


def _numpy_forward(x, w, dim, n, z_max, span, tanh_last):
    """Independent float64 forward pass in vertex order (no embedding).
    Returns the output and the whole history stack."""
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
        last = z + 1 == z_max
        if not (last and not tanh_last):
            out = np.tanh(out)
        s[(z + span) * n : (z + span + 1) * n] = out
    o = s[(z_max + span - 1) * n : (z_max + span) * n].copy()
    return o.astype(np.float32), s


def _numpy_backward(s, w, o, target, dim, n, z_max, span, tanh_last):
    """Independent float64 weight gradient of 0.5 x SSE for a vertex-order
    target (a short target covers vertices 0 .. len-1)."""
    dw = np.zeros_like(w, dtype=np.float64)
    ds = np.zeros_like(s, dtype=np.float64)
    base = (z_max + span - 1) * n
    ds[base : base + target.size] = o[: target.size] - target
    for z in range(z_max - 1, -1, -1):
        inc = ds[(z + span) * n : (z + span + 1) * n].copy()
        last = z + 1 == z_max
        if not (last and not tanh_last):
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
    return dw.astype(np.float32)


@pytest.mark.parametrize("tanh_last", [False, True])
def test_forward_backward_match_numpy_reference(tanh_last):
    # Independent gather: out[v] += w[z, axis, k, v] * src[v XOR mask].
    # The reference works in vertex order, so no embedding.
    net = make_net(dim=4, z_max=3, gather_span=2, tanh_last=tanh_last, seed=11,
                   embed="none")
    rng = np.random.default_rng(3)
    x = rng.standard_normal(net.N).astype(np.float32)
    t = rng.standard_normal(net.N).astype(np.float32)
    w = net.weights.astype(np.float64)

    y_ref, s = _numpy_forward(
        x, w, net.dim, net.N, net.z_max, net.gather_span, tanh_last)
    y = net.forward(x)
    np.testing.assert_allclose(y, y_ref, rtol=1e-5, atol=1e-6)

    net.zero_grad()
    net.loss(t)
    net.backward()
    dw_ref = _numpy_backward(
        s, w, y_ref.astype(np.float64), t.astype(np.float64),
        net.dim, net.N, net.z_max, net.gather_span, tanh_last)
    np.testing.assert_allclose(net.grad, dw_ref, rtol=1e-5, atol=1e-6)


def test_pickle_v1_rejected():
    net = make_net(dim=4)
    state = net.__getstate__()
    state["_version"] = 1
    fresh = hl.LCN.__new__(hl.LCN)
    with pytest.raises(ValueError, match="layout"):
        fresh.__setstate__(state)
