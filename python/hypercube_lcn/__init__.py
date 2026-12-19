"""HypercubeLCN: a locally connected network on a Boolean hypercube.

A deep feedforward network whose connectivity is the cube's own edges and
whose weights are all trained: every vertex owns a private weight table at
every depth, neighbors are one bit-flip away, and a lookback window keeps
the input visible to the early depths.

Quick start::

    import numpy as np
    import hypercube_lcn as hl

    # fields: (num_samples, N) float32, targets: (num_samples, N) float32,
    # both in the same row-major grid order
    net = hl.LCN(dim=11, gather_span=4, tanh_last=False,
                 lr=5e-3, lr_min_frac=0.05, restore_best=True)
    net.fit(fields_train, targets_train, epochs=30, batch_size=48)
    baseline = net.forward(fields_test[0])   # (N,), same grid order

The network computes on cube vertices; ``embed`` (default ``'axis_gray'``)
decides where each grid cell sits. Inputs, targets, and outputs stay in
grid order throughout.
"""

from __future__ import annotations

import operator
import pathlib
import pickle

import numpy as np

from ._core import EmbeddingMode as _EmbeddingMode
from ._core import _Core, _Training
from ._version import __version__

__all__ = ["LCN", "__version__"]

# Valid hypercube dimensions (matches the C++ Core constructor [4, 24] check).
_DIM_MIN = 4
_DIM_MAX = 24


def _to_float32(arr):
    """Ensure array is C-contiguous float32."""
    return np.ascontiguousarray(arr, dtype=np.float32)


_EMBED_TO_CPP = {
    "none": _EmbeddingMode.none,
    "axis_gray": _EmbeddingMode.axis_gray,
    "hilbert_gray": _EmbeddingMode.hilbert_gray,
}
_EMBED_FROM_CPP = {mode: name for name, mode in _EMBED_TO_CPP.items()}


def _embed_mode(embed: str):
    try:
        return _EMBED_TO_CPP[embed]
    except KeyError:
        raise ValueError(
            "embed must be 'none', 'axis_gray', or 'hilbert_gray', "
            f"got {embed!r}"
        ) from None


def _normalize_shape(shape):
    """None, or a tuple of positive integer axis sizes.

    A string is not a shape, and a float axis is rejected rather than
    truncated. Power-of-two and product checks happen in C++.
    """
    if shape is None:
        return None
    if isinstance(shape, (str, bytes)) or not hasattr(shape, "__iter__"):
        raise ValueError(
            f"shape must be a sequence of axis sizes, got {shape!r}"
        )
    try:
        axes = tuple(operator.index(a) for a in shape)
    except TypeError as exc:
        raise ValueError(
            f"shape axes must be integers, got {shape!r}"
        ) from exc
    if any(a < 1 for a in axes):
        raise ValueError(f"shape axes must be positive, got {shape!r}")
    if len(axes) == 0:
        return None
    return axes


class LCN:
    """A trainable locally connected network on a hypercube.

    N = 2^dim is the field length: input, every intermediate field, and
    output all live on the same N vertices. Each sample is a row-major
    grid: a flat length-N array, or an array shaped exactly ``shape``.
    ``shape`` is the axis sizes of that grid (unset means one axis of
    length N). ``embed`` decides where each grid cell sits on the cube;
    it is internal. Inputs, targets, and :meth:`forward` outputs are all
    in grid order. :attr:`grid_index_of_vertex` gives the placement for
    anyone who wants the vertex view. A full-length target covers the
    whole grid; a shorter target covers grid indices ``0 .. width-1``
    only, and the vertices holding the rest are free hidden units.

    Typical lifecycle: construct, :meth:`fit`, :meth:`forward`, or drive a
    custom loop with :meth:`zero_grad` / :meth:`loss` / :meth:`backward` /
    :meth:`adam`.

    Parameters
    ----------
    dim : int
        Hypercube dimension (4-24). N = 2^dim field length.
    seed : int
        Weight-init seed. Each weight is normal with standard deviation
        1 / sqrt(dim * gather_span).
    z_max : int
        Depth count; 0 (default) = use ``dim``, else must be >= 2.
    gather_span : int
        Lookback window width in fields, 2-6. Default: 2.
    tanh_last : bool
        If True the last depth applies tanh, confining the output to
        (-1, 1). Default False: the raw accumulator — what squared-error
        training wants, even against ±1 targets.
    shape : sequence of int or None
        Row-major axis sizes. The product is N, and each axis is a power
        of two >= 2. None (default) is one axis of length N.
        ``hilbert_gray`` also requires every axis to have the same size.
    embed : str
        ``'axis_gray'`` (default), ``'none'``, or ``'hilbert_gray'``.
        ``'axis_gray'`` puts grid neighbors on cube neighbors; ``'none'``
        is for a field already in vertex order.
    lr : float
        Adam step size; cosine peak. Default: 5e-3.
    lr_min_frac : float
        Cosine floor as a fraction of ``lr``, in [0, 1]; 1 = constant lr.
    lr_decay_epochs : int
        Cosine horizon in epochs; 0 = the ``num_epochs`` passed to
        :meth:`set_epoch` (``fit`` passes its ``epochs``).
    restore_best : bool
        Snapshot the weights on each new low metric passed to
        :meth:`observe` and restore the best with :meth:`restore_best`.
        :meth:`fit` observes its mean training loss. Default: False.
    beta1, beta2, eps : float
        Adam moments and denominator floor.

    Notes
    -----
    This class is **not thread-safe** for concurrent calls from multiple
    host threads.

    The per-batch training cycle (what :meth:`fit` runs for you) is::

        net.zero_grad()
        for x, y in batch:
            net.forward(x)
            net.loss(y)
            net.backward()
        net.adam()

    The gradient is a **sum** over the batch (not a mean). Adam divides
    each step by the gradient's own running magnitude, so the batch-size
    factor largely cancels out of the step length.
    """

    def __init__(
        self,
        dim: int,
        *,
        seed: int = 934791766227647176,
        z_max: int = 0,
        gather_span: int = 2,
        tanh_last: bool = False,
        shape: tuple[int, ...] | None = None,
        embed: str = "axis_gray",
        lr: float = 5e-3,
        lr_min_frac: float = 1.0,
        lr_decay_epochs: int = 0,
        restore_best: bool = False,
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-8,
    ):
        if not isinstance(dim, int) or not (_DIM_MIN <= dim <= _DIM_MAX):
            raise ValueError(
                f"dim must be an integer in [{_DIM_MIN}, {_DIM_MAX}], got {dim!r}"
            )
        axes = _normalize_shape(shape)
        mode = _embed_mode(embed)
        self._ctor = {
            "dim": dim,
            "seed": seed,
            "z_max": z_max,
            "gather_span": gather_span,
            "tanh_last": tanh_last,
            "shape": axes,
            "embed": embed,
            "lr": lr,
            "lr_min_frac": lr_min_frac,
            "lr_decay_epochs": lr_decay_epochs,
            "restore_best": restore_best,
            "beta1": beta1,
            "beta2": beta2,
            "eps": eps,
        }
        self._core = _Core(
            dim=dim, seed=seed, z_max=z_max,
            gather_span=gather_span, tanh_last=tanh_last,
            shape=axes, embed=mode,
        )
        self._train = _Training(
            self._core, lr=lr, lr_min_frac=lr_min_frac,
            lr_decay_epochs=lr_decay_epochs, restore_best=restore_best,
            beta1=beta1, beta2=beta2, eps=eps,
        )

    # ── Inference ──

    def forward(self, x: np.ndarray) -> np.ndarray:
        """Run the forward pass on one field and return the output field.

        Parameters
        ----------
        x : ndarray
            Row-major grid: flat length N, or shaped exactly ``shape``.
            Converted to float32.

        Returns
        -------
        ndarray
            Flat length-N float32 output in grid order (a copy), the same
            order as ``x`` and the targets.
        """
        self._core.forward(self._flat_grid(x, "x"))
        return self._core.output_grid()

    # ── Training (one-shot) ──

    def fit(
        self,
        fields: np.ndarray,
        targets: np.ndarray,
        *,
        epochs: int,
        batch_size: int = 32,
        shuffle_seed: int = 1,
        verbose: bool = False,
    ) -> "LCN":
        """Train on a sample set with the standard batch cycle.

        Runs ``epochs`` passes: shuffle, then per batch zero_grad /
        forward / loss / backward per sample / adam. With ``restore_best``
        each epoch's mean training loss is observed and the best weights
        are restored at the end; that is the training loss, so for model
        selection on held-out data drive :meth:`observe` yourself. Calling
        fit again continues from the current weights and Adam state, with
        the schedule and shuffle restarted (use :meth:`reset` first for a
        fresh optimizer).

        Parameters
        ----------
        fields : ndarray
            Shape ``(count, N)`` or ``(count, *shape)``, row-major grids.
        targets : ndarray
            Shape ``(count, width)`` with width <= N, or
            ``(count, *shape)``. A full grid is in the same order as
            ``fields``. A smaller width constrains grid indices
            ``0 .. width-1`` only.
        epochs : int
            Number of passes over the set.
        batch_size : int
            Samples per Adam step. A short tail that cannot fill a batch
            is dropped each epoch (every step sees ``batch_size`` samples).
        shuffle_seed : int
            Seed for the per-epoch shuffle.
        verbose : bool
            Print one ``epoch=E/EPOCHS train_loss=L`` line per epoch, where
            L is the mean over samples of 0.5 x SSE.

        Returns
        -------
        LCN
            Self, for method chaining.
        """
        fields = _to_float32(fields)
        targets = _to_float32(targets)
        n = self.N
        grid = self.shape
        if fields.ndim >= 2 and fields.shape[1:] == grid:
            fields = fields.reshape(fields.shape[0], n)
        if targets.ndim >= 2 and targets.shape[1:] == grid:
            targets = targets.reshape(targets.shape[0], n)
        if fields.ndim != 2 or fields.shape[1] != n:
            raise ValueError(
                f"fields must be shape (count, {n}) or (count, *{grid}), "
                f"got {fields.shape}"
            )
        if targets.ndim != 2 or targets.shape[0] != fields.shape[0]:
            raise ValueError(
                f"targets must be shape ({fields.shape[0]}, width<= {n}), "
                f"got {targets.shape}"
            )
        if not (1 <= targets.shape[1] <= n):
            raise ValueError(
                f"target width must be in [1, {n}], got {targets.shape[1]}"
            )
        if epochs < 1:
            raise ValueError(f"epochs must be >= 1, got {epochs}")
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")

        count = fields.shape[0]
        n_use = count - (count % batch_size)
        if n_use == 0:
            n_use = count
        rng = np.random.default_rng(shuffle_seed)

        for epoch in range(epochs):
            self._train.set_epoch(epoch, epochs)
            order = rng.permutation(count)
            loss_sum = 0.0
            for start in range(0, n_use, batch_size):
                self._train.zero_grad()
                for i in order[start:start + batch_size]:
                    self._core.forward(fields[i])
                    loss_sum += self._train.loss(targets[i])
                    self._train.backward()
                self._train.adam()
            mean_loss = loss_sum / n_use
            if verbose:
                print(f"epoch={epoch}/{epochs} train_loss={mean_loss:.6f}")
            self._train.observe(mean_loss, epoch)
        self._train.restore_best()
        return self

    # ── Training (custom loop) ──

    def zero_grad(self) -> None:
        """Clear the accumulated gradient. Call at the start of each batch."""
        self._train.zero_grad()

    def loss(self, target: np.ndarray) -> float:
        """0.5 x SSE against the most recent :meth:`forward`, seeding the
        gradient for :meth:`backward`.

        ``target`` is in grid order: a full grid (flat length N or shaped
        ``shape``), or a flat prefix that covers grid indices
        ``0 .. len-1`` only, leaving the vertices holding the rest of the
        grid unconstrained.
        """
        return float(self._train.loss(self._flat_grid(target, "target")))

    def backward(self) -> None:
        """Backprop the most recent :meth:`loss`, accumulating (summing)
        into the gradient. Call once per sample.

        Consumes the loss: another backward needs another :meth:`loss`
        first. Raises ``ValueError`` if no loss has been taken against the
        most recent :meth:`forward`."""
        self._train.backward()

    def adam(self) -> None:
        """One Adam step on the accumulated gradient, at the current
        :attr:`lr`. Does not clear the gradient (call :meth:`zero_grad`),
        and invalidates any loss not yet consumed by :meth:`backward`."""
        self._train.adam()

    def accumulate_grad(self, g: np.ndarray) -> None:
        """Add an externally accumulated gradient into this network's
        gradient, elementwise.

        The data-parallel merge: worker networks (built with this
        network's constructor knobs and loaded with its weights) build
        private gradients with
        :meth:`zero_grad` / :meth:`loss` / :meth:`backward`, then one
        master accumulates each worker's :attr:`grad` and takes the
        single :meth:`adam` step. Same layout and length as
        :attr:`weights`.
        """
        g = _to_float32(np.ravel(g))
        if g.size != self.num_weights:
            raise ValueError(
                f"grad length ({g.size}) must equal num_weights "
                f"({self.num_weights})"
            )
        self._train.accumulate_grad(g)

    def set_epoch(self, epoch: int, num_epochs: int = 0) -> None:
        """Set :attr:`lr` for this epoch from the cosine schedule, which
        runs from ``lr`` down to ``lr * lr_min_frac``. The horizon is
        ``lr_decay_epochs`` when > 0, else ``num_epochs``; a horizon of
        0 or 1 keeps ``lr``. Call once at the start of each epoch."""
        self._train.set_epoch(epoch, num_epochs)

    def observe(self, metric: float, epoch: int) -> None:
        """Report an epoch's metric (lower is better). On a strict new low,
        snapshot the weights; ties keep the earlier epoch and non-finite
        metrics are ignored. No-op unless ``restore_best`` is on."""
        self._train.observe(float(metric), int(epoch))

    def restore_best(self) -> None:
        """Write the best-metric snapshot back into the network. No-op if
        ``restore_best`` is off or nothing was snapshotted. Adam state is
        not rewound."""
        self._train.restore_best()

    def reset(self) -> None:
        """Forget the optimizer run: the accumulated gradient, Adam moments
        and step count, the learning rate (back to ``lr``), and the best
        snapshot. Weights are untouched."""
        self._train.reset()

    # ── Weights / gradient ──

    @property
    def weights(self) -> np.ndarray:
        """Copy of all trainable weights: depth, axis, tap, vertex.
        Length N * dim * gather_span * z_max. Vertex is the fastest index.

        Settable with an array of exactly that length. Setting invalidates
        any loss not yet consumed by :meth:`backward`."""
        return self._core.weights()

    @weights.setter
    def weights(self, w: np.ndarray) -> None:
        w = _to_float32(np.ravel(w))
        if w.size != self.num_weights:
            raise ValueError(
                f"weights length ({w.size}) must equal num_weights "
                f"({self.num_weights})"
            )
        self._core.load_weights(w)

    @property
    def grad(self) -> np.ndarray:
        """Copy of the accumulated gradient, same layout as :attr:`weights`."""
        return self._train.grad()

    # ── Properties ──

    @property
    def dim(self) -> int:
        """Hypercube dimension."""
        return int(self._core.dim)

    @property
    def N(self) -> int:
        """Field length: 2^dim."""
        return int(self._core.N)

    @property
    def seed(self) -> int:
        """Weight-init seed."""
        return int(self._core.seed)

    @property
    def z_max(self) -> int:
        """Resolved depth count (0 in the constructor becomes dim)."""
        return int(self._core.z_max)

    @property
    def gather_span(self) -> int:
        """Lookback window width in fields."""
        return int(self._core.gather_span)

    @property
    def tanh_last(self) -> bool:
        """Whether the last depth applies tanh."""
        return bool(self._core.tanh_last)

    @property
    def shape(self) -> tuple[int, ...]:
        """Resolved grid axes. An unset constructor shape is one axis of length N."""
        return tuple(int(a) for a in self._core.shape)

    @property
    def embed(self) -> str:
        """``'none'``, ``'axis_gray'``, or ``'hilbert_gray'``."""
        return _EMBED_FROM_CPP[self._core.embed]

    @property
    def grid_index_of_vertex(self) -> np.ndarray:
        """Length-N int64 array: entry v is the grid index the embedding
        placed on vertex v (the identity for ``'none'``). The vertex-order
        view of a grid-order output ``y`` is ``y[net.grid_index_of_vertex]``."""
        return self._core.grid_index_of_vertex()

    @property
    def num_weights(self) -> int:
        """Total trainable weights: N * dim * gather_span * z_max."""
        return int(self._core.num_weights)

    @property
    def lr(self) -> float:
        """Learning rate currently in effect (after set_epoch)."""
        return float(self._train.lr)

    @property
    def has_best(self) -> bool:
        """True once observe() has snapshotted a best."""
        return bool(self._train.has_best)

    @property
    def best_epoch(self) -> int:
        """Epoch of the best snapshot; -1 if none."""
        return int(self._train.best_epoch)

    @property
    def best_metric(self) -> float:
        """Metric of the best snapshot; inf if none."""
        return float(self._train.best_metric)

    def _flat_grid(self, a, what: str) -> np.ndarray:
        """Flatten a grid-order array: flat stays flat, and a multi-axis
        array must be shaped exactly ``shape`` (so a transposed image is
        an error, not a silent reorder)."""
        a = np.asarray(a)
        if a.ndim > 1 and a.shape != self.shape:
            raise ValueError(
                f"{what} must be flat or shaped {self.shape}, got {a.shape}"
            )
        return _to_float32(np.ravel(a))

    def __repr__(self) -> str:
        return (
            f"LCN(dim={self.dim}, N={self.N}, shape={self.shape}, "
            f"embed={self.embed}, z_max={self.z_max}, "
            f"gather_span={self.gather_span}, tanh_last={self.tanh_last}, "
            f"weights={self.num_weights})"
        )

    # ── Persistence ──

    # 3: shape and embed always in ctor. 2: may lack them (vertex order).
    _PERSISTENCE_VERSION = 3

    def __getstate__(self) -> dict:
        """Serialize constructor config + weights.

        Optimizer state (Adam moments, best snapshot) is **not** saved.
        """
        return {
            "_version": self._PERSISTENCE_VERSION,
            "ctor": dict(self._ctor),
            "weights": self._core.weights(),
        }

    def __setstate__(self, state: dict) -> None:
        version = state.get("_version", 0)
        if version > self._PERSISTENCE_VERSION:
            raise ValueError(
                f"Model was saved with persistence version {version}, "
                f"but this version only supports up to "
                f"{self._PERSISTENCE_VERSION}. Upgrade hypercube-lcn."
            )
        if version < 2:
            raise ValueError(
                "Model was saved with persistence version "
                f"{version} (weight layout depth, vertex, axis, tap). "
                "This version stores depth, axis, tap, vertex. "
                "Retrain; old pickles are not loaded."
            )
        ctor = dict(state["ctor"])
        if version == 2:
            # Version-2 pickles from before the embedding knobs were
            # trained in vertex order; do not let them pick up the
            # axis_gray default.
            ctor.setdefault("embed", "none")
        elif "embed" not in ctor or "shape" not in ctor:
            raise ValueError(
                f"persistence version {version} must record shape and embed"
            )
        self.__init__(**ctor)
        self._core.load_weights(_to_float32(state["weights"]))

    def save(self, path) -> None:
        """Save config + weights to a pickle file (optimizer state is not
        saved)."""
        with open(pathlib.Path(path), "wb") as f:
            pickle.dump(self, f, protocol=pickle.HIGHEST_PROTOCOL)

    @classmethod
    def load(cls, path) -> "LCN":
        """Load a model saved by :meth:`save`.

        .. warning::

            Uses ``pickle.load``. Never load untrusted files.
        """
        with open(pathlib.Path(path), "rb") as f:
            obj = pickle.load(f)
        if not isinstance(obj, cls):
            raise TypeError(f"Expected LCN, got {type(obj).__name__}")
        return obj
