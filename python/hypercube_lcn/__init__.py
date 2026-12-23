"""HypercubeLCN: a locally connected network on a Boolean hypercube.

A deep feedforward network whose connectivity is the cube's own edges and
whose weights are all trained: every vertex owns a private weight table at
every depth, neighbors are one bit-flip away, and a lookback window keeps
the input visible to the early depths. Each vertex also reads its own
value, through one learned number per depth and tap that all vertices
share (the self-tap).

Quick start::

    import numpy as np
    import hypercube_lcn as hl

    # fields: (num_samples, N) float32, every value in [-1, 1]
    # targets: (num_samples, N) float32, scaled to match
    net = hl.LCN(dim=11, gather_span=4,
                 lr=5e-3, lr_min_frac=0.05, restore_best=True)
    net.fit(fields_train, targets_train, epochs=30, batch_size=48)
    baseline = net.forward(fields_test[0])   # (N,)

REQUIRED: every input value must be in [-1, 1]. Scaling is the caller's
responsibility: scale the inputs into that range and the targets to
match, and convert the output of ``forward`` back to your own units.
Nothing here scales, clips or checks the values; inputs outside the range
raise no error, and the network can learn poorly.

Fields are in vertex order: entry v of an input, target, or output is
cube vertex v, and the vertices one bit-flip from v are its neighbors.

The output is the last depth's raw sum, so it is not confined to
(-1, 1). For a confined output, apply ``np.tanh`` to it yourself.
"""

from __future__ import annotations

import operator
import pathlib
import pickle

import numpy as np

from ._core import _Core, _Training
from ._version import __version__

__all__ = ["LCN", "__version__"]

# Valid hypercube dimensions (matches the C++ Core constructor [4, 24] check).
_DIM_MIN = 4
_DIM_MAX = 24


def _to_float32(arr):
    """Ensure array is C-contiguous float32."""
    return np.ascontiguousarray(arr, dtype=np.float32)


class LCN:
    """A trainable locally connected network on a hypercube.

    N = 2^dim is the field length: input, every intermediate field, and
    output all live on the same N vertices. Each sample is a full length-N
    field (which vertex holds which piece of your data is up to you; pad
    unused vertices). Targets may be narrower than N — then only vertices
    ``0 .. width-1`` carry loss and the rest of the cube is free hidden
    units.

    Every input value must be in [-1, 1]. The caller scales the inputs and
    targets and converts the outputs back; nothing is scaled or checked
    here.

    Typical lifecycle: construct, :meth:`fit`, :meth:`forward`, or drive a
    custom loop with :meth:`zero_grad` / :meth:`loss` / :meth:`backward` /
    :meth:`adam`.

    Parameters
    ----------
    dim : int
        Hypercube dimension (4-24). N = 2^dim field length.
    seed : int
        Weight-init seed. Each weight is close to normal, with standard
        deviation 1 / sqrt(dim * gather_span) and never beyond 6 standard
        deviations. A seed gives the same weights on every platform.
    z_max : int
        Depth count; 0 (default) = use ``dim``, else must be >= 2.
    gather_span : int
        Lookback window width in fields, 2-6. Default: 3.
    lr : float
        Adam step size, and where the cosine schedule starts.
        Default: 5e-3.
    lr_min_frac : float
        Cosine floor as a fraction of ``lr``, in [0, 1]; 1 = constant lr.
    lr_decay_epochs : int
        Epochs for the rate to fall from ``lr`` to the floor; 0 = the
        ``num_epochs`` passed to :meth:`set_epoch` (``fit`` passes its
        ``epochs``).
    restore_best : bool
        Snapshot the weights on each new low metric passed to
        :meth:`observe` and restore the best with :meth:`restore_best`.
        :meth:`fit` observes its mean training loss. Default: False.
    beta1, beta2, eps : float
        Adam moments and denominator floor.

    Notes
    -----
    This class is **not thread-safe** for concurrent calls from multiple
    threads.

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
        gather_span: int = 3,
        lr: float = 5e-3,
        lr_min_frac: float = 1.0,
        lr_decay_epochs: int = 0,
        restore_best: bool = False,
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-8,
    ):
        # Any integer type (a NumPy integer included), but not a float or
        # a bool; stored as a plain int so the pickled config stays plain.
        try:
            dim_int = None if isinstance(dim, bool) else operator.index(dim)
        except TypeError:
            dim_int = None
        if dim_int is None or not (_DIM_MIN <= dim_int <= _DIM_MAX):
            raise ValueError(
                f"dim must be an integer in [{_DIM_MIN}, {_DIM_MAX}], got {dim!r}"
            )
        dim = dim_int
        self._ctor = {
            "dim": dim,
            "seed": seed,
            "z_max": z_max,
            "gather_span": gather_span,
            "lr": lr,
            "lr_min_frac": lr_min_frac,
            "lr_decay_epochs": lr_decay_epochs,
            "restore_best": restore_best,
            "beta1": beta1,
            "beta2": beta2,
            "eps": eps,
        }
        self._core = _Core(
            dim=dim, seed=seed, z_max=z_max, gather_span=gather_span,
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
            Length-N field (or shape that ravel-flattens to N). Every value
            must be in [-1, 1]; this is not checked. Converted to float32.

        Returns
        -------
        ndarray
            Length-N float32 output field (a copy), in the units the
            targets were scaled to.
        """
        self._core.forward(_to_float32(np.ravel(x)))
        return self._core.output()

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
            Shape ``(count, N)`` float32 input fields, count >= 1. Every
            value must be in [-1, 1]; this is not checked.
        targets : ndarray
            Shape ``(count, width)`` with width <= N, scaled by the caller
            to match the inputs. width == N is
            full-field regression; with a smaller width the loss covers
            vertices ``0 .. width-1`` only, and the rest are free hidden
            vertices.
        epochs : int
            Number of passes over the set.
        batch_size : int
            Samples per Adam step. A short tail that cannot fill a batch
            is dropped each epoch, so every step sees ``batch_size``
            samples. A set smaller than one batch is used whole.
        shuffle_seed : int
            Seed for the per-epoch shuffle.
        verbose : bool
            Print one ``epoch=E/EPOCHS train_loss=L`` line per epoch, where
            L is the mean over samples of :meth:`loss`.

        Returns
        -------
        LCN
            Self, for method chaining.
        """
        fields = _to_float32(fields)
        targets = _to_float32(targets)
        n = self.N
        if fields.ndim != 2 or fields.shape[1] != n:
            raise ValueError(
                f"fields must be shape (count, {n}), got {fields.shape}"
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
        if fields.shape[0] == 0:
            raise ValueError("fit needs at least one sample, got 0")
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
        """Squared-error loss of the most recent :meth:`forward`: half the
        sum of squared errors. Also records the output errors, which
        :meth:`backward` starts from.

        ``len(target) == N`` is full-width; a shorter target covers
        vertices ``0 .. len-1`` only.
        """
        return float(self._train.loss(_to_float32(np.ravel(target))))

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
        """Add a gradient accumulated elsewhere into this network's
        gradient, elementwise.

        This is the merge step of data-parallel training. Each thread
        has its own network, built with this network's constructor
        arguments and loaded with its weights, and builds its own
        gradient with :meth:`zero_grad` / :meth:`loss` /
        :meth:`backward`. This network then adds each thread's
        :attr:`grad` and takes the single :meth:`adam` step. ``g`` has
        the same layout and length as :attr:`weights`.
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
        runs from ``lr`` down to ``lr * lr_min_frac``. The decay length
        is ``lr_decay_epochs`` when > 0, else ``num_epochs``; a length of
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
        """Clear the training state: the accumulated gradient, Adam moments
        and step count, the learning rate (back to ``lr``), and the best
        snapshot. Weights are untouched."""
        self._train.reset()

    # ── Weights / gradient ──

    @property
    def weights(self) -> np.ndarray:
        """Copy of all trainable weights: first the neighbor weights,
        packed depth, axis, tap, vertex (vertex is the fastest index),
        then the self-tap numbers, packed depth, tap. Length
        (N * dim + 1) * gather_span * z_max. Tap 0 is the oldest field in
        the lookback, tap gather_span - 1 the newest.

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
    def num_weights(self) -> int:
        """Total trainable weights: (N * dim + 1) * gather_span * z_max."""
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

    def __repr__(self) -> str:
        return (
            f"LCN(dim={self.dim}, N={self.N}, z_max={self.z_max}, "
            f"gather_span={self.gather_span}, weights={self.num_weights})"
        )

    # ── Persistence ──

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
        if version < self._PERSISTENCE_VERSION:
            raise ValueError(
                f"Model was saved with persistence version {version}, "
                "from before the network had self-tap numbers. "
                "Retrain; old pickles are not loaded."
            )
        self.__init__(**state["ctor"])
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
