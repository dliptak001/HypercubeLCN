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
                 lr=1e-2, lr_min_frac=0.01, restore_best=True)
    net.fit(fields_train, targets_train, epochs=30, batch_size=48)
    outputs = net.forward(fields_test)       # (num_samples, N)

``threads=4`` in the constructor trains and runs on four threads.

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

# Valid hypercube dimensions (matches the C++ Core constructor [7, 24] check).
_DIM_MIN = 7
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
    custom loop with :meth:`set_epoch` / :meth:`step` / :meth:`observe`.

    Parameters
    ----------
    dim : int
        Hypercube dimension (7-24). N = 2^dim field length.
    seed : int
        Weight-init seed. Each weight is close to normal, with standard
        deviation 1 / sqrt(dim * gather_span) and never beyond 6 standard
        deviations. A seed gives the same weights on every platform.
    z_max : int
        Depth count; 0 (default) = use ``dim``, else must be >= 2.
    gather_span : int
        Lookback window width in fields, 2-6. Default: 3.
    lr : float
        Step size, and where the cosine schedule starts. Default: 1e-2.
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
    threads : int
        Threads that training and :meth:`forward` run on. 0 = half the
        logical processors. Results are the same for any number. A small
        cube uses fewer than asked for: dim 8 or less runs on one, and
        larger ones on at most N / 128. Default: 1.

    Notes
    -----
    This class is **not thread-safe** for concurrent calls from multiple
    threads.

    A weight is stored in two bytes. Training needs 3 bytes per weight in
    all, plus 4 * z_max * N floats, plus the batch's own fields: about
    (z_max + gather_span + 2) * N floats per sample. A network that only
    runs :meth:`forward` needs 2 bytes per weight.

    The gradient is a **sum** over the batch (not a mean). Each step is
    divided by the usual size of the gradient, so the batch-size factor
    largely cancels out of the step length. The very first step measures
    those sizes: it moves only the shared numbers (:attr:`shared`).
    """

    def __init__(
        self,
        dim: int,
        *,
        seed: int = 934791766227647176,
        z_max: int = 0,
        gather_span: int = 3,
        lr: float = 1e-2,
        lr_min_frac: float = 1.0,
        lr_decay_epochs: int = 0,
        restore_best: bool = False,
        threads: int = 1,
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
            "threads": threads,
        }
        self._core = _Core(
            dim=dim, seed=seed, z_max=z_max, gather_span=gather_span,
            threads=threads,
        )
        self._train = _Training(
            self._core, lr=lr, lr_min_frac=lr_min_frac,
            lr_decay_epochs=lr_decay_epochs, restore_best=restore_best,
        )

    # ── Inference ──

    def forward(self, x: np.ndarray) -> np.ndarray:
        """Run the forward pass on one field or many.

        Many fields in one call are much faster than one call for each.

        Parameters
        ----------
        x : ndarray
            Shape ``(count, N)`` for many fields; for one, N values in any
            other shape. Every value must be in [-1, 1]; this is not
            checked. Converted to float32.

        Returns
        -------
        ndarray
            The float32 output, in the units the targets were scaled to:
            shape ``(count, N)`` for many fields, ``(N,)`` for one.
        """
        fields, single = self._as_fields(x)
        out = self._core.forward(fields)
        return out if single else out.reshape(fields.shape)

    def _as_fields(self, x):
        """x as a (count, N) float32 array, and whether it was one field."""
        x = _to_float32(x)
        n = self.N
        if x.ndim == 2 and x.shape[1] == n and x.shape[0] > 0:
            return x, False
        if x.size == n:
            return x.reshape(1, n), True
        raise ValueError(
            f"need one field of {n} values or an array of shape "
            f"(count, {n}) with count >= 1, got {x.shape}"
        )

    def _as_batch(self, fields, targets):
        """The two halves of a batch as (count, N) and (count, width)."""
        fields, single = self._as_fields(fields)
        targets = _to_float32(targets)
        if single:
            targets = targets.reshape(1, -1)
        if targets.ndim != 2 or targets.shape[0] != fields.shape[0]:
            raise ValueError(
                f"targets must be shape ({fields.shape[0]}, width <= "
                f"{self.N}), got {targets.shape}"
            )
        if not (1 <= targets.shape[1] <= self.N):
            raise ValueError(
                f"target width must be in [1, {self.N}], "
                f"got {targets.shape[1]}"
            )
        return fields, targets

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
        """Train on a sample set, batch by batch.

        Runs ``epochs`` passes: shuffle, then one :meth:`step` per batch.
        With ``restore_best`` each epoch's mean training loss is observed
        and the best weights are restored at the end; that is the training
        loss, so for model selection on held-out data drive :meth:`observe`
        yourself. Calling fit again continues from the current weights and
        running averages, with the schedule and shuffle restarted (use
        :meth:`reset` first for a fresh optimizer).

        Parameters
        ----------
        fields : ndarray
            Shape ``(count, N)`` float32 input fields, count >= 1. Every
            value must be in [-1, 1]; this is not checked.
        targets : ndarray
            Shape ``(count, width)`` with width <= N, scaled by the caller
            to match the inputs. width == N is full-field regression; with
            a smaller width the loss covers vertices ``0 .. width-1`` only,
            and the rest are free hidden vertices.
        epochs : int
            Number of passes over the set.
        batch_size : int
            Samples per step. A short tail that cannot fill a batch
            is dropped each epoch, so every step sees ``batch_size``
            samples. A set smaller than one batch is used whole.
        shuffle_seed : int
            Seed for the per-epoch shuffle.
        verbose : bool
            Print one ``epoch=E/EPOCHS train_loss=L`` line per epoch, where
            L is the mean over samples of half the summed squared error.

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
                batch = order[start:min(start + batch_size, n_use)]
                loss_sum += self._train.step(fields[batch], targets[batch])
            mean_loss = loss_sum / n_use
            if verbose:
                print(f"epoch={epoch}/{epochs} train_loss={mean_loss:.6f}")
            self._train.observe(mean_loss, epoch)
        self._train.restore_best()
        return self

    # ── Training (custom loop) ──

    def step(self, fields: np.ndarray, targets: np.ndarray) -> float:
        """Train on one batch: forward, loss, gradient, and one step
        at the current :attr:`lr`.

        Parameters
        ----------
        fields : ndarray
            Shape ``(count, N)``, or one field of N values. Every value
            must be in [-1, 1]; this is not checked. The batch size may
            change from call to call.
        targets : ndarray
            Shape ``(count, width)`` with width <= N, or one target for
            one field. A width below N covers vertices ``0 .. width-1``
            only.

        Returns
        -------
        float
            The batch's loss, taken before the step: half the sum of
            squared errors, over all its samples.
        """
        fields, targets = self._as_batch(fields, targets)
        return float(self._train.step(fields, targets))

    def gradient(self, fields: np.ndarray, targets: np.ndarray):
        """The loss and gradient :meth:`step` would use for this batch, as
        ``(loss, grad, shared_grad)``, for checks and experiments. Changes
        nothing.

        ``grad`` is laid out as :attr:`weights`. It is with respect to the
        weights themselves (scale * stored / 32768), not to the stored
        numbers. ``shared_grad`` is laid out as :attr:`shared`. Training
        never needs this call; it takes the memory :meth:`step` saves.
        """
        fields, targets = self._as_batch(fields, targets)
        count = self.num_weights
        loss, grad = self._train.gradient(
            fields, targets, count + int(self._core.num_shared))
        return float(loss), grad[:count], grad[count:]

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
        ``restore_best`` is off or nothing was snapshotted. The running
        averages are not rewound."""
        self._train.restore_best()

    def reset(self) -> None:
        """Clear the training state: running averages and step count, the
        learning rate (back to ``lr``), and the best snapshot. Weights are
        untouched."""
        self._train.reset()

    # ── Weights ──

    @property
    def weights(self) -> np.ndarray:
        """Copy of the neighbor weights as they are stored: int16, packed
        depth, axis, tap, vertex (vertex is the fastest index). Length
        N * dim * gather_span * z_max. Tap 0 is the oldest field in the
        lookback, tap gather_span - 1 the newest.

        All vertices share one scale for each depth, axis and tap, and a
        weight is scale * stored / 32768. In plain numbers, all weights
        are::

            taps = net.z_max * net.dim * net.gather_span
            net.shared[:taps, None] * net.weights.reshape(taps, net.N) / 32768
        """
        return self._core.weights()

    @property
    def shared(self) -> np.ndarray:
        """Copy of the float32 numbers that all vertices share: first the
        scales of :attr:`weights`, packed depth, axis, tap, then the
        self-tap numbers, packed depth, tap. Length
        (dim + 1) * gather_span * z_max."""
        return self._core.shared()

    def load_weights(self, weights: np.ndarray, shared: np.ndarray) -> None:
        """Replace the whole network by another one's :attr:`weights` and
        :attr:`shared`. ``weights`` must be int16: floats are refused, not
        rounded."""
        weights = np.asarray(weights)
        if weights.dtype != np.int16:
            raise TypeError(f"weights must be int16, got {weights.dtype}")
        shared = _to_float32(shared)
        want = (self.num_weights, int(self._core.num_shared))
        if (weights.size, shared.size) != want:
            raise ValueError(
                f"need {want[0]} weights and {want[1]} shared numbers, got "
                f"{weights.size} and {shared.size}"
            )
        self._core.load_weights(np.ascontiguousarray(weights).ravel(),
                                shared.ravel())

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
    def threads(self) -> int:
        """Threads in use, after the limits on the constructor's number."""
        return int(self._core.threads)

    @property
    def num_weights(self) -> int:
        """Number of neighbor weights: N * dim * gather_span * z_max."""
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

    _PERSISTENCE_VERSION = 5  # two-byte weights

    def __getstate__(self) -> dict:
        """Serialize constructor config + weights.

        Optimizer state (running averages, best snapshot) is **not** saved.
        """
        return {
            "_version": self._PERSISTENCE_VERSION,
            "ctor": dict(self._ctor),
            "weights": self._core.weights(),
            "shared": self._core.shared(),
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
                "from before the weights were stored in two bytes. "
                "Retrain; old pickles are not loaded."
            )
        self.__init__(**state["ctor"])
        self.load_weights(state["weights"], state["shared"])

    def save(self, path) -> None:
        """Save config + weights to a pickle file (optimizer state is not
        saved)."""
        with open(pathlib.Path(path), "wb") as f:
            pickle.dump(self, f, protocol=pickle.HIGHEST_PROTOCOL)

    @classmethod
    def load(cls, path, *, threads: int | None = None) -> "LCN":
        """Load a model saved by :meth:`save`.

        ``threads`` replaces the number of threads the model was saved
        with; None keeps it. It changes the speed, not the results.

        .. warning::

            Uses ``pickle.load``. Never load untrusted files.
        """
        with open(pathlib.Path(path), "rb") as f:
            obj = pickle.load(f)
        if not isinstance(obj, cls):
            raise TypeError(f"Expected LCN, got {type(obj).__name__}")
        if threads is not None:
            ctor = dict(obj._ctor, threads=threads)
            weights, shared = obj.weights, obj.shared
            # let go of the first network before the second is built
            obj._core = obj._train = None
            obj.__init__(**ctor)
            obj.load_weights(weights, shared)
        return obj
