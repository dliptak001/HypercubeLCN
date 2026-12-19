# HypercubeLCN Python SDK

HypercubeLCN is a **locally connected network on a Boolean hypercube** — a
deep feedforward net whose connectivity is the cube's own edges and whose
weights are **all trained**.

One class, `LCN`, owns the whole product: forward, fit, custom training
loops, weights, persistence.

C++ core and contracts: **[CPP_SDK.md](CPP_SDK.md)**.  
PyPI-facing package story: **[python/README.md](../python/README.md)**.

## Contents

- [Installation](#installation)
- [Quick start](#quick-start)
- [What a pass is](#what-a-pass-is)
- [API reference](#api-reference)
- [Input data layout](#input-data-layout)
- [Data types](#data-types)
- [Error handling](#error-handling)
- [Model persistence](#model-persistence)
- [Limitations](#limitations)
- [Dependencies](#dependencies)

## Installation

### From PyPI (preferred)

Pre-built **wheels** — no compiler required:

```bash
pip install hypercube-lcn
```

Then import it:

```python
import hypercube_lcn as hl
```

The PyPI name is `hypercube-lcn`; the import name is `hypercube_lcn`.

Wheels cover Python 3.10–3.14 on:

- Windows (x64)
- Linux (x86_64, aarch64)
- macOS (x86_64, arm64)

NumPy is the only runtime dependency.

### From source (full repository)

Compile only from a **full clone** of HypercubeLCN. The extension compiles
the C++ core (`Core.cpp`, `Training.cpp`), which sits **outside** the
`python/` directory, so a `python/`-only tree is not enough.

Requirements:

- Python 3.10+
- A C++23 compiler: GCC 13+, Clang 17+, or MSVC 2022+
- CMake 3.20+
- scikit-build-core, pybind11, NumPy

```bash
git clone https://github.com/dliptak001/HypercubeLCN.git
cd HypercubeLCN/python
pip install .
```

On Windows with MinGW (e.g. CLion toolchain):

```powershell
pip install scikit-build-core pybind11 numpy
$env:PATH = "C:\path\to\mingw\bin;" + $env:PATH
$env:CMAKE_GENERATOR = "Ninja"
$env:CMAKE_MAKE_PROGRAM = "C:\path\to\ninja.exe"
$env:CC = "C:\path\to\mingw\bin\gcc.exe"
$env:CXX = "C:\path\to\mingw\bin\g++.exe"
pip install . --no-build-isolation
```

### Running tests

From the `python/` directory after install:

```bash
pip install ".[test]"
pytest tests/ -v --import-mode=importlib
```

Or from the repository root:

```bash
pytest python/tests/ -v --import-mode=importlib
```

Two things keep the tests on the installed package instead of the source
tree, which has no compiled `_core`:

- `--import-mode=importlib` stops the source tree from shadowing the
  installed package.
- Run `pytest`, not `python -m pytest`. The latter puts the current
  directory on `sys.path`, so from `python/` the source package wins.

### Examples

The [Quick start](#quick-start) below is enough after `pip install`.

Longer demos live in the repository under
[`python/examples/`](../python/examples/README.md). They are **not** part
of the wheel. From the root of a clone:

```bash
pip install hypercube-lcn   # or: pip install ./python
python python/examples/synthetic_regression.py
```

## Quick start

```python
import numpy as np
import hypercube_lcn as hl

dim = 6
N = 1 << dim
rng = np.random.default_rng(0)
fields = rng.standard_normal((256, N)).astype(np.float32)
targets = (0.5 * (fields + fields[:, np.arange(N) ^ 1])).astype(np.float32)

net = hl.LCN(dim=dim, gather_span=3,
             lr=1e-2, lr_min_frac=0.05, restore_best=True)
net.fit(fields, targets, epochs=40, batch_size=16, verbose=True)

prediction = net.forward(fields[0])   # (N,) float32
```

### Explicit (full control)

`fit` runs this cycle. Drive it yourself to interleave your own metrics,
schedules, or early stopping:

```python
for epoch in range(epochs):
    net.set_epoch(epoch, epochs)          # cosine learning rate
    for start in range(0, count, batch_size):
        net.zero_grad()
        for i in range(start, start + batch_size):
            net.forward(fields[i])
            net.loss(targets[i])          # the error for this sample
            net.backward()                # accumulates (sums) it
        net.adam()                        # one step per batch
    net.observe(val_metric, epoch)        # restore_best: lower wins
net.restore_best()
```

`fit` differs from this sketch in three ways:

- It reshuffles the samples every epoch.
- It drops a tail that cannot fill a batch.
- The metric it observes is the epoch's mean training loss.

The order of the calls matters:

- `loss` reads the most recent `forward`.
- `backward` reads what `forward` and `loss` left behind.
- A `backward` out of order raises `ValueError`; see
  [Call order](#call-order).
- Nothing catches a forgotten `zero_grad` or `set_epoch`.

The gradient is a **sum** over the batch, not a mean. Adam divides each
step by the gradient's own running magnitude, so the batch-size factor
largely cancels out of the step length.

### Data-parallel (threads)

The gradient is a sum, so a batch can be split across threads:

- The extension releases the GIL during `forward` / `loss` / `backward`,
  so separate instances on separate `threading.Thread` workers run in
  parallel.
- Each worker is a clone of the master, built with the same constructor
  knobs.
- The master merges the workers' gradients with `accumulate_grad` and
  takes the single `adam` step.

```python
workers = [hl.LCN(dim=net.dim, z_max=net.z_max,
                  gather_span=net.gather_span) for _ in range(T)]

for start in range(0, count, batch_size):
    for w in workers:
        w.weights = net.weights           # sync to the master
    def work(w, lo):                      # strided share of the batch
        w.zero_grad()
        for i in range(start + lo, start + batch_size, T):
            w.forward(fields[i]); w.loss(targets[i]); w.backward()
    threads = [threading.Thread(target=work, args=(w, k))
               for k, w in enumerate(workers)]
    for t in threads: t.start()
    for t in threads: t.join()
    net.zero_grad()
    for w in workers:                     # fixed order: deterministic
        net.accumulate_grad(w.grad)       # for a given T
    net.adam()
```

Adam moments, `observe`, and `restore_best` stay on the master.

Results are deterministic for a fixed `T`. They differ slightly from a
serial run, because the floats are summed in a different order.

The C++ MNIST and Raman examples run this same pattern natively.

## What a pass is

```text
x  (length-N field, host-packed)
    │
    ▼
 history stack: [zeros … zeros | x]
    │
    ▼  for each depth (z_max of them):
 every vertex gathers its dim bit-flip neighbors × gather_span fields,
 weighs each value with its own private table, tanh (not on the last
 depth), writes the next field
    │
    ▼
 last field written  =  output (length N)
```

- **N = 2ᵈⁱᵐ** vertices / field length (dim 4…24).
- Every vertex owns a private weight table at every depth. Nothing is
  shared.
- **Everything trains**: the gradient reaches all
  N × dim × gather_span × z_max weights.
- Fields are in **vertex order**: entry `v` of an input, target, or
  output is cube vertex `v`.
- Packing your data (an image, a spectrum) into a length-N field is
  your job. The package does not reshape data onto the cube; which
  vertex holds which piece is your choice.
- Targets may be **narrower than N**. Then only vertices `0 .. width-1`
  carry loss, and the rest of the cube is free hidden units.
- The **output is unbounded**: the last depth writes its sum without
  tanh. For an output confined to (−1, 1), apply `np.tanh` to it
  yourself.

## API reference

### Constructor `LCN(dim, **kwargs)`

All knobs are fixed at construction (same contract as the C++ `CoreConfig` +
`TrainingConfig` pair). Everything after `dim` is keyword-only.

```python
import hypercube_lcn as hl

net = hl.LCN(
    dim=11,                    # required; 4-24; N = 2^dim
    seed=934791766227647176,   # weight-init seed
    z_max=0,                   # depths; 0 = use dim, else >= 2
    gather_span=2,             # lookback window width, 2-6
    lr=5e-3,                   # Adam step; cosine peak (finite, > 0)
    lr_min_frac=1.0,           # cosine floor as a fraction of lr; [0, 1]
    lr_decay_epochs=0,         # cosine horizon; 0 = fit's epochs
    restore_best=False,        # snapshot best weights during fit
    beta1=0.9,                 # Adam first-moment decay [0, 1)
    beta2=0.999,               # Adam second-moment decay [0, 1)
    eps=1e-8,                  # Adam denominator floor (finite, > 0)
)
```

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `dim` | `int` | required | Hypercube dimension **[4, 24]**. N = 2^dim. Any integer type, NumPy integers included. |
| `seed` | `int` | `934791766227647176` | Weight-init seed (normal draw, Xavier-style scale). |
| `z_max` | `int` | `0` | Depth count; **0 = use dim**, else must be ≥ 2. Each depth moves information one bit-flip, so z depths let vertices up to z bits apart interact. |
| `gather_span` | `int` | `2` | Lookback window width, **[2, 6]**. The Raman runs use 4. |
| `lr` | `float` | `5e-3` | Adam step size and cosine peak. Finite, > 0. |
| `lr_min_frac` | `float` | `1.0` | Cosine floor = `lr * lr_min_frac`; **[0, 1]**; 1 = constant lr. |
| `lr_decay_epochs` | `int` | `0` | Cosine horizon; 0 = use `fit`'s `epochs`. ≥ 0. |
| `restore_best` | `bool` | `False` | Snapshot weights on a new low observed metric; `fit` restores at the end. |
| `beta1` | `float` | `0.9` | Adam first-moment decay, **[0, 1)**. |
| `beta2` | `float` | `0.999` | Adam second-moment decay, **[0, 1)**. |
| `eps` | `float` | `1e-8` | Adam denominator floor. Finite, > 0. |

**Sizing note:** the weight count is `N × dim × gather_span × z_max`,
which grows fast with dim.

- The dim-12 Raman configuration is about 1.6 M weights.
- At the top of the dim range, memory is the limit. A network that does
  not fit raises `MemoryError`.

### Methods

| Method | Role |
|--------|------|
| `forward(x)` | One forward pass; returns the length-N float32 output field (a copy). |
| `fit(fields, targets, *, epochs, batch_size=32, shuffle_seed=1, verbose=False)` | The standard cycle: shuffle, batch, cosine schedule, restore-best. Returns `self`. |
| `zero_grad()` | Clear the accumulated gradient (start of each batch). |
| `loss(target)` | Returns 0.5 × SSE against the most recent `forward`. Call it before `backward`. |
| `backward()` | Backprop the most recent `loss`; **accumulates (sums)** into the gradient. Once per sample. |
| `adam()` | One Adam step on the accumulated gradient, at the current `lr`. Does not clear the gradient. |
| `accumulate_grad(g)` | Add an external gradient (a worker's `grad`) into this network's gradient — the data-parallel merge. Exact length required. |
| `set_epoch(epoch, num_epochs=0)` | Set `lr` for this epoch from the cosine schedule. |
| `observe(metric, epoch)` | Report an epoch's metric for restore-best; **lower wins**. |
| `restore_best()` | Write the best-metric snapshot back into the network. |
| `reset()` | Forget the optimizer run. Weights untouched. |
| `save(path)` / `LCN.load(path)` | Pickle constructor config + weights. |

Details:

- **`fit`, called again:** continues from the current weights and Adam
  state, with the schedule and the shuffle restarted. Call `reset()`
  first for a fresh optimizer.
- **`loss` target length:** `len(target) == N` is full width. A shorter
  target masks the loss to vertices `0 .. len-1`.
- **`set_epoch` horizon:** `lr_decay_epochs` when that is above 0,
  otherwise `num_epochs`.
  - A horizon of 0 or 1 keeps `lr` constant.
  - Epochs past the horizon stay at the floor.
- **`observe`:**
  - Only a strictly lower metric takes a snapshot; a tie keeps the
    earlier epoch.
  - Non-finite metrics are ignored.
  - It does nothing unless `restore_best` is on.
- **`restore_best`:** does nothing if `restore_best` is off or no
  snapshot was taken. Adam state is not rewound.
- **`reset` clears:** the accumulated gradient, the Adam moments and
  step count, `lr` (back to the constructor's value), and the best
  snapshot.

### Properties

| Property | Meaning |
|----------|---------|
| `dim`, `N` | Geometry (N = 2^dim) |
| `z_max` | Resolved depth count (constructor 0 already replaced by dim) |
| `gather_span`, `seed` | Config mirrors |
| `num_weights` | N × dim × gather_span × z_max |
| `weights` | A copy of all weights as a float32 array (depth, axis, tap, vertex; vertex is the fastest index). **Settable** — exact length required |
| `grad` | A copy of the accumulated gradient, same layout as `weights` |
| `lr` | Learning rate currently in effect (after `set_epoch`) |
| `has_best`, `best_epoch`, `best_metric` | restore-best state. With no snapshot: `False`, `-1`, `inf` |

## Input data layout

**Fields** are length **N** per sample.

- `fit` takes shape `(count, N)` with at least one sample.
- Single-sample methods accept any array that flattens to N values.

**Targets** are shape `(count, width)` with **1 ≤ width ≤ N**.

- Width equal to N is full-field regression.
- A smaller width masks the loss to vertices `0 .. width-1`, so pack
  your task there.

**Host packing** (images, spectra, sensors → N) is outside this package.

### Classification

The network has no classification mode. It maps one field to another
and is trained on squared error. To classify, you decide two things:
what the target field looks like for each class, and how to read a
class back out of the output field.

**Striped targets.** This is what the MNIST example does.

Give every output vertex a class: vertex `v` belongs to class
`v % num_classes`. With 10 classes, vertices 0, 10, 20, … belong to
class 0, vertices 1, 11, 21, … to class 1, and so on.

- **Target:** +1 on every vertex of the correct class, −1 on every
  other vertex.
- **Loss:** full width, over all N vertices.
- **Prediction:** average the output over each class's vertices. The
  class with the highest average is the answer.

The target for a sample labeled 3, with 10 classes:

```text
vertex   0   1   2   3   4   5   6   7   8   9  10  11  12  13  ...
target  -1  -1  -1  +1  -1  -1  -1  -1  -1  -1  -1  -1  -1  +1  ...
```

```python
vertex_class = np.arange(net.N) % num_classes

# build the target
target = np.where(vertex_class == label, 1.0, -1.0).astype(np.float32)

# read the prediction
out = net.forward(x)
means = [out[vertex_class == c].mean() for c in range(num_classes)]
predicted = int(np.argmax(means))
```

The C++ MNIST example is the full program.

**Masked targets.** A smaller alternative; no example in this repository
uses it.

Use only the first `num_classes` vertices: vertex `c` is the output for
class `c`.

- **Target:** `num_classes` values, +1 at the label and −1 elsewhere.
- **Loss:** a target that short masks the loss to those vertices. The
  rest of the cube is free hidden units.
- **Prediction:** the index of the largest of the first `num_classes`
  outputs.

## Data types

| Role | Preferred type | Notes |
|------|----------------|-------|
| Fields / targets / weights / predictions | `float32` | Other dtypes converted via NumPy to contiguous float32 |
| `epochs`, `batch_size`, epochs in `set_epoch` / `observe` | `int` | |

## Error handling

Almost every bad input raises `ValueError` with a short message. It comes
from two places:

- **Python-side checks:** a bad `dim`, a wrong field or target shape in
  `fit`, an empty sample set, a wrong weight or gradient length, or
  `epochs` / `batch_size` below 1.
- **The C++ core:** its constructors validate every config range, and
  `forward` / `loss` validate lengths. Its `std::invalid_argument` arrives
  as `ValueError`.

Other exception types:

- **`TypeError`:** an argument of the wrong type, such as a float or a
  negative number for `z_max` or `gather_span`, or a positional argument
  after `dim`. `LCN.load` also raises it for a pickle that is not an
  `LCN`.
- **`MemoryError`:** the network does not fit in memory.

Typical mistakes:

- Field length ≠ N
- Target wider than N (masked loss is a width ≤ N, not a mask vector)
- `gather_span` outside [2, 6], or `z_max = 1` (0 means "use dim"; otherwise ≥ 2)
- `beta1` / `beta2` at 1.0, or a non-positive `lr` / `eps`
- Loading a weight array whose length does not match `num_weights`
- Calling `backward()` out of order; see [Call order](#call-order)
- Forgetting `zero_grad` between batches — the gradient keeps summing
- Feeding `observe` an accuracy (it wants lower-is-better)

### Call order

For each sample, make these three calls in this order, with nothing
between them:

```python
net.forward(x)
net.loss(target)
net.backward()
```

If the order is broken, `backward` raises `ValueError` rather than
compute a wrong gradient.

| What you did | Why `backward` raises |
|--------------|-----------------------|
| Called `backward` with no `loss` before it | There is no error to send back |
| Called `backward` twice after one `loss` | Each `loss` is good for one `backward` |
| Called `forward` again between `loss` and `backward` | The loss was computed for the previous input |
| Called `adam` or set `weights` between `loss` and `backward` | The weights changed, so the loss no longer matches them |

## Model persistence

```python
net.save("model.pkl")
net2 = hl.LCN.load("model.pkl")
```

`save` writes a pickle file holding two things:

- every constructor argument
- all the weights

`load` rebuilds the network from the constructor arguments and puts the
weights back.

Things to know:

- **The reloaded network gives the same output.** On the same build of
  the package, `forward` reproduces the original bit for bit.
- **Training state is not saved.** The Adam moments, step count and
  best snapshot are left out. You can call `fit` on a loaded model, but
  Adam starts from scratch.
- **`pickle.dumps` works too.** `save` and `load` are thin wrappers
  around the standard pickle support.
- **Security:** `load` uses `pickle.load`. Never load a file you do not
  trust.

### Without pickle

The weights are an ordinary array, so you can store them any way you
like (`np.save`, HDF5, a database):

```python
np.save("weights.npy", net.weights)

net2 = hl.LCN(dim=net.dim, z_max=net.z_max, gather_span=net.gather_span)
net2.weights = np.load("weights.npy")
```

The new network must have the same `dim`, `z_max` and `gather_span`,
or the weight count will not match and the assignment raises
`ValueError`.

### Files from older versions

Each saved model records a pickle version; it is currently 2.

| Saved by | Loads? |
|----------|--------|
| 1.1.0 (pickle version 1) | No. The weight layout changed; retrain. |
| 1.2.0 | Yes. |
| 1.2.0 with `tanh_last=True` | No. That option no longer exists, and the weights would compute a different function. |
| A newer release of this package | No. The error says to upgrade. |

## Limitations

- One `LCN` instance is **not thread-safe**: do not call it from two
  threads at once.
- Separate instances on separate threads are fine, and run in parallel.
  The extension releases the GIL during `forward` / `loss` / `backward`
  / `adam`. See the data-parallel recipe above.
- `fit` computes no held-out metric; its restore-best follows the
  **training** loss. To select on validation data, drive the explicit
  loop and give `observe` your own metric.
- `fit` drops a short tail each epoch so every Adam step sees exactly
  `batch_size` samples (unless the whole set is smaller than one batch).
- There is no built-in noise, augmentation, or packing helper — hosts add
  those around the loop.
- Native contracts and the C++ surface: **[CPP_SDK.md](CPP_SDK.md)**.

## Dependencies

| Layer | What |
|-------|------|
| Runtime | NumPy |
| Wheel install | No compiler |
| From-source build | Full repo clone, C++23, CMake ≥ 3.20, scikit-build-core, pybind11 |

The C++ core is compiled into the extension itself.

## Definitions

| Symbol / term | Meaning |
|---------------|---------|
| LCN | The Python class: forward, fit, custom loops, weights, persistence. |
| dim | Hypercube dimension. Valid range [4, 24]. |
| N | Vertex count, N = 2ᵈⁱᵐ. Field length. |
| vertex | A cube address, an integer 0 .. N−1. Its neighbors are the dim addresses one bit-flip away. |
| field | Length-N float32 vector on the cube, indexed by vertex (the host packs domain data). |
| depth, z_max | One gather-and-write over all vertices; z_max of them per pass. Constructor 0 means use dim. |
| gather_span | Lookback window width, 2…6. |
| axis | One of the dim bit positions of a vertex address. |
| tap | One field in the lookback window. |
| weights | All trainable weights: depth, axis, tap, vertex. Length N × dim × gather_span × z_max. |
| x | An input field. |
| v | A vertex address. |
| host | Your code around the package. Host packing is how it places domain data on the N vertices. |
| count | Number of samples passed to `fit`. |
| width | Length of one target, 1 .. N. |
| masked loss | A target narrower than N constrains only vertices 0..width−1. |
| free hidden vertices | The unconstrained rest of the cube — computation without loss. |
| SSE | Sum of squared errors between output and target over the target's width. |
| gradient, grad | Derivative of the loss with respect to every weight, summed over the samples since `zero_grad`. |
| batch, batch_size | The samples whose gradients are summed before one Adam step, and how many. |
| epoch | One pass over the sample set. |
| Adam | The optimizer: each step is the gradient's running mean divided by its running magnitude, times lr. |
| lr | Learning rate: the Adam step size. |
| cosine schedule | lr falls along a half cosine from `lr` to `lr × lr_min_frac` over the horizon. |
| horizon | Number of epochs the cosine schedule spans: `lr_decay_epochs`, or `num_epochs` when that is 0. |
| restore-best | Keep a copy of the weights from the epoch with the lowest observed metric and write it back at the end. |
| striped target | A class target on all N vertices: vertex v belongs to class v % num_classes; +1 on the correct class's vertices, −1 on the others. |
| masked target | A class target on the first num_classes vertices only: +1 at the label, −1 elsewhere. |
| num_classes, label | The number of classes, and the correct class of one sample. |
| T | Number of worker threads in the data-parallel recipe. |
| master, worker | In that recipe: the network that owns the Adam step, and the clones that compute per-thread gradients. |
| GIL | Python's global interpreter lock, which the extension releases during its heavy calls. |
| pickle version | The integer stored in a saved model that identifies its layout; currently 2. |
