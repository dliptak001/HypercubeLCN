# HypercubeLCN Python SDK

HypercubeLCN is a **locally connected network on a Boolean hypercube**:
a deep feedforward network in which each vertex is wired only to its
neighbors on the cube, and every weight is trained.

Each layer has a **lookback**: a vertex reads its neighbors' values not
only from the layer just before it, but from the last few layers. How
many is the `gather_span` setting, from 2 to 6.

One class, `LCN`, owns the whole product: forward, fit, custom training
loops, weights, persistence.

C++ core and contracts: **[CPP_SDK.md](CPP_SDK.md)**.  
PyPI-facing package story: **[python/README.md](../python/README.md)**.

## Contents

- [Installation](#installation)
- [Quick start](#quick-start)
- [API reference](#api-reference)
- [Input data layout](#input-data-layout)
- [Data types](#data-types)
- [Error handling](#error-handling)
- [Model persistence](#model-persistence)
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

Two rules the loop follows, which nothing enforces:

- Call `zero_grad` at the start of every batch.
- Call `set_epoch` at the start of every epoch.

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
    lr=5e-3,                   # learning rate at the start (finite, > 0)
    lr_min_frac=1.0,           # lowest rate as a fraction of lr; [0, 1]
    lr_decay_epochs=0,         # epochs the lr decay takes; 0 = fit's epochs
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
| `lr` | `float` | `5e-3` | The learning rate at the start of training. Finite, > 0. |
| `lr_min_frac` | `float` | `1.0` | The lowest learning rate, as a fraction of `lr`; **[0, 1]**; 1 = constant rate. |
| `lr_decay_epochs` | `int` | `0` | How many epochs the learning rate takes to fall to its lowest value; 0 = use `fit`'s `epochs`. ≥ 0. |
| `restore_best` | `bool` | `False` | Snapshot weights on a new low observed metric; `fit` restores at the end. |
| `beta1` | `float` | `0.9` | Adam first-moment decay, **[0, 1)**. |
| `beta2` | `float` | `0.999` | Adam second-moment decay, **[0, 1)**. |
| `eps` | `float` | `1e-8` | Adam denominator floor. Finite, > 0. |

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

The output of `forward` is unbounded: the last depth writes its sum
without tanh. For an output confined to (−1, 1), apply `np.tanh` to it
yourself.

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

**Input.** One sample is N numbers, one for each vertex. Number `v`
goes to vertex `v`.

Getting your data (an image, a spectrum) into those N numbers is your
job. You choose which vertex holds which piece, and that choice decides
which values are neighbors.

**Output.** N numbers, in the same order: number `v` comes from
vertex `v`.

**Target.** What you want the output to be. It can be either length:

- **N numbers.** Every output value is compared with its target value.
- **Fewer than N numbers**, say 10. Only the first 10 output values
  (vertices 0 to 9) are compared with the target. The loss ignores the
  rest of the output. It is always the first vertices; you cannot pick
  a different set.

**Array shapes.**

| Call | Input | Target |
|------|-------|--------|
| `fit(fields, targets)` | `(count, N)` | `(count, N)` or `(count, width)` |
| `forward(x)`, `loss(target)` | any array holding N values | any array holding 1 to N values |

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

**Security:** `load` uses `pickle.load`. Never load a file you do not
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
| field | Length-N float32 vector on the cube, indexed by vertex. |
| depth, z_max | One gather-and-write over all vertices; z_max of them per pass. Constructor 0 means use dim. |
| gather_span | Lookback window width, 2…6: how many of the most recently written fields each depth reads. |
| axis, tap | A bit position of a vertex address, and one field in the lookback window. Each weight belongs to one (depth, axis, tap, vertex). |
| restore-best | Keep a copy of the weights from the epoch with the lowest observed metric and write it back at the end. |
| striped target | A class target on all N vertices: vertex v belongs to class v % num_classes; +1 on the correct class's vertices, −1 on the others. |
| masked target | A class target on the first num_classes vertices only: +1 at the label, −1 elsewhere. |
