# Hypercube LCN

[![Build wheels](https://github.com/dliptak001/HypercubeLCN/actions/workflows/wheels.yml/badge.svg)](https://github.com/dliptak001/HypercubeLCN/actions/workflows/wheels.yml)
[![PyPI](https://img.shields.io/pypi/v/hypercube-lcn)](https://pypi.org/project/hypercube-lcn/)
[![Python](https://img.shields.io/pypi/pyversions/hypercube-lcn)](https://pypi.org/project/hypercube-lcn/)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](https://github.com/dliptak001/HypercubeLCN/blob/main/LICENSE)
[![C++23](https://img.shields.io/badge/C%2B%2B-23-blue.svg)](https://en.cppreference.com/w/cpp/23)

This is the Python package for HypercubeLCN (`import hypercube_lcn`).

- API reference: **[docs/Python_SDK.md](https://github.com/dliptak001/HypercubeLCN/blob/main/docs/Python_SDK.md)**
- The C++ library: **[docs/CPP_SDK.md](https://github.com/dliptak001/HypercubeLCN/blob/main/docs/CPP_SDK.md)**
- Project home: **[github.com/dliptak001/HypercubeLCN](https://github.com/dliptak001/HypercubeLCN)**

HypercubeLCN is a **Locally Connected Network** on a Boolean
hypercube: a deep feedforward network whose connectivity is the
cube's own edges and whose weights are trained.

Each layer has a **lookback**: a vertex reads its neighbors' values
not only from the layer just before it, but from the last few layers
(two to six).

It is built from two core classes.

The **Core** class is the network. It owns the weights and runs the
forward pass: one field in, one field out, with a stack of
intermediate fields written on the same cube in between.

The **Training** class walks that same pass in reverse. It
accumulates gradients through every depth and steps the weights with
Adam.

That is the whole architecture. There is no preprocessor, no
reservoir, no separate readout — the cube is the model. In Python the
two are wrapped by a single class, **`hypercube_lcn.LCN`**.

This is the opposite bet from the sibling projects. HypercubeEtalon,
HypercubeWTF, and HypercubeCascade all put a *frozen random*
hypercube stage in front of a small trained readout, and the point of
those experiments is how far fixed dynamics can carry a thin
classifier. This project asks instead: can the hypercube do better
when every weight in it is trained?

---

<p align="center">
  <strong>HypercubeAI ecosystem</strong><br/>
</p>

<p align="center">
  <a href="https://github.com/dliptak001/HypercubeCascade"><strong>HypercubeCascade</strong></a>
  &nbsp;·&nbsp;
  <a href="https://github.com/dliptak001/HypercubeCNN"><strong>HypercubeCNN</strong></a>
  &nbsp;·&nbsp;
  <a href="https://github.com/dliptak001/HypercubeESN"><strong>HypercubeESN</strong></a>
  &nbsp;·&nbsp;
  <a href="https://github.com/dliptak001/HypercubeEtalon"><strong>HypercubeEtalon</strong></a>
  &nbsp;·&nbsp;
  <a href="https://github.com/dliptak001/HypercubeHopfield"><strong>HypercubeHopfield</strong></a>
  &nbsp;·&nbsp;
  <a href="https://github.com/dliptak001/HypercubeLCN"><strong>HypercubeLCN</strong></a>
  &nbsp;·&nbsp;
  <a href="https://github.com/dliptak001/HypercubeWorldModel"><strong>HypercubeWorldModel</strong></a>
  &nbsp;·&nbsp;
  <a href="https://github.com/dliptak001/HypercubeWTF"><strong>HypercubeWTF</strong></a>
</p>

<p align="center">
  📄 Foundational paper:
  <a href="https://github.com/dliptak001/HypercubeLCN/blob/main/docs/Boolean_hypercubes_as_a_neural_substrate.pdf"><em>Boolean Hypercubes as a Neural Substrate</em></a>
  (D.&nbsp;C.&nbsp;Liptak, 2026)
</p>

HypercubeLCN is an experiment in the **HypercubeAI** project — our
quest to systematically re-implement classical neural architectures
on a Boolean hypercube topology instead of Euclidean grids or random
graphs. The central thesis is "topology-native intelligence": the
hypercube's algebraic structure (vertex-transitive symmetry, Hamming
geometry, bitwise addressing) can serve as a first-class
computational substrate.

- **A topology you don’t store** — the graph is specified: connectivity is
  implicit in the vertex indices; with a seed and a few config scalars the
  whole reservoir reconstructs mathematically.
- **Perfect homogeneity** — every vertex has the same degree and the same local
  world, so local dynamics mean the same thing everywhere — no structural
  favorites baked in by a random graph.
- **Cheap navigation** — each neighbor is a few bit operations on the vertex
  index, not a pointer chase through a stored edge list, so walks stay
  arithmetic and cache-friendly.

Each product in the family is a different architecture on that same
foundation.

---

## The LCN

A **locally connected network** is wired like a convolutional layer
— each unit reads only a small neighborhood — but where a CNN slides
one shared kernel across every position, an LCN lets every position
train its own private weights.

Here the hypercube supplies the neighborhoods. A vertex's neighbors
are the indices one bit-flip away, and at every depth each vertex
gathers from all of them at once. Each vertex owns a private weight
table at every depth — one weight for each neighbor and each field
that neighbor shows it — and shares nothing with any other vertex.
The one wrinkle is a lookback window: when a vertex reads from a
neighbor, it sees not just that neighbor's newest field but the last
few written (a configurable width, two to six). This acts as a short
skip connection and keeps the input visible to the early depths.

Training runs the forward pass's loops in reverse, and no depth is
spared: the gradient reaches every weight at every depth. Both passes
are short enough to read directly:
[Core.cpp](https://github.com/dliptak001/HypercubeLCN/blob/main/Core.cpp) and
[Training.cpp](https://github.com/dliptak001/HypercubeLCN/blob/main/Training.cpp).

---

## Raman baseline extraction (a vibrational spectroscopy application)

The benchmark is the one the sibling projects established: recover
the slow fluorescence background under sharp molecular peaks without
lifting the baseline into the bands or cutting trenches beneath them.
The dataset is 10,000 synthetic LiCoO₂ (lithium cobalt oxide)
training spectra and 2,000 validation spectra, scored as RMSE in raw
counts. The validation spectra are never trained on, but in the LCN
runs their score also picks which epoch's weights are kept
(restore-best), so the validation figures below are selection scores,
not fully held-out ones.

On this task the frozen-stage siblings — Etalon, WTF, and Cascade,
each feeding the same one-layer, one-channel readout — all landed on
one floor: 4.76 to 4.82 validation. The LCN, with a dim-11 cube
matched to the 2048-bin spectrum and every weight trained, scores
**1.98 training / 2.03 validation**.

![Validation extract, spectra 351 through 354](https://raw.githubusercontent.com/dliptak001/HypercubeLCN/main/examples/RamanBaseline/extracted_baselines.png)

Grey is the raw spectrum, red the true baseline, blue the extract. At
two counts of RMSE the residual is at the scale of the label's own
noise, and the red trace all but disappears under the blue. A second
experiment widens the cube to dim 12 so half the vertices serve as
free hidden units, and scores **1.64 / 1.69**. The write-ups are
[examples/RamanBaseline/](https://github.com/dliptak001/HypercubeLCN/blob/main/examples/RamanBaseline/README.md) and
[examples/RamanBaselineNarrowIO/](https://github.com/dliptak001/HypercubeLCN/blob/main/examples/RamanBaselineNarrowIO/README.md).

---

## Installation

Install a pre-built wheel from PyPI; no compiler needed:

```bash
pip install hypercube-lcn
```

```python
import hypercube_lcn as hl
print(hl.__version__)
```

The PyPI name is `hypercube-lcn`; the import name is `hypercube_lcn`.

Wheels cover Python 3.10–3.14 on:

- Windows (x64)
- Linux (x86_64, aarch64)
- macOS (x86_64, arm64)

NumPy is the only runtime dependency.

### From source

Building from source needs a full clone of the repository. The package
compiles `Core.cpp` and `Training.cpp`, which sit at the repository
root, outside `python/`.

You need Python 3.10+, a C++23 compiler, and CMake ≥ 3.20.

```bash
git clone https://github.com/dliptak001/HypercubeLCN.git
cd HypercubeLCN/python
pip install .
```

The steps for Windows with MinGW are in
[docs/Python_SDK.md](https://github.com/dliptak001/HypercubeLCN/blob/main/docs/Python_SDK.md#installation).

---

## Quick start

One sample is N numbers (`N = 2^dim`), one for each vertex. Number `v`
goes to vertex `v`.

Getting your data (an image, a spectrum) into those N numbers is your
job. You choose which vertex holds which piece, and that choice decides
which values are neighbors.

| Array | Shape |
|-------|-------|
| `fields` | `(count, N)` |
| `targets` | `(count, N)`, or `(count, k)` with k below N. A shorter target is compared with the first k vertices only. |

A toy regression: each target value is the mean of the input at that
vertex and at its neighbor across bit 0.

```python
import numpy as np
import hypercube_lcn as hl

dim = 6
N = 2**dim
rng = np.random.default_rng(0)
fields = rng.standard_normal((256, N)).astype(np.float32)
targets = 0.5 * (fields + fields[:, np.arange(N) ^ 1])

net = hl.LCN(dim=dim, gather_span=3,
             lr=1e-2, lr_min_frac=0.05, restore_best=True)
net.fit(fields, targets, epochs=40, batch_size=16, verbose=True)

prediction = net.forward(fields[0])   # (N,) float32
print(net)

net.save("model.pkl")
loaded = hl.LCN.load("model.pkl")
```

### Writing the loop yourself

`fit` runs the loop below. Write it yourself when you want your own
metric, a validation set, or early stopping:

```python
for epoch in range(epochs):
    net.set_epoch(epoch, epochs)          # this epoch's learning rate
    for start in range(0, count, batch_size):
        net.zero_grad()
        for i in range(start, start + batch_size):
            net.forward(fields[i])
            net.loss(targets[i])          # the error for this sample
            net.backward()                # adds its gradient to the batch's
        net.adam()                        # one step per batch
    net.observe(val_metric, epoch)        # lower is better
net.restore_best()
```

`fit` differs from this loop in three ways:

- It reshuffles the samples every epoch.
- It drops a tail that cannot fill a batch.
- The score it gives `observe` is the epoch's mean training loss.

---

## Features

- **One class.** `hypercube_lcn.LCN` runs the network, trains it, and
  saves and loads it.
- **`fit`.** One call trains on a sample set: shuffling, batching, the
  learning-rate decay, and keeping the best epoch.
- **Your own loop.** `zero_grad`, `forward`, `loss`, `backward`, `adam`
  and `set_epoch` are the same calls as the C++ library's.
- **Sizes.** dim 4 to 24, with `N = 2^dim` values per sample; `z_max`
  depths (default: dim); lookback `gather_span` 2 to 6.
- **Short targets.** A target shorter than N is compared with the first
  vertices only. The loss ignores the rest of the output.
- **Unbounded output.** The last depth writes its sum without tanh.
  For an output confined to (−1, 1), apply `np.tanh` yourself.
- **NumPy in and out.** Arrays are float32; other dtypes are converted.
  `net.weights` (settable) and `net.grad` are NumPy arrays.
- **Save and load.** `save` and `LCN.load` pickle the constructor
  arguments and the weights. Training state is not saved.

---

## Examples

The [Quick start](#quick-start) runs as it stands after
`pip install hypercube-lcn`.

One longer script is in the repository under
[`python/examples/`](https://github.com/dliptak001/HypercubeLCN/tree/main/python/examples).
pip does not install it.

| Script | What it does |
|--------|--------------|
| [synthetic_regression.py](https://github.com/dliptak001/HypercubeLCN/blob/main/python/examples/synthetic_regression.py) | Trains on a made-up task with `fit`, then scores samples it was not trained on |

```bash
# from a clone of HypercubeLCN, after: pip install hypercube-lcn
python python/examples/synthetic_regression.py
```

The data is made up to show the API. Its scores are not results.

---

## Documentation

| Doc | What it covers |
|-----|----------------|
| **[docs/Python_SDK.md](https://github.com/dliptak001/HypercubeLCN/blob/main/docs/Python_SDK.md)** | The Python reference: every method, array shapes, saving and loading |
| [docs/CPP_SDK.md](https://github.com/dliptak001/HypercubeLCN/blob/main/docs/CPP_SDK.md) | The C++ library |
| [Project README](https://github.com/dliptak001/HypercubeLCN#readme) | How the network works, and the Raman results in full |
| [examples/README.md](https://github.com/dliptak001/HypercubeLCN/blob/main/examples/README.md) | The C++ example programs and their datasets |

---

## Ecosystem

- **[HypercubeCascade](https://github.com/dliptak001/HypercubeCascade)**: both frozen stages in series + thin readout.
- **[HypercubeCNN](https://github.com/dliptak001/HypercubeCNN)**: cube-native conv stack with shared kernels.
- **[HypercubeESN](https://github.com/dliptak001/HypercubeESN)**: echo-state / reservoir computing on streams.
- **[HypercubeEtalon](https://github.com/dliptak001/HypercubeEtalon)**: frozen etalon transit + thin readout.
- **[HypercubeHopfield](https://github.com/dliptak001/HypercubeHopfield)**: Hopfield-style dynamics on the cube.
- **[HypercubeLCN](https://github.com/dliptak001/HypercubeLCN)**: the locally connected net, every weight trained.
- **[HypercubeWorldModel](https://github.com/dliptak001/HypercubeWorldModel)**: frozen WTF encoder + trained LCN predictor and decoder.
- **[HypercubeWTF](https://github.com/dliptak001/HypercubeWTF)**: frozen reservoir orbit + thin readout.

---

## License

Apache 2.0.

## Definitions

| Symbol / term | Meaning |
|---------------|---------|
| LCN | Locally Connected Network. Also the Python class, `hypercube_lcn.LCN`. |
| Core, Training | The two C++ classes the Python class wraps: the network, and its trainer. |
| dim | Hypercube dimension. Valid range [4, 24]. |
| N | Vertex count, `N = 2^dim`. |
| vertex | A cube address, an integer 0 .. N−1. Its neighbors are the dim addresses that differ from it in one bit. |
| field | N floats, one per vertex. Inputs, outputs and full-length targets are fields. |
| depth, z_max | A depth is one layer: every vertex computes a new value from its neighbors. A pass runs z_max of them. |
| lookback, gather_span | Each depth reads its neighbors' values from the last `gather_span` layers (2 to 6), not only the one before it. The input counts as one of them. |
| free hidden units | Vertices that carry neither input nor target: fed zeros, and ignored by the loss. |
| restore-best | Keeping the weights from the epoch with the lowest score, not the last epoch. |
| selection score | A score on data that also chose the model (here, the restore-best epoch), so it is slightly optimistic. |
| short target | A target with fewer than N values. It is compared with the first vertices only. |
