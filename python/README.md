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
hypercube: a deep feedforward neural network whose connections are the
cube's own edges.

The wiring is not new: it is the bit-flip pattern of Butterfly and
Kaleidoscope matrices.
[Prior work](#prior-work-butterfly-kaleidoscope-and-monarch-matrices)
explains what the LCN shares with them and where it differs.

HypercubeLCN is an experiment in the **HypercubeAI** project —
our quest to systematically re-implement classical neural architectures
on a Boolean hypercube topology instead of Euclidean grids or random
graphs. The central thesis is that the hypercube's algebraic structure
(vertex-transitive symmetry, Hamming geometry, bitwise addressing) can
serve as a first-class computational substrate.

## What it is for

It suits data where **every sample has the same length and each position
has its own meaning**, such as the wavelengths of a spectrum or the pixels
of a small grayscale image (up to 512 × 512).

Each value sits on its own vertex of the cube. A cube of dimension **dim**
has N = 2<sup>dim</sup> vertices, so dim 11 holds 2,048 values. A sample
that does not fill its cube leaves some vertices over: give those zeros.

Look elsewhere if:

- **Samples differ in length**, as text does.
- **A sample has more than 262,144 values.** That is dim 18, the largest cube
  the library takes.
- **You need a GPU.** This is processor code only.

Large cubes take patience. We have not trained one above dim 14. By our
estimate, 350 passes over 10,000 samples at dim 18 would take about a day on
eight threads.

## Main features

- **The reach of a dense network, with far fewer weights.** With the default
  number of layers, every output can depend on every input, as in a fully
  connected network. But at 2048 values a layer has about 47 times fewer
  weights than a dense one, even reading four earlier layers, and the gap
  grows with size.
- **Trains using little memory.** At dim 12, training takes about 14 MB in
  batches of 32. A fully connected MLP of the same width and depth would
  take about 2.4 GB.
  [Two-byte weights](#two-byte-weights) explains how.
- **Quick to train on a laptop.** 350 passes over 10,000 spectra take about
  2 minutes on eight threads.
- **Should suit an FPGA well.** The wiring is fixed and regular: a neighbor's
  address is the vertex's own with one bit flipped. Weights are 16-bit
  whole numbers, and the Raman network's take 1.1 MB, small enough for the
  on-chip memory of many FPGAs.
- **Little to set up.** NumPy is the only package it needs, and training has
  three settings.

## The LCN

A **locally connected network** is wired like a convolutional layer
— each unit reads only a small neighborhood — but where a CNN slides
one shared kernel across every position, an LCN lets every position
train its own private weights.

Here the hypercube supplies the neighborhoods. A vertex's neighbors
are the vertices whose numbers differ from its own in one bit, and at
every layer each vertex reads all of them. The values a layer writes, one
for each vertex, are called a **field**.

You choose which value goes on which vertex, and that decides which values
are neighbors. For a spectrum we use **Gray code order**, which keeps values
that are side by side in the spectrum connected on the cube.

Each layer has a **lookback**: a vertex reads its neighbors' values
not only from the layer just before it, but from the last few layers.
It works like a short skip connection.

Each vertex has its own weights at every layer: one for each neighbor
and each field it reads from that neighbor.

A vertex also reads its own value from each of those fields. This is
the **self-tap**. Here the weights are shared: each layer has one
trained number per field, and every vertex multiplies its own value by
that same number.

At each layer, every vertex multiplies each value it reads by its weight,
adds them up, and puts the sum through tanh. The last layer skips the tanh,
so the output is not confined to (−1, 1).

Each layer carries a value one step along the cube. By default there are as
many layers as the cube has dimensions, just enough for every input to reach
every output. Fewer can be plenty: the Raman network below has six layers at
dim 11, so each of its outputs can see 1,486 of the 2,048 inputs.

Training runs the same steps in reverse. The code is short enough to read:
[Core.cpp](https://github.com/dliptak001/HypercubeLCN/blob/main/Core.cpp),
[Training.cpp](https://github.com/dliptak001/HypercubeLCN/blob/main/Training.cpp)
and the inner loops they share,
[Kernels.h](https://github.com/dliptak001/HypercubeLCN/blob/main/Kernels.h).
It calls a layer a depth.

### Two-byte weights

Each neighbor weight is stored in **two bytes**, as a whole number from
−32767 to 32767. A trained **scale** turns it into the weight's value:
scale × stored / 32768. All vertices share one scale for each field a
layer reads across each bit.

Training works on the two bytes directly, with no float copy. A change is
often smaller than one step of the stored number, so it is rounded up or
down at random, with the odds set so that small changes add up correctly.

The optimizer keeps one more byte for each weight: the direction it has
been moving in. That makes **3 bytes for each weight, where float weights
with Adam need 12**. The gradient is used piece by piece and never stored.

**Training also saves every layer's output for the way back,** for each
sample in the batch. Those values take two bytes each. They are used only
to work out the gradient, so predictions are not affected.

**Memory needed:**

| dim | Input size (N) | To train, batches of 32 | To run |
|--:|--:|--:|--:|
| 8 | 256 | 0.5 MB | 0.14 MB |
| 10 | 1,024 | 2.7 MB | 0.85 MB |
| 12 | 4,096 | 14 MB | 4.8 MB |
| 14 | 16,384 | 68 MB | 26 MB |
| 16 | 65,536 | 328 MB | 136 MB |
| 18 | 262,144 | 1.6 GB | 0.7 GB |

What earlier work this builds on is in the
[project README](https://github.com/dliptak001/HypercubeLCN#two-byte-weights).

---

## Prior work: Butterfly, Kaleidoscope and Monarch matrices

Connecting position `v` to `v XOR (1 << a)` is the pattern of the fast
Fourier transform, and a well-known family of trainable matrices is built
on it:

- **Butterfly matrices**: [Dao et al., ICML 2019](https://arxiv.org/abs/1903.05895)
- **Kaleidoscope matrices**: [Dao et al., ICLR 2020](https://arxiv.org/abs/2012.14966)
- **Monarch matrices**: [Dao et al., ICML 2022](https://arxiv.org/abs/2204.00595)

Anyone who knows that work will see the LCN as a relative of it, and
it is one.

**What they share.** Both work on N = 2<sup>dim</sup> positions. Both connect
positions whose numbers differ in one bit. Both give every position
its own weights on what it reads from others.

**What the LCN does differently.** A Butterfly matrix is one large matrix
written as a product of dim sparse ones, called stages. It is a stand-in for
a dense weight matrix inside some other network. The LCN is the network
itself, and each layer does much more than a stage. A stage mixes across one
bit. An LCN layer mixes across all of them, looks back at several layers
before it, and applies a nonlinearity, all but the last. A network built from
Butterfly matrices gets one nonlinearity per matrix, after all dim stages.

| | Butterfly matrix | LCN |
|---|------------------|-----|
| What it is | One linear map, for use as a layer's weight matrix | A whole network |
| What one stage or layer reads | Each position reads itself and one partner, across one bit | Each vertex reads itself and all dim neighbors, across every bit |
| Weight on its own value | Each position has its own | One number per layer and field, shared by all vertices |
| Between stages or layers | Nothing. The stages multiply into a single matrix | tanh after every layer but the last |
| Earlier stages or layers | Not read | Read, through the lookback |
| Routes between two positions | Exactly one | Many. Two vertices h bits apart have h! shortest routes |
| Weights | About 2 × N × dim for the whole matrix | N × dim × lookback for each layer |

Kaleidoscope matrices are products of Butterfly matrices and their
transposes. Monarch matrices are products of two block-diagonal
matrices. Both are still single linear maps.

**How they compare.** We ran the LCN against Butterfly networks on three
tasks, using the Butterfly authors' own code for the matrix multiplication.
**The LCN won two of the three, and trained 49 to 59 times faster on both:**

| Task | | LCN | Butterfly |
|------|---|----:|----------:|
| Raman baselines | Average error | **1.489 counts** | 1.557 counts |
| | Training time | **1 min 52 s** | 1 h 51 min |
| Discrete cosine transform | Average error | **0.022** | 0.345 |
| | Training time | **41 s** | 34 min |

Both sides had about as many weights and trained for the same number of
epochs. To match the LCN's weights, the Butterfly was a chain of 12 matrices
on Raman and 20 on the cosine transform. The Raman win is narrow. On the
cosine transform the LCN's error is about 15 times smaller.

**When to use a Butterfly matrix instead.** Use one when a single matrix fits
the job exactly. The third task, the Walsh-Hadamard transform, is such a job:
one matrix learned the exact answer, while the LCN's average error was 0.024
with 20 times as many weights. A single matrix is also far smaller, about
45,000 weights at N = 2048 against 540,672 for the Raman network. And if you
need a GPU, Monarch matrices were designed for one.

The method, the charts and the training times are in the report,
[LCN vs Butterfly](https://github.com/dliptak001/HypercubeLCN/blob/main/docs/LCN_vs_Butterfly.md).

**What is not shown.** We have not run the LCN against Kaleidoscope or
Monarch matrices.

---

## Raman baseline extraction (a vibrational spectroscopy application)

The task is to recover the slow fluorescence background, the baseline,
under a spectrum's sharp molecular peaks. Polynomial fits and asymmetric
least squares follow the baseline where there are no peaks, then either
rise into the peaks or dip under them. In our own work on this same task,
ordinary convolutional networks failed the same way.

The dataset is 10,000 synthetic LiCoO₂ (lithium cobalt oxide)
training spectra and 2,000 validation spectra, scored as RMSE in raw
counts.

The LCN, with a dim-11 cube matched to the 2048-bin spectrum, scores
**1.38 training / 1.45 validation**. That is about a third the size of the
random noise in the spectra. We used the same validation spectra to choose
the settings, so new ones may score slightly worse.

In this dataset the random noise counts as part of the true baseline, and
the network learns to recover it too. So subtracting the extract from a
spectrum leaves pristine peaks.

Training takes **2 minutes 4 seconds**: all 350 epochs, on eight
threads of a laptop processor (Intel Core i9-13900HX).

The figure shows four validation spectra. Grey is the raw spectrum,
red the true baseline, blue the extract. The blue is drawn on top of
the red and covers it almost everywhere, so little red shows: where
you see only blue, the extract and the true baseline agree.

![Validation extract, spectra 351 through 354](https://raw.githubusercontent.com/dliptak001/HypercubeLCN/main/examples/RamanBaseline/extracted_baselines.png)

### Free units can help

In the run above the spectrum fills the cube: each of the 2048 vertices
carries one of its values. What happens when the cube has room to spare?

We put the same spectra on half of a dim-12 cube. The other 2048 vertices
are **free hidden units**. They get zeros as input and have no target, so
the network can use them for whatever helps it get the spectrum right.

It puts them to good use: the validation error falls from 1.45 to
**1.34**. The price is about twice the weights and twice the training
time, 3 minutes 55 seconds.

So if your data fills its cube, the next size up is worth a try.
The write-ups are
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
- Linux (x86_64, aarch64), with glibc 2.27 or later (2.26 on aarch64)
- macOS 15 or later (x86_64, arm64)

The x86_64 wheels for Linux and macOS need a processor with SSE4.2:
Intel from about 2009, AMD from 2011.

On a system these wheels do not cover, pip compiles the package from
source instead. That needs the tools listed under
[From source](#from-source).

NumPy is the only runtime dependency.

### From source

You need Python 3.10+, a C++23 compiler, and CMake ≥ 3.20.

When no wheel fits your system, `pip install hypercube-lcn` downloads
the source package and compiles it. The source package holds everything
it needs.

To build from a clone of the repository instead:

```bash
git clone https://github.com/dliptak001/HypercubeLCN.git
cd HypercubeLCN/python
pip install .
```

The steps for Windows with MinGW are in
[docs/Python_SDK.md](https://github.com/dliptak001/HypercubeLCN/blob/main/docs/Python_SDK.md#installation).

---

## Quick start

A toy regression: each target value is the mean of the input at that
vertex and at its neighbor across bit 0. Its inputs are made in the
range [−1, 1], so it needs no scaling.

```python
import numpy as np
import hypercube_lcn as hl

dim = 7
N = 2**dim
rng = np.random.default_rng(0)
fields = rng.uniform(-1, 1, (256, N)).astype(np.float32)
targets = 0.5 * (fields + fields[:, np.arange(N) ^ 1])

net = hl.LCN(dim=dim, gather_span=3,
             lr=1e-2, lr_min_frac=0.01)
net.fit(fields, targets, epochs=40, batch_size=16, verbose=True)

prediction = net.forward(fields[0])   # (N,) float32
print(net)

net.save("model.pkl")
loaded = hl.LCN.load("model.pkl")
```

### Using your own data

One sample is N numbers, one for each vertex. Number `v` goes to vertex `v`.

| Array | Shape |
|-------|-------|
| `fields` | `(count, N)`. **Every value must be in [−1, 1].** |
| `targets` | `(count, N)`, or `(count, k)` with k below N. A shorter target is compared with the first k vertices only. |

**You must scale your data yourself.** `LCN` does not scale, clip or
check it. Scale the inputs into [−1, 1] and the targets to match, and
convert the output of `forward` back to your own units:

```python
scale = np.abs(fields).max()
net.fit(fields / scale, targets / scale, epochs=40, batch_size=16)
out = net.forward(x / scale) * scale     # x is a new sample; back in your own units
```

**You also choose which vertex holds which value,** and that decides which
values are neighbors. For a spectrum or any other series, Gray code order is
a good start.
[Placing your data](https://github.com/dliptak001/HypercubeLCN/blob/main/docs/Python_SDK.md#placing-your-data)
shows how, in a few lines.

### Writing the loop yourself

`fit` runs the loop below. Write it yourself when you want your own
metric, a validation set, or early stopping:

```python
for epoch in range(epochs):
    net.set_epoch(epoch, epochs)          # this epoch's learning rate
    for start in range(0, count, batch_size):
        stop = start + batch_size
        net.step(fields[start:stop], targets[start:stop])  # one batch
```

`fit` differs from this loop in two ways:

- It reshuffles the samples every epoch.
- It drops a tail that cannot fill a batch.

---

## The package at a glance

- **One class.** `hypercube_lcn.LCN` runs the network, trains it, and
  saves and loads it.
- **`fit`.** One call trains on a sample set: shuffling, batching, and
  the learning-rate decay.
- **Your own loop.** `step` trains on one batch, and `set_epoch` sets
  the learning rate.
- **Threads.** `threads=4` trains and runs on four.
- **Few settings.** Training has three: `lr`, `lr_min_frac` and
  `lr_decay_epochs`.
- **Sizes.** dim 7 to 18, with N = 2<sup>dim</sup> values per sample; `z_max`
  layers (default: dim); lookback `gather_span` 2 to 6.
- **Inputs in [−1, 1], required.** You scale the inputs and targets, and
  convert the outputs back. Nothing is scaled or checked for you.
- **Short targets.** A target shorter than N is compared with the first
  vertices only. The loss ignores the rest of the output.
- **Unbounded output.** The last layer writes its sum without tanh.
  For an output confined to (−1, 1), apply `np.tanh` yourself.
- **NumPy in and out.** Fields are float32; other dtypes are converted.
  `net.weights` (int16) and `net.shared` (float32) are the whole network;
  `net.load_weights` replaces it.
- **Save and load.** `save` and `LCN.load` pickle the constructor
  arguments and the network. Training state is not saved.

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

To run it, download the repository, install the package, and start the
script:

```bash
git clone https://github.com/dliptak001/HypercubeLCN.git
cd HypercubeLCN
pip install hypercube-lcn
python python/examples/synthetic_regression.py
```

The data is made up to show the API. Its scores are not results.

---

## Documentation

| Doc | What it covers |
|-----|----------------|
| **[docs/Python_SDK.md](https://github.com/dliptak001/HypercubeLCN/blob/main/docs/Python_SDK.md)** | The Python reference: every method, array shapes, saving and loading |
| [docs/CPP_SDK.md](https://github.com/dliptak001/HypercubeLCN/blob/main/docs/CPP_SDK.md) | The C++ library |
| [LCN vs Butterfly report](https://github.com/dliptak001/HypercubeLCN/blob/main/docs/LCN_vs_Butterfly.md) | The LCN and Butterfly networks run side by side on three tasks |
| [Project README](https://github.com/dliptak001/HypercubeLCN#readme) | The project as a whole, C++ included |
| [Raman example](https://github.com/dliptak001/HypercubeLCN/blob/main/examples/RamanBaseline/README.md) | The Raman results in full, with the settings and the data |
| [examples/README.md](https://github.com/dliptak001/HypercubeLCN/blob/main/examples/README.md) | The C++ example programs and their datasets |

---

## Ecosystem

- **[HypercubeCascade](https://github.com/dliptak001/HypercubeCascade)**: both frozen stages in series + thin readout.
- **[HypercubeCNN](https://github.com/dliptak001/HypercubeCNN)**: cube-native conv stack with shared kernels.
- **[HypercubeESN](https://github.com/dliptak001/HypercubeESN)**: echo-state / reservoir computing on streams.
- **[HypercubeEtalon](https://github.com/dliptak001/HypercubeEtalon)**: frozen etalon transit + thin readout.
- **[HypercubeHopfield](https://github.com/dliptak001/HypercubeHopfield)**: Hopfield-style dynamics on the cube.
- **[HypercubeLCN](https://github.com/dliptak001/HypercubeLCN)**: the locally connected net, with trained weights.
- **[HypercubeWorldModel](https://github.com/dliptak001/HypercubeWorldModel)**: frozen WTF encoder + trained LCN predictor and decoder.
- **[HypercubeWTF](https://github.com/dliptak001/HypercubeWTF)**: frozen reservoir orbit + thin readout.

---

## License

Apache 2.0.

## Definitions

| Symbol / term | Meaning |
|---------------|---------|
| LCN | Locally Connected Network. Also the Python class, `hypercube_lcn.LCN`. |
| dim | Hypercube dimension. Valid range [7, 18]. |
| N | Vertex count, N = 2<sup>dim</sup>. |
| vertex | A cube address, an integer 0 .. N−1. Its neighbors are the dim addresses that differ from it in one bit. |
| field | N floats, one per vertex. Inputs, outputs and full-length targets are fields. |
| layer, depth, z_max | A layer is one step in which every vertex computes a new value from its neighbors and itself. The code calls it a depth; `z_max` is how many there are. |
| Gray code order | Value i goes on vertex `i XOR (i >> 1)`. Values that are side by side then land on neighboring vertices. |
| lookback, gather_span | Each layer reads values from the last `gather_span` layers (2 to 6), not only the one before it. The input counts as one of them. |
| self-tap | Each vertex's read of its own value, from every field in the lookback. Its weights, one number per layer and field, are shared by all vertices. |
| scale | A trained number that turns stored weights into their values. All vertices share one per layer, bit and field. |
| `lr`, `lr_min_frac`, `lr_decay_epochs` | The learning rate training starts at, the fraction of it that training ends at, and how many epochs the fall takes. 0 means the whole run. |
| `net.shared` | The scales and the self-tap numbers together. |
| Butterfly matrix, stage | Prior work related to this network: one large matrix written as a product of dim sparse matrices, the stages. Each stage mixes pairs of positions that differ in one bit. |
| v, a, h | A vertex's number, the bit of it that is flipped, and how many bits two vertices differ in. |
| baseline | The slow fluorescence background under a Raman spectrum's peaks. |
| free hidden units | Vertices that carry neither input nor target: fed zeros, and ignored by the loss. |
