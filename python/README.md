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

## What it is for

It suits data where **every sample has the same length and each position
has its own meaning**, such as the wavelengths of a spectrum. The length is
a power of two, from 128 to 16,777,216 values; shorter samples are padded.
Shown in this repository:

| Data | Task | Result |
|------|------|--------|
| Spectra, 2048 values | [Raman baseline extraction](https://github.com/dliptak001/HypercubeLCN/blob/main/examples/RamanBaseline/README.md) | Validation error 1.45 raw counts, or 1.33 with [a larger cube](https://github.com/dliptak001/HypercubeLCN/blob/main/examples/RamanBaselineNarrowIO/README.md) |
| Small images | [MNIST digits](https://github.com/dliptak001/HypercubeLCN/blob/main/examples/mnist/README.md) | 99.32 % test accuracy |
| Signals, 1,024 values | [Learning a cosine transform](https://github.com/dliptak001/HypercubeLCN/blob/main/examples/dct/README.md) from examples | Error 0.0013, where 1.0 means nothing was learned |

By the same reasoning it should suit other measurements taken on a fixed
axis: infrared or mass spectra, chromatograms, readings from a fixed set of
sensors, and signals cut to a fixed length. The tasks would be removing
noise or background, correcting an instrument, or predicting one curve
from another.

Look elsewhere if:

- **Samples differ in length**, as text does.
- **You need a GPU.** This is processor code only.

## Main features

- **The reach of a dense network, with far fewer weights.** With the default
  number of layers, every output can depend on every input, as in a fully
  connected network. But at 2048 values a layer has about 47 times fewer
  weights than a dense one, even reading four earlier layers, and the gap
  grows with size.
- **Two bytes for each weight, in training too.** Training adds one more
  byte for each weight, which remembers the direction the weight has been
  moving in. That is 3 bytes in all, where float weights with Adam need 12:
  4 for the weight and 8 for Adam's two running averages.
  [Two-byte weights](#two-byte-weights) has the details, and the memory
  needed at dim 8 to 18.
- **Quick to train on a laptop.** 350 passes over 10,000 spectra take about
  2 minutes on eight threads. The result is the same for any number of
  threads.
- **Should suit an FPGA well.** The wiring is fixed and regular: a neighbor's
  address is the vertex's own with one bit flipped. Weights are 16-bit
  whole numbers, and the Raman network's take 1.1 MB, small enough for the
  on-chip memory of many FPGAs.
- **Little to set up.** NumPy is the only package it needs, and training has
  three settings.

## How it is built

Each layer has a **lookback**: a vertex reads its neighbors' values
not only from the layer just before it, but from the last few layers
(two to six).

It is built from two core classes.

The **Core** class is the network. It owns the weights and runs the
forward pass: one field in, one field out.

The **Training** class runs that same pass in reverse and steps the
weights of every layer, one batch at a time.

That is the whole architecture. There is no preprocessor, no
reservoir, no separate readout — the cube is the model. In Python the
two are wrapped by a single class, **`hypercube_lcn.LCN`**.

The wiring is not new: it is the bit-flip pattern of Butterfly and
Kaleidoscope matrices.
[Prior work](#prior-work-butterfly-kaleidoscope-and-monarch-matrices)
says what the LCN shares with them and where it differs.

This is the opposite bet from the sibling projects. HypercubeEtalon,
HypercubeWTF, and HypercubeCascade all put a *frozen random*
hypercube stage in front of a small trained readout, and the point of
those experiments is how far fixed dynamics can carry a thin
classifier. This project asks instead: can the hypercube do better
when its own weights are trained?

---

HypercubeLCN is an experiment in the **HypercubeAI** project —
our quest to systematically re-implement classical neural architectures
on a Boolean hypercube topology instead of Euclidean grids or random
graphs. The central thesis is the hypercube's algebraic structure
(vertex-transitive symmetry, Hamming geometry, bitwise addressing) can
serve as a first-class computational substrate.

---

## The LCN

A **locally connected network** is wired like a convolutional layer
— each unit reads only a small neighborhood — but where a CNN slides
one shared kernel across every position, an LCN lets every position
train its own private weights.

Here the hypercube supplies the neighborhoods. A vertex's neighbors
are the vertices whose numbers differ from its own in one bit, and at
every layer each vertex reads all of them. Each vertex has its own
weights at every layer: one for each neighbor and each field it reads
from that neighbor.

A vertex also reads its own value from each of those fields. This is
the **self-tap**. Here the weights are shared: each layer has one
trained number per field, and every vertex multiplies its own value by
that same number.

The lookback means a vertex reads not just each neighbor's newest
value but its last few. It works like a short skip connection.

Training runs the forward pass in reverse and updates the weights at
every layer. Both passes are short enough to read directly:
[Core.cpp](https://github.com/dliptak001/HypercubeLCN/blob/main/Core.cpp) and
[Training.cpp](https://github.com/dliptak001/HypercubeLCN/blob/main/Training.cpp). The code calls a layer a depth.

### Two-byte weights

Each neighbor weight is stored in **two bytes**, as a whole number from
−32767 to 32767. A trained **scale** turns it into the weight's value:
scale × stored / 32768. All vertices share one scale for each field a
layer reads across each bit.

Training works on those two bytes directly:

- **There is no float copy of the weights.** A change is often much
  smaller than one step of the stored number. It is rounded up or down at
  random, with the odds set so that small changes add up correctly.
- **The gradient is never stored.** Each small piece of it is worked out,
  used and dropped.
- **The optimizer keeps one byte for each weight:** the direction the weight
  has been moving in. Adam keeps two floats for each weight, which is eight
  bytes. The optimizer also keeps four floats for each vertex and layer.

That makes **3 bytes for each weight in training**, 2 for the weight and 1
for its direction, **where float weights with Adam need 12**. Running the
network takes 2 instead of 4.

The tables show the weights and everything else apart. The weights shrink
to a quarter in training and to half when running. The fields, the values
at every vertex for every sample in the batch, are floats either way, so
the totals shrink by less. On small cubes the fields are the larger part.

**Training,** in batches of 32:

<table>
<tr><td colspan="3" align="center"><b>Network</b></td><td colspan="2" align="center"><b>Weights only</b></td><td colspan="3" align="center"><b>Everything, in training</b></td></tr>
<tr><td align="center"><b>dim</b></td><td align="center"><b>N</b></td><td align="center"><b>Weights</b></td><td align="center"><b>Float,<br>12 bytes each</b></td><td align="center"><b>Two-byte,<br>3 bytes each</b></td><td align="center"><b>Batch's fields</b></td><td align="center"><b>Total,<br>float</b></td><td align="center"><b>Total,<br>two-byte</b></td></tr>
<tr><td align="right">8</td><td align="right">256</td><td align="right">65,536</td><td align="right">0.79 MB</td><td align="right"><b>0.20 MB</b></td><td align="right">0.46 MB</td><td align="right">1.2 MB</td><td align="right"><b>0.71 MB</b></td></tr>
<tr><td align="right">10</td><td align="right">1,024</td><td align="right">409,600</td><td align="right">4.9 MB</td><td align="right"><b>1.2 MB</b></td><td align="right">2.1 MB</td><td align="right">7.0 MB</td><td align="right"><b>3.6 MB</b></td></tr>
<tr><td align="right">12</td><td align="right">4,096</td><td align="right">2,359,296</td><td align="right">28.3 MB</td><td align="right"><b>7.1 MB</b></td><td align="right">9.4 MB</td><td align="right">37.8 MB</td><td align="right"><b>17.6 MB</b></td></tr>
<tr><td align="right">14</td><td align="right">16,384</td><td align="right">12,845,056</td><td align="right">154 MB</td><td align="right"><b>38.5 MB</b></td><td align="right">41.9 MB</td><td align="right">196 MB</td><td align="right"><b>85.9 MB</b></td></tr>
<tr><td align="right">16</td><td align="right">65,536</td><td align="right">67,108,864</td><td align="right">805 MB</td><td align="right"><b>201 MB</b></td><td align="right">185 MB</td><td align="right">990 MB</td><td align="right"><b>407 MB</b></td></tr>
<tr><td align="right">18</td><td align="right">262,144</td><td align="right">339,738,624</td><td align="right">4,077 MB</td><td align="right"><b>1,019 MB</b></td><td align="right">805 MB</td><td align="right">4,883 MB</td><td align="right"><b>1,907 MB</b></td></tr>
</table>

The two-byte total also has the optimizer's four floats for each vertex
and layer, 75.5 MB at dim 18. The fields grow with the batch: batches of 8
need a quarter as much. Keeping the best epoch (`restore_best`) adds 2
bytes for each weight, or 4 with float weights.

**Running,** 16 or more samples in a call:

<table>
<tr><td></td><td colspan="2" align="center"><b>Weights only</b></td><td colspan="3" align="center"><b>Everything, when running</b></td></tr>
<tr><td align="center"><b>dim</b></td><td align="center"><b>Float,<br>4 bytes each</b></td><td align="center"><b>Two-byte,<br>2 bytes each</b></td><td align="center"><b>Fields for 16 samples</b></td><td align="center"><b>Total,<br>float</b></td><td align="center"><b>Total,<br>two-byte</b></td></tr>
<tr><td align="right">8</td><td align="right">0.26 MB</td><td align="right"><b>0.13 MB</b></td><td align="right">0.08 MB</td><td align="right">0.35 MB</td><td align="right"><b>0.22 MB</b></td></tr>
<tr><td align="right">10</td><td align="right">1.6 MB</td><td align="right"><b>0.82 MB</b></td><td align="right">0.33 MB</td><td align="right">2.0 MB</td><td align="right"><b>1.2 MB</b></td></tr>
<tr><td align="right">12</td><td align="right">9.4 MB</td><td align="right"><b>4.7 MB</b></td><td align="right">1.3 MB</td><td align="right">10.8 MB</td><td align="right"><b>6.0 MB</b></td></tr>
<tr><td align="right">14</td><td align="right">51.4 MB</td><td align="right"><b>25.7 MB</b></td><td align="right">5.3 MB</td><td align="right">56.7 MB</td><td align="right"><b>31.0 MB</b></td></tr>
<tr><td align="right">16</td><td align="right">268 MB</td><td align="right"><b>134 MB</b></td><td align="right">21.2 MB</td><td align="right">290 MB</td><td align="right"><b>155 MB</b></td></tr>
<tr><td align="right">18</td><td align="right">1,359 MB</td><td align="right"><b>679 MB</b></td><td align="right">84.9 MB</td><td align="right">1,444 MB</td><td align="right"><b>764 MB</b></td></tr>
</table>

All figures are calculated, not measured, for `z_max` = dim and a lookback
of 4, and leave out your own data. "Float weights" is the same network with
4-byte weights, trained by Adam. 1 MB is 1,000,000 bytes.

**Speed.** A forward pass reads half as many bytes of weights, and
training moves a quarter as many, counting what the optimizer keeps. At dim
11 and 12, where the examples run, that has not made training clearly
faster: it takes about as long as with float weights. Larger cubes have
not been compared.

How the scores compare, and what earlier work this builds on, is in the
[project README](https://github.com/dliptak001/HypercubeLCN#two-byte-weights).

---

## Prior work: Butterfly, Kaleidoscope and Monarch matrices

The wiring in this network is not new. Connecting position `v` to
`v XOR (1 << a)` is the pattern of the fast Fourier transform, and a
well-known family of trainable structured matrices is built on it:

- **Butterfly matrices**: [Dao et al., ICML 2019](https://arxiv.org/abs/1903.05895)
- **Kaleidoscope matrices**: [Dao et al., ICLR 2020](https://arxiv.org/abs/2012.14966)
- **Monarch matrices**: [Dao et al., ICML 2022](https://arxiv.org/abs/2204.00595)

Anyone who knows that work will see the LCN as a relative of it, and
it is one. This section says what the two share, where they part, and
how they compare when run side by side.

**What they share.** Both work on N = 2<sup>dim</sup> positions. Both connect
positions whose numbers differ in one bit. Both give every position
its own weights on what it reads from others.

**Where they part.** A Butterfly matrix is one large matrix written as
a product of dim sparse ones, called stages. It is a cheap stand-in
for a dense weight matrix inside some other network. The LCN is the
network itself.

| | Butterfly matrix | LCN |
|---|------------------|-----|
| What it is | One linear map, for use as a layer's weight matrix | A whole network |
| What one stage reads | Each position reads itself and one partner, across one bit | Each vertex reads itself and all dim neighbors, across every bit |
| Weight on its own value | Each position has its own | One number per layer and field, shared by all vertices |
| Between stages | Nothing. The stages multiply into a single matrix | tanh after every layer but the last |
| Earlier stages | Not read | Read, through the lookback |
| Routes between two positions | Exactly one | Many. Two vertices h bits apart have h! shortest routes |
| Weights | About 2 × N × dim for the whole matrix | N × dim × lookback for each layer, plus (dim + 1) × lookback shared numbers |

Kaleidoscope matrices are products of Butterfly matrices and their
transposes. Monarch matrices are products of two block-diagonal
matrices. Both are still single linear maps.

**What it costs.** The LCN is the more expensive of the two. A
Butterfly matrix at N = 2048 has about 45,000 weights. The Raman
dim-11 network has 540,960, which is 12 times as many. The LCN is not
a cheaper way to do a Butterfly matrix's job. It is also CPU code,
where Monarch matrices were designed to run well on GPUs.

**What we claim.** Not the wiring. The claim is the network built on
it. A network that uses Butterfly matrices applies its nonlinearity
once per matrix, after all dim stages. The LCN applies one after every
stage, mixes every bit at every stage, and lets each stage read the
ones before it.

**How they compare.** We ran the LCN against Butterfly networks on
three tasks, using the Butterfly authors' own code for the matrix
multiplication:

- **Raman baselines**: a narrow win for the LCN, at about the same
  weight count. Its average error was 4.3 % lower.
- **Discrete cosine transform**: a clear win for the LCN, at about the
  same weight count. Its average error was 0.022, against 0.345. The
  values were reordered to suit the hypercube wiring.
- **Walsh-Hadamard transform**: a clear win for the Butterfly. A single
  matrix learned the exact answer. The LCN's average error was 0.024, with
  20 times as many weights.

The method, the charts and the training times are in the report,
[LCN vs Butterfly](https://github.com/dliptak001/HypercubeLCN/blob/main/docs/LCN_vs_Butterfly.md).

**What is not shown.** We have not run the LCN against Kaleidoscope or
Monarch matrices.

---

## Raman baseline extraction (a vibrational spectroscopy application)

The benchmark is the one the sibling projects established: recover
the slow fluorescence background, the baseline, under a spectrum's
sharp molecular peaks. Polynomial fits, asymmetric least squares and
ordinary convolutional networks follow the baseline where there are no
peaks, then either rise into the peaks or dip under them.

The dataset is 10,000 synthetic LiCoO₂ (lithium cobalt oxide)
training spectra and 2,000 validation spectra, scored as RMSE in raw
counts.

The LCN, with a dim-11 cube matched to the 2048-bin spectrum and
trained weights, scores **1.38 training / 1.45 validation**.

The extract recovers not only the baseline but the spectrum's random
noise along with it, so subtracting it from a spectrum leaves pristine
peaks.

Training takes **2 minutes 4 seconds**: all 350 epochs, on eight
threads of a laptop processor (Intel Core i9-13900HX).

The figure shows four validation spectra. Grey is the raw spectrum,
red the true baseline, blue the extract. The blue is drawn on top of
the red and covers it almost everywhere, so little red shows: where
you see only blue, the extract and the true baseline agree.

![Validation extract, spectra 351 through 354](https://raw.githubusercontent.com/dliptak001/HypercubeLCN/main/examples/RamanBaseline/extracted_baselines.png)

A second experiment runs a dim-12 cube, so that half the vertices
carry neither input nor target (free hidden units). It scores
**1.25 / 1.33** and trains in **3 minutes 55 seconds**. The write-ups
are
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

One sample is N numbers (N = 2<sup>dim</sup>), one for each vertex. Number `v`
goes to vertex `v`.

Getting your data (an image, a spectrum) into those N numbers is your
job. You choose which vertex holds which piece, and that choice decides
which values are neighbors.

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
out = net.forward(x / scale) * scale     # back in your own units
```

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
             lr=1e-2, lr_min_frac=0.01, restore_best=True)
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
        stop = start + batch_size
        net.step(fields[start:stop], targets[start:stop])  # one batch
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
- **Your own loop.** `step` trains on one batch, and `set_epoch` sets
  the learning rate.
- **Threads.** `threads=4` trains and runs on four. The results are the
  same for any number.
- **Low memory.** A weight takes 2 bytes. Training takes 3 for each
  weight, plus the batch's own fields. See
  [Two-byte weights](#two-byte-weights).
- **Few settings.** Training has three: `lr`, `lr_min_frac` and
  `lr_decay_epochs`, plus a switch to keep the best epoch.
- **Sizes.** dim 7 to 24, with N = 2<sup>dim</sup> values per sample; `z_max`
  depths (default: dim); lookback `gather_span` 2 to 6.
- **Inputs in [−1, 1], required.** You scale the inputs and targets, and
  convert the outputs back. Nothing is scaled or checked for you.
- **Short targets.** A target shorter than N is compared with the first
  vertices only. The loss ignores the rest of the output.
- **Unbounded output.** The last depth writes its sum without tanh.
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
| [Project README](https://github.com/dliptak001/HypercubeLCN#readme) | How the network works, and the Raman results in full |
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
| Core, Training | The two C++ classes the Python class wraps: the network, and its trainer. |
| dim | Hypercube dimension. Valid range [7, 24]. |
| N | Vertex count, N = 2<sup>dim</sup>. |
| vertex | A cube address, an integer 0 .. N−1. Its neighbors are the dim addresses that differ from it in one bit. |
| field | N floats, one per vertex. Inputs, outputs and full-length targets are fields. |
| layer, depth, z_max | A layer is one step in which every vertex computes a new value from its neighbors and itself. The code calls it a depth; `z_max` is how many there are. |
| lookback, gather_span | Each depth reads values from the last `gather_span` layers (2 to 6), not only the one before it. The input counts as one of them. |
| self-tap | Each vertex's read of its own value, from every field in the lookback. Its weights, one number per layer and field, are shared by all vertices. |
| scale | A trained number that turns stored weights into their values. All vertices share one per layer, bit and field. |
| shared numbers | The scales and the self-tap numbers together: `net.shared`. |
| Butterfly matrix, stage | Prior work related to this network: one large matrix written as a product of dim sparse matrices, the stages. Each stage mixes pairs of positions that differ in one bit. |
| free hidden units | Vertices that carry neither input nor target: fed zeros, and ignored by the loss. |
| short target | A target with fewer than N values. It is compared with the first vertices only. |
