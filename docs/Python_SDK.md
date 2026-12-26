# HypercubeLCN Python SDK

HypercubeLCN is a **locally connected network on a Boolean hypercube**:
a deep feedforward network in which each vertex is wired only to its
neighbors on the cube and to itself, and the weights are trained.

> **REQUIRED: YOU MUST SCALE EVERY INPUT VALUE TO [−1, 1].**
>
> **This is the caller's responsibility. The package does not do it for
> you.** It does not scale, clip or check anything. Inputs outside the
> range raise no error and no warning. The network can then learn poorly,
> with nothing to tell you why.
>
> - **Before training,** scale the inputs into [−1, 1], and scale the
>   targets to match.
> - **Before every forward pass on new data,** scale it the same way as
>   the training data. It must also land in [−1, 1].
> - **After a forward pass,** convert the output back to your own units.
>
> How to do it: [Scaling your inputs](#scaling-your-inputs-required).

Each layer has a **lookback**: a vertex reads its neighbors' values not
only from the layer just before it, but from the last few layers. How
many is the `gather_span` setting, from 2 to 6. The first few layers do
not have that many to look back at, so some of their weights read only
zeros, and training never changes those.

Each vertex has its own weights for its neighbors' values. It also reads
its own value from those same layers (the **self-tap**), through one
trained number per depth and lookback step that all vertices share.

**A weight is stored in two bytes,** as a whole number from −32767 to
32767. All vertices share one trained **scale** for each depth, axis and
lookback step, and the weight's value is scale × stored / 32768.

**Training works on those two bytes directly.** There is no float copy of
the weights, and the gradient is never stored. Training takes 3 bytes for
each weight in all: 2 for the weight and 1 for the direction it has been
moving in. Float weights with Adam need 12. [Memory](#memory) has a table
for dim 8 to 18.

The package is one class, `LCN`. It runs the network, trains it, and
saves and loads it.

The C++ library: **[CPP_SDK.md](CPP_SDK.md)**.  
Package overview: **[python/README.md](../python/README.md)**.

## Contents

- [Installation](#installation)
- [Quick start](#quick-start)
- [API reference](#api-reference)
- [Input data layout](#input-data-layout)
  - [**Scaling your inputs (required)**](#scaling-your-inputs-required)
- [Error handling](#error-handling)
- [Model persistence](#model-persistence)
- [Dependencies](#dependencies)

## Installation

### From PyPI (preferred)

Pre-built wheels; no compiler needed:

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
- Linux (x86_64, aarch64), with glibc 2.27 or later (2.26 on aarch64)
- macOS 15 or later (x86_64, arm64)

The x86_64 wheels for Linux and macOS need a processor with SSE4.2:
Intel from about 2009, AMD from 2011.

On a system these wheels do not cover, pip compiles the package from
source instead. That needs the tools listed under
[From source](#from-source).

NumPy is the only runtime dependency.

### From source

Requirements:

- Python 3.10+
- A C++23 compiler: GCC 13+, Clang 17+, or MSVC 2022+
- CMake 3.20+
- scikit-build-core, pybind11, NumPy

There are two ways to build.

**From PyPI.** When no wheel fits your system, `pip install
hypercube-lcn` downloads the source package and compiles it. The source
package holds everything it needs. To compile even where a wheel
exists:

```bash
pip install --no-binary hypercube-lcn hypercube-lcn
```

A package compiled this way is tuned for the processor it was built on, and
may crash on an older one. To build one for other machines, add
`-C cmake.define.HYPERCUBE_ARCH=x86-64-v2` to the `pip install` command, or
`=none` on ARM. The wheels on PyPI are not tuned to one machine.

**From a clone of the repository.**

```bash
git clone https://github.com/dliptak001/HypercubeLCN.git
cd HypercubeLCN/python
pip install .
```

On Windows with MinGW (e.g. CLion toolchain), put the folders that hold
`g++.exe`, `cmake.exe` and `ninja.exe` on `PATH`:

```powershell
pip install scikit-build-core pybind11 numpy
$env:PATH = "C:\path\to\mingw\bin;C:\path\to\cmake\bin;C:\path\to\ninja;" + $env:PATH
$env:CMAKE_GENERATOR = "Ninja"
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

Longer demos are in the repository under
[`python/examples/`](../python/examples/README.md). They are not part of
the wheel. From the root of a clone:

```bash
pip install hypercube-lcn   # or: pip install ./python
python python/examples/synthetic_regression.py
```

## Quick start

A toy regression: each target value is the mean of the input at that
vertex and at its neighbor across bit 0.

```python
import numpy as np
import hypercube_lcn as hl

dim = 7
N = 1 << dim
rng = np.random.default_rng(0)
fields = rng.uniform(-1, 1, (256, N)).astype(np.float32)   # MUST be in [-1, 1]
targets = (0.5 * (fields + fields[:, np.arange(N) ^ 1])).astype(np.float32)

net = hl.LCN(dim=dim, gather_span=3,
             lr=1e-2, lr_min_frac=0.01)
net.fit(fields, targets, epochs=40, batch_size=16, verbose=True)

prediction = net.forward(fields[0])   # (N,) float32; new inputs MUST be in [-1, 1] too
predictions = net.forward(fields)     # (256, N): many at once is much faster
```

### Writing the loop yourself

`fit` runs the loop below. Write it yourself when you want your own
metric, a validation set, or early stopping. `fields` here, and any
validation inputs you add, must already be scaled to [−1, 1] by you:

```python
for epoch in range(epochs):
    net.set_epoch(epoch, epochs)          # this epoch's learning rate
    for start in range(0, count, batch_size):
        stop = start + batch_size
        net.step(fields[start:stop], targets[start:stop])  # one batch
```

`fit` differs from this loop in two ways:

- It reshuffles the samples every epoch.
- It drops a tail that cannot fill a batch. A sample set smaller than
  one batch is used whole.

Training ends with the weights of the last epoch. With a learning rate
that falls to near zero, as here, that is nearly always as good as any
epoch before it. To keep an earlier epoch, copy `weights` and `shared`
yourself and give them back to `load_weights`. The copy costs 2 bytes for
each weight.

Calling `fit` again continues from the current weights and optimizer
state, and starts the learning-rate schedule over. Call `reset` first to
clear the optimizer state.

Two rules the loop follows, which nothing enforces:

- **Scale every input to [−1, 1] yourself.** Nothing does it for you.
- Call `set_epoch` at the start of every epoch.

### Threads

Give the constructor a number of `threads`, and `fit`, `step` and
`forward` run on that many:

```python
net = hl.LCN(dim=11, gather_span=4, threads=4)
```

- **The results are the same for any number of threads,** bit for bit,
  on the same machine.
- **More threads need no more memory.** They share out the vertices, not
  the samples.
- **Small cubes use fewer.** A cube of dim 8 or less runs on one thread,
  and larger ones on at most N / 128. `net.threads` says how many are in
  use.

Python's global interpreter lock is released while the network works, so
your other Python threads keep running. One network must not be used from
two threads at once.

On Linux, a network with more than one thread does not work in a process
made by `fork` after the network was built. Build or load it in the new
process.

### Memory

Training takes 3 bytes for each weight: 2 for the weight and 1 for the
direction it has been moving in. On top of that come:

- 4 × z_max × N floats for the usual sizes of errors and values
- the batch's own fields. Each sample takes gather_span + 1 fields of N
  floats, and z_max − 1 fields of N two-byte numbers

A network that only runs `forward` needs the 2 bytes for each weight, plus
the fields of up to 16 samples.

**The batch's fields take less too.** Training has to save what every layer
wrote, at every vertex and for every sample, until the way back. It saves
each of those values in two bytes, rounded to the nearest step of 1/32767.
Only the layers in use, the lookback plus one, are floats. The forward
pass never reads the rounded values, so predictions and the loss are not
affected. When running, nothing has to be saved, and the few fields in use
are floats.

The tables show the weights and the fields apart. The weights shrink to a
quarter in training and to half when running. The fields shrink by less,
and on the smallest cubes they are the larger part.

**Training,** in batches of 32:

<table>
<tr><td colspan="3" align="center"><b>Network</b></td><td colspan="2" align="center"><b>Weights only</b></td><td colspan="2" align="center"><b>Batch's fields only</b></td><td colspan="2" align="center"><b>Everything, in training</b></td></tr>
<tr><td align="center"><b>dim</b></td><td align="center"><b>N</b></td><td align="center"><b>Weights</b></td><td align="center"><b>Float,<br>12 bytes each</b></td><td align="center"><b>Two-byte,<br>3 bytes each</b></td><td align="center"><b>Float</b></td><td align="center"><b>Two-byte</b></td><td align="center"><b>Total,<br>float</b></td><td align="center"><b>Total,<br>two-byte</b></td></tr>
<tr><td align="right">8</td><td align="right">256</td><td align="right">65,536</td><td align="right">0.79 MB</td><td align="right"><b>0.20 MB</b></td><td align="right">0.46 MB</td><td align="right"><b>0.28 MB</b></td><td align="right">1.2 MB</td><td align="right"><b>0.53 MB</b></td></tr>
<tr><td align="right">10</td><td align="right">1,024</td><td align="right">409,600</td><td align="right">4.9 MB</td><td align="right"><b>1.2 MB</b></td><td align="right">2.1 MB</td><td align="right"><b>1.2 MB</b></td><td align="right">7.0 MB</td><td align="right"><b>2.7 MB</b></td></tr>
<tr><td align="right">12</td><td align="right">4,096</td><td align="right">2,359,296</td><td align="right">28.3 MB</td><td align="right"><b>7.1 MB</b></td><td align="right">9.4 MB</td><td align="right"><b>5.5 MB</b></td><td align="right">37.8 MB</td><td align="right"><b>13.7 MB</b></td></tr>
<tr><td align="right">14</td><td align="right">16,384</td><td align="right">12,845,056</td><td align="right">154 MB</td><td align="right"><b>38.5 MB</b></td><td align="right">41.9 MB</td><td align="right"><b>24.1 MB</b></td><td align="right">196 MB</td><td align="right"><b>68.1 MB</b></td></tr>
<tr><td align="right">16</td><td align="right">65,536</td><td align="right">67,108,864</td><td align="right">805 MB</td><td align="right"><b>201 MB</b></td><td align="right">185 MB</td><td align="right"><b>105 MB</b></td><td align="right">990 MB</td><td align="right"><b>328 MB</b></td></tr>
<tr><td align="right">18</td><td align="right">262,144</td><td align="right">339,738,624</td><td align="right">4,077 MB</td><td align="right"><b>1,019 MB</b></td><td align="right">805 MB</td><td align="right"><b>453 MB</b></td><td align="right">4,883 MB</td><td align="right"><b>1,554 MB</b></td></tr>
</table>

The two-byte total also has the optimizer's four floats for each vertex
and layer, 75.5 MB at dim 18, and a few small items, 6 MB there. The fields
grow with the batch: batches of 8 need a quarter as much.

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

## API reference

### Constructor `LCN(dim, **kwargs)`

Every setting is fixed at construction. Everything after `dim` is
keyword-only.

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `dim` | `int` | required | Hypercube dimension, **[7, 24]**. Choose it large enough that N = 2<sup>dim</sup> holds one sample. Any integer type, NumPy integers included. |
| `seed` | `int` | `934791766227647176` | Seed for the random initial weights. A seed gives the same weights on every platform. |
| `z_max` | `int` | `0` | Number of depths (layers). **0 means use dim**; otherwise at least 2. Each depth passes values one step along the cube, so two vertices whose addresses differ in z bits need z depths to affect each other. The default, dim, covers every pair. |
| `gather_span` | `int` | `3` | The lookback, **[2, 6]**: each depth reads the outputs of the last `gather_span` layers, with the input counted as one. A larger value adds weights in proportion. The Raman runs use 4. |
| `lr` | `float` | `1e-2` | The learning rate at the start of training. Finite, > 0. The Raman and MNIST examples use the default. If the loss jumps up early in training, try a lower value. |
| `lr_min_frac` | `float` | `1.0` | The lowest learning rate, as a fraction of `lr`, **[0, 1]**. 1 means a constant rate. The Raman and MNIST examples use 0.01. |
| `lr_decay_epochs` | `int` | `0` | How many epochs the learning rate takes to fall to its lowest value. 0 means use `fit`'s `epochs`, or the `num_epochs` you give `set_epoch`. |
| `threads` | `int` | `1` | Threads to train and run on. 0 means half the logical processors. See [Threads](#threads). |

### Methods

| Method | What it does |
|--------|--------------|
| `forward(x)` | Runs the network on one field or many, whose values **must all be in [−1, 1]** (not checked), and returns the output as a new float32 array. |
| `fit(fields, targets, *, epochs, batch_size=32, shuffle_seed=1, verbose=False)` | Trains on the whole sample set. **Every value in `fields` must be in [−1, 1]**; this is not checked. It shuffles, batches, and sets the learning rate each epoch. Ends on the last epoch's weights. Returns `self`. |
| `step(fields, targets)` | Trains on one batch: one optimizer step. **Every value in `fields` must be in [−1, 1]**; this is not checked. The first step after construction, `load` or `reset` only measures how large the gradients are: it moves the shared numbers, but not `weights`. Returns 0.5 × the sum of squared error over the batch, taken before the step. |
| `gradient(fields, targets)` | Returns `(loss, grad, shared_grad)`: the loss and gradient `step` would use for this batch. `grad` is in the same order as `weights`, and is for a weight's value, not for the stored number. `shared_grad` is in the same order as `shared`. Changes nothing. For checks and experiments; training does not need it. |
| `load_weights(weights, shared)` | Replaces the whole network by another one's `weights` and `shared`. `weights` must be an int16 array. |
| `set_epoch(epoch, num_epochs=0)` | Sets the learning rate for this epoch. It falls along a cosine curve from `lr` to `lr × lr_min_frac`, over `lr_decay_epochs` if that is set, else over `num_epochs`. With neither, the rate stays at `lr`. |
| `reset()` | Clears all training state, as if just constructed. The weights are untouched. |
| `save(path)`, `LCN.load(path, *, threads=None)` | Saves and loads a model; see [Model persistence](#model-persistence). |

The output of `forward` is unbounded: the last depth writes its sum
without tanh. For an output confined to (−1, 1), apply `np.tanh` to it
yourself.

### Properties

| Property | Meaning |
|----------|---------|
| `dim`, `N` | The cube dimension and the vertex count, N = 2<sup>dim</sup>. |
| `z_max` | The real depth count. A constructor 0 is already replaced by dim. |
| `gather_span`, `seed` | As passed to the constructor. |
| `num_weights` | The number of neighbor weights: N × dim × gather_span × z_max. |
| `weights` | A copy of the neighbor weights as stored, an int16 array of length `num_weights`. To change them, use `load_weights`. |
| `shared` | A copy of the numbers all vertices share, a float32 array of length (dim + 1) × gather_span × z_max: the scales, then the self-tap numbers. |
| `threads` | The number of threads in use. |
| `lr` | The learning rate now in effect. |

To see the weights as plain numbers, apply the scales:

```python
taps = net.z_max * net.dim * net.gather_span      # one scale for each
plain = net.shared[:taps, None] * net.weights.reshape(taps, net.N) / 32768
```

## Input data layout

**Input.** One sample is N numbers, one for each vertex. Number `v`
goes to vertex `v`.

Getting your data (an image, a spectrum) into those N numbers is your
job. You choose which vertex holds which piece, and that choice decides
which values are neighbors.

### Scaling your inputs (required)

**Every input value must be in [−1, 1], and putting it there is your
job.** The package does not scale, clip or check the values, so an input
outside the range raises no error. This holds for every sample you train
on, every validation sample, and every new sample you run. The reason
for the range is the tanh that every depth but the last applies: large
values push it into its flat part, where the network learns poorly.

**Do not make the inputs tiny either.** Training keeps each depth's
output as a 16-bit number, in steps of 1/32767. A value near 0.001 is
then off by about 1 %, and smaller ones by more. Values around 0.02, as in
the cosine transform example, are still fine.

**Scaling is your job on the way out too.** Scale the targets to
match the inputs before training, and convert the output back to your
own units after `forward`. The simplest way is one number for the whole
data set, its largest input value by size:

```python
scale = np.abs(fields).max()
net.fit(fields / scale, targets / scale, epochs=40, batch_size=16)
out = net.forward(x / scale) * scale     # back in your own units
```

New data must be divided by the same number and still land in [−1, 1].
If you cannot be sure it will, scale each sample by its own values. The
Raman example does that: it maps each spectrum to [−1, 1] by the
spectrum's own minimum and maximum, scales the target with the same two
numbers, and uses them to convert the output back to counts.

### Outputs and targets

**Output.** N numbers, in the same order: number `v` comes from
vertex `v`, in the units you scaled the targets to.

**Target.** What you want the output to be. It can be one of two lengths:

- **N numbers.** Every output value is compared with its target value.
- **Fewer than N numbers**, say 10. Only the first 10 output values
  (vertices 0 to 9) are compared with the target. The loss ignores the
  rest of the output. It is always the first vertices; you cannot pick
  a different set.

**Array shapes.**

| Call | Input | Target |
|------|-------|--------|
| `fit(fields, targets)` | `(count, N)` | `(count, N)`, or `(count, k)` with k below N |
| `step(fields, targets)`, `gradient(fields, targets)` | the same, or one field of N values | the same, or one target of 1 to N values |
| `forward(x)` | `(count, N)`, or one field: N values in any other shape | |

`forward` returns `(count, N)` for many fields and `(N,)` for one.

**Types.** Inputs, targets and outputs are `float32`. Other dtypes are
converted.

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
- **Loss:** over all N vertices.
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

The full program, in C++, is [lcn_mnist](../examples/mnist/lcn_mnist.cpp).

**Short targets.** A smaller alternative; no example in this repository
uses it.

Use only the first `num_classes` vertices: vertex `c` is the output for
class `c`.

- **Target:** `num_classes` values, +1 at the label and −1 elsewhere.
- **Loss:** over those vertices only, because the target is that
  short. The loss ignores the rest of the output.
- **Prediction:** the index of the largest of the first `num_classes`
  outputs.

## Error handling

Bad input raises `ValueError`:

- A constructor setting out of range, or a `dim` that is not an integer.
- A wrong array shape or length, in `fit`, `step`, `gradient`,
  `forward` or `load_weights`.
- An empty sample set, or `epochs` / `batch_size` below 1.

**Input values outside [−1, 1] are NOT caught.** The package never looks
at the values. Scaling them is the caller's responsibility: see
[Scaling your inputs](#scaling-your-inputs-required).

Other exception types:

- **`TypeError`:** an argument of the wrong type, such as a float or a
  negative number for `z_max` or `gather_span`, or a positional argument
  after `dim`. `load_weights` raises it for weights that are not int16,
  and `LCN.load` for a pickle that is not an `LCN`.
- **`MemoryError`:** the network does not fit in memory, or training it or
  a larger batch does not. The weights stay as they were.

## Model persistence

```python
net.save("model.pkl")
net2 = hl.LCN.load("model.pkl")
```

`save` writes a pickle file holding two things:

- every constructor argument
- all the weights and shared numbers

`load` rebuilds the network from the constructor arguments and puts the
weights back. The optimizer state and the best-epoch record are not
saved, so training continued from a loaded model starts the optimizer
fresh.

A loaded network runs on the number of threads it was saved with. On a
machine with fewer processors, say how many to use instead:

```python
net2 = hl.LCN.load("model.pkl", threads=2)
```

**Security:** `load` uses `pickle.load`. Never load a file you do not
trust.

### Without pickle

`weights` and `shared` are ordinary arrays, and together they are the
whole network. You can store them any way you like (`np.savez`, HDF5, a
database):

```python
np.savez("model.npz", weights=net.weights, shared=net.shared)

net2 = hl.LCN(dim=net.dim, z_max=net.z_max, gather_span=net.gather_span)
saved = np.load("model.npz")
net2.load_weights(saved["weights"], saved["shared"])
```

The new network must have the same `dim`, `z_max` and `gather_span`.

### Files from older versions

Each saved model records a pickle version; it is currently 5.

| Saved by | Loads? |
|----------|--------|
| 2.0.0 or earlier (pickle version 4 or lower) | No. Those weights are floats; retrain. |
| A newer release of this package | No. The error says to upgrade. |

## Dependencies

NumPy is the only runtime dependency. The C++ library is compiled into
the package. Building from source needs the tools listed under
[Installation](#installation).

## Definitions

| Symbol / term | Meaning |
|---------------|---------|
| LCN | The Python class: runs, trains, saves and loads a network. |
| dim | Hypercube dimension. Valid range [7, 24]. |
| N | Vertex count, N = 2<sup>dim</sup>. |
| vertex | A cube address, an integer 0 .. N−1. Its neighbors are the dim addresses that differ from it in one bit. |
| field | N floats, one per vertex. Inputs, outputs and full-length targets are fields. |
| depth, z_max | A depth is one layer: every vertex computes a new value from its neighbors and itself. A pass runs z_max of them. |
| lookback, gather_span | Each depth reads values from the last `gather_span` layers (2 to 6), not only the one before it. The input counts as one of them. |
| self-tap | Each vertex's read of its own value, from every layer in the lookback. Its weights, one number per depth and lookback step, are shared by all vertices. |
| axis | One of the dim directions of the cube. The neighbor along axis a differs in bit a. |
| scale | A trained number per depth, axis and lookback step, shared by all vertices. A weight's value is scale × stored / 32768. |
| shared numbers | The scales and the self-tap numbers together: `shared`. |
| batch | The samples one `step` trains on. |
| striped target | A class target on all N vertices: vertex v belongs to class v % num_classes; +1 on the correct class's vertices, −1 on the others. |
| short target | A class target on the first num_classes vertices only: +1 at the label, −1 elsewhere. |
