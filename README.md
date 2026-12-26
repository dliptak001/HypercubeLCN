# Hypercube LCN

[![Build wheels](https://github.com/dliptak001/HypercubeLCN/actions/workflows/wheels.yml/badge.svg)](https://github.com/dliptak001/HypercubeLCN/actions/workflows/wheels.yml)
[![PyPI](https://img.shields.io/pypi/v/hypercube-lcn)](https://pypi.org/project/hypercube-lcn/)
[![Python](https://img.shields.io/pypi/pyversions/hypercube-lcn)](https://pypi.org/project/hypercube-lcn/)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![C++23](https://img.shields.io/badge/C%2B%2B-23-blue.svg)](https://en.cppreference.com/w/cpp/23)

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
| Spectra, 2048 values | [Raman baseline extraction](examples/RamanBaseline/README.md) | Validation error 1.45 raw counts, or 1.34 with [a larger cube](examples/RamanBaselineNarrowIO/README.md) |
| Small images | [MNIST digits](examples/mnist/README.md) | 99.34 % test accuracy |
| Signals, 1,024 values | [Learning a cosine transform](examples/dct/README.md) from examples | Error 0.0012 on average over four seeds, where 1.0 means nothing was learned |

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
  4 for the weight and 8 for Adam's two running averages. The values that
  training saves for each sample take two bytes as well.
  [Two-byte weights](#two-byte-weights) has the details, and the memory
  needed at dim 8 to 18.
- **Quick to train on a laptop.** 350 passes over 10,000 spectra take about
  2 minutes on eight threads. The result is the same for any number of
  threads.
- **Should suit an FPGA well.** The wiring is fixed and regular: a neighbor's
  address is the vertex's own with one bit flipped. Weights are 16-bit
  whole numbers, and the Raman network's take 1.1 MB, small enough for the
  on-chip memory of many FPGAs.
- **Little to set up.** Plain C++23 with no other libraries, or a Python
  package that needs only NumPy. Training has three settings.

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
reservoir, no separate readout — the cube is the model.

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

The forward pass:

1. Start with the input field. Put enough all-zero fields in front of
   it to fill the lookback, because the first layers look further back
   than the input.
2. For each layer, every vertex takes each neighbor's value from each
   field in the lookback, multiplies each by its own weight, and adds
   them up. It adds its own value from each of those fields too, times
   the layer's self-tap number for that field. The sum goes through
   tanh, and the results are written as the next field.
3. The last layer skips the tanh, so the output is not confined to
   (−1, 1). The field it writes is the output.

Training runs the same steps in reverse and updates the weights at
every layer. Both passes are short enough to read directly:
[`Core.cpp`](Core.cpp), [`Training.cpp`](Training.cpp) and the inner
loops they share, [`Kernels.h`](Kernels.h). The code
calls a layer a depth.

### Two-byte weights

Every vertex has its own weights, so there are many of them, and what each
one costs in memory decides how large a cube you can train.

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

**Accuracy.** Compared with float weights, each version at its own learning
rate, the Raman examples score better and MNIST about the same. The
Walsh-Hadamard transform in the
[Butterfly comparison](docs/LCN_vs_Butterfly.md) scores worse, 0.024
against 0.011. Saving the fields in two bytes made no clear difference to
the examples' scores or training times.

**What is not new.** Training in 16-bit numbers with random rounding goes
back to [Gupta et al., ICML 2015](https://arxiv.org/abs/1502.02551), and
[NITI](https://arxiv.org/abs/2009.13108) trains networks in integers only.
Our claim is narrower: this network trains in 3 bytes for each weight, on
an ordinary processor, with the same result for any number of threads.

### Weight count against an MLP

Take an MLP of the same shape: N units per layer and the same number
of layers. It differs from the LCN in one thing, how many units each
unit reads. In each field an LCN vertex reads only itself and its dim
neighbors; a dense unit reads all N units.

At dim 11 (N = 2048) with a lookback of four fields, the shape of the
Raman baseline below:

| Network | Weights per layer | Total, 6 layers | Against the LCN |
|---------|-------------------|-----------------|-----------------|
| LCN | N × dim × 4 + 48 = 90,160 | 540,960 | 1× |
| Plain MLP, no lookback | N × N = 4,194,304 | 25,165,824 | 47× |
| Dense, same 4-field lookback | N × N × 4 = 16,777,216 | 100,663,296 | 186× |

The number of layers multiplies every row equally, so the ratios hold
for any number of layers. Leaving out the 48 shared numbers, too few
to matter, they are N / (dim × 4) against the plain MLP, and N / dim
against a dense network with the same lookback. Both grow with the
cube.

The LCN also has no biases, where an MLP would add N per layer.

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
[LCN vs Butterfly](docs/LCN_vs_Butterfly.md).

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

![Validation extract, spectra 351 through 354](examples/RamanBaseline/extracted_baselines.png)

### Narrow IO

In the dim-11 run every vertex carries a spectrum bin: all 2048
vertices are both input and output. A second experiment keeps the
2048-bin spectrum but runs a dim-12 cube. The spectrum occupies half
the vertices. The other 2048 are fed zeros and have no target in the
loss: free hidden units.

Result: **1.25 training / 1.34 validation**, 8 % below the dim-11
baseline. The network has 1,179,960 weights. It trains in
**3 minutes 55 seconds** on the same eight threads. The write-up is
[`examples/RamanBaselineNarrowIO/`](examples/RamanBaselineNarrowIO/README.md).


---

## Using it

### C++

The whole library is two classes: the network in [`Core.h`](Core.h) and
its trainer in [`Training.h`](Training.h). It is written in plain C++23
with no dependencies beyond the standard library, and it does its own
threading: you set the number of threads. Training takes 3 bytes of
memory for each weight, plus the fields of the batch.

Add this repository with CMake and link the `HypercubeLCNCore` target, or
compile the three `.cpp` files at its top into your project, and you have
the network and its trainer. [`docs/CPP_SDK.md`](docs/CPP_SDK.md) is the
reference.

The easiest way in, though, is through the worked examples in
[`examples/`](examples/README.md). They cover downloading the
dataset, building the model, and running the training loop
end to end. There are no command-line arguments: every setting is a
`constexpr` near the top of a source or header file, so configuring a
run means editing a few lines and rebuilding.

### Python

The same network is on PyPI, with the C++ core compiled in:

```bash
pip install hypercube-lcn
```

```python
import hypercube_lcn as hl

# fields MUST be scaled to [-1, 1] by you, and targets to match
net = hl.LCN(dim=11, gather_span=4, lr=1e-2, lr_min_frac=0.01)
net.fit(fields, targets, epochs=30, batch_size=48)  # (count, 2048) float32 each
out = net.forward(fields[0])                         # (2048,)
```

[`docs/Python_SDK.md`](docs/Python_SDK.md) is the reference, and
[`python/`](python/README.md) holds the package source and a runnable
example.

---

## License

Apache 2.0 — see [LICENSE](LICENSE).

---

## Definitions

| Symbol / term | Meaning |
|---------------|---------|
| LCN | Locally Connected Network: every unit reads a small neighborhood through its own weights. Here only the self-tap numbers and the scales are shared. |
| Boolean hypercube | The graph whose vertices are the dim-bit integers, with an edge between any two that differ in one bit. |
| dim, N | Hypercube dimension and vertex count, N = 2<sup>dim</sup>. The Raman runs use dim 11 (N = 2048) and dim 12 (N = 4096). |
| vertex, neighbor | One node of the cube, numbered 0 … N−1. Its neighbors are the dim vertices whose numbers differ from its own in one bit. |
| field | N floats, one per vertex. The input, the output, and every layer's result are fields. |
| layer, depth | One step in which every vertex reads its neighbors and itself and writes a new value. The code calls it a depth. |
| lookback | How many of the most recent fields each layer reads, two to six. |
| self-tap | Each vertex's read of its own value, from every field in the lookback. Its weights, one number per layer and field, are shared by all vertices. |
| scale | A trained number that turns stored weights into their values. All vertices share one per layer, bit and field. |
| shared numbers | The scales and the self-tap numbers together: (dim + 1) × lookback for each layer. |
| Butterfly matrix, stage | Prior work related to this network: one large matrix written as a product of dim sparse matrices, the stages. Each stage mixes pairs of positions that differ in one bit. |
| frozen stage, readout | In the sibling projects: an untrained hypercube stage, and the small trained layer that reads it. |
| baseline | The slow fluorescence background under a Raman spectrum's peaks. |
| free hidden units | Vertices that carry neither input nor target: fed zeros, with no target in the loss. |
