# Hypercube LCN

[![Build wheels](https://github.com/dliptak001/HypercubeLCN/actions/workflows/wheels.yml/badge.svg)](https://github.com/dliptak001/HypercubeLCN/actions/workflows/wheels.yml)
[![PyPI](https://img.shields.io/pypi/v/hypercube-lcn)](https://pypi.org/project/hypercube-lcn/)
[![Python](https://img.shields.io/pypi/pyversions/hypercube-lcn)](https://pypi.org/project/hypercube-lcn/)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![C++23](https://img.shields.io/badge/C%2B%2B-23-blue.svg)](https://en.cppreference.com/w/cpp/23)

HypercubeLCN is a **Locally Connected Network** on a Boolean
hypercube: a deep feedforward network whose connectivity is the
cube's own edges and whose weights are trained.

Each layer has a **lookback**: a vertex reads its neighbors' values
not only from the layer just before it, but from the last few layers
(two to six).

It is built from two core classes.

The **Core** class is the network. It owns the weights and runs the
forward pass: one field in, one field out.

The **Training** class runs that same pass in reverse. It accumulates
gradients through every layer and steps the weights with Adam.

That is the whole architecture. There is no preprocessor, no
reservoir, no separate readout — the cube is the model.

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
  <a href="docs/Boolean_hypercubes_as_a_neural_substrate.pdf"><em>Boolean Hypercubes as a Neural Substrate</em></a>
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
are the vertices whose numbers differ from its own in one bit, and at
every layer each vertex reads all of them. Each vertex has its own
weights at every layer: one for each neighbor and each field it reads
from that neighbor. No weights are shared.

The lookback means a vertex reads not just each neighbor's newest
value but its last few. It works like a short skip connection.

The forward pass:

1. Start with the input field. Put enough all-zero fields in front of
   it to fill the lookback, because the first layers look further back
   than the input.
2. For each layer, every vertex takes each neighbor's value from each
   field in the lookback, multiplies each by its own weight, and adds
   them up. The sum goes through tanh, and the results are written as
   the next field.
3. The last layer skips the tanh, so the output is not confined to
   (−1, 1). The field it writes is the output.

Training runs the same steps in reverse and updates the weights at
every layer. Both passes are short enough to read directly:
[`Core.cpp`](Core.cpp) and [`Training.cpp`](Training.cpp). The code
calls a layer a depth.

### Weight count against an MLP

Take an MLP of the same shape: N units per layer and the same number
of layers. It differs from the LCN in one thing, how many units each
unit reads. In each field an LCN vertex reads only its dim neighbors;
a dense unit reads all N units.

At dim 11 (N = 2048) with a lookback of four fields, the shape of the
Raman baseline below:

| Network | Weights per layer | Total, 8 layers | Against the LCN |
|---------|-------------------|-----------------|-----------------|
| LCN | N × dim × 4 = 90,112 | 720,896 | 1× |
| Plain MLP, no lookback | N × N = 4,194,304 | 33,554,432 | 47× |
| Dense, same 4-field lookback | N × N × 4 = 16,777,216 | 134,217,728 | 186× |

The number of layers multiplies every row equally, so the ratios hold
for any number of layers: N / (dim × 4) against the plain MLP, and
N / dim against a dense network with the same lookback. Both grow with
the cube.

The LCN also has no biases, where an MLP would add N per layer.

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
every weight trained, scores **1.84 training / 1.89 validation**.

Training takes **1 minute 29 seconds**: all 100 epochs, on four
threads of a laptop processor (Intel Core i9-13900HX).

![Validation extract, spectra 351 through 354](examples/RamanBaseline/extracted_baselines.png)

### Narrow IO

In the dim-11 run every vertex carries a spectrum bin: all 2048
vertices are both input and output. A second experiment keeps the
2048-bin spectrum but runs a dim-12 cube. The spectrum occupies half
the vertices. The other 2048 are fed zeros and have no target in the
loss: free hidden units.

Result: **1.56 training / 1.60 validation**, 15 % below the dim-11
baseline, with a similar gap between training and validation. It
trains in **4 minutes 21 seconds** on the same four threads. The
write-up is
[`examples/RamanBaselineNarrowIO/`](examples/RamanBaselineNarrowIO/README.md).

That run has 1,572,864 weights against 10,000 training spectra. Each
spectrum supplies 2048 target values, though, so the training set
holds about 20 million of them.

---

## Using it

### C++

The whole library is two classes in four files:
[`Core.h`](Core.h) / [`Core.cpp`](Core.cpp) and
[`Training.h`](Training.h) / [`Training.cpp`](Training.cpp), written
in plain C++23 with no dependencies beyond the standard library.
Compile the two sources into your project, or add this repository
with CMake and link the `HypercubeLCNCore` target, and you have the
network and its trainer. [`docs/CPP_SDK.md`](docs/CPP_SDK.md) is the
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

net = hl.LCN(dim=11, gather_span=4, lr=5e-3, lr_min_frac=0.05)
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
| LCN | Locally Connected Network: every unit reads a small neighborhood through its own weights. |
| Boolean hypercube | The graph whose vertices are the dim-bit integers, with an edge between any two that differ in one bit. |
| dim, N | Hypercube dimension and vertex count, `N = 2^dim`. The Raman runs use dim 11 (N = 2048) and dim 12 (N = 4096). |
| vertex, neighbor | One node of the cube, numbered 0 … N−1. Its neighbors are the dim vertices whose numbers differ from its own in one bit. |
| field | N floats, one per vertex. The input, the output, and every layer's result are fields. |
| layer, depth | One step in which every vertex reads its neighbors and writes a new value. The code calls it a depth. |
| lookback | How many of the most recent fields each layer reads, two to six. |
| frozen stage, readout | In the sibling projects: an untrained hypercube stage, and the small trained layer that reads it. |
| baseline | The slow fluorescence background under a Raman spectrum's peaks. |
| free hidden units | Vertices that carry neither input nor target: fed zeros, with no target in the loss. |
