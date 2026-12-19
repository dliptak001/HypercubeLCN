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
forward pass: one field in, one field out, with a stack of
intermediate fields written on the same cube in between.

The **Training** class walks that same pass in reverse. It
accumulates gradients through every depth and steps the weights with
Adam.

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
are the indices one bit-flip away, and at every depth each vertex
gathers from all of them at once. Each vertex owns a private weight
table at every depth — one weight for each neighbor and each field
that neighbor shows it — and shares nothing with any other vertex.
The one wrinkle is a lookback window: when a vertex reads from a
neighbor, it sees not just that neighbor's newest field but the last
few written (a configurable width, two to six). This acts as a short
skip connection and keeps the input visible to the early depths.

The forward pass goes something like this.

    Start the history stack with enough fields of zeros to fill the
    lookback window, then copy the input field in after them. (The
    zeros are padding: the earliest depths want to read further back
    than the input, and what they find there is zeros.)

    For each depth:

        Every vertex xors its way to each of its neighbors, reads
        that neighbor's fields across the lookback window, and weighs
        every value with its own private table.

        tanh the sum. Write it as the next field. (The last depth
        skips the tanh and writes the raw sum — regression targets
        are not confined to (-1, 1).)

    The last field written is the output.

Training runs the same loops in reverse, and no depth is spared: the
gradient reaches every weight at every depth. Both passes are short
enough to read directly: [`Core.cpp`](Core.cpp) and
[`Training.cpp`](Training.cpp).

### Weight count against an MLP

An MLP of the same shape — N units per layer, the same number of
layers — differs from the LCN in one thing: fan-in. In each field an
LCN vertex reads only its dim cube neighbors; a dense unit reads all N
units. At dim 11 (N = 2048) with a lookback window of four fields, the
shape of the Raman baseline below:

| Network | Weights per layer | Total, 8 layers | Against the LCN |
|---------|-------------------|-----------------|-----------------|
| LCN | N × dim × 4 = 90,112 | 720,896 | 1× |
| Plain MLP, no lookback | N × N = 4,194,304 | 33,554,432 | 47× |
| Dense, same 4-field lookback | N × N × 4 = 16,777,216 | 134,217,728 | 186× |

Depth multiplies every row equally, so the ratios hold at any depth:
N / (dim × 4) against the plain MLP, and N / dim against a dense
network given the same lookback window. Both grow with the cube; at
dim 12 the second is about 341. The LCN also carries no biases, where
an MLP would add N per layer.

---

## Raman baseline extraction (a vibrational spectroscopy application)

The benchmark is the one the sibling projects established: recover
the slow fluorescence background under sharp molecular peaks without
lifting the baseline into the bands or cutting trenches beneath them.
Polynomials, asymmetric least squares, and ordinary convolutional
nets follow the empty stretches well and then fail where it matters.
The dataset is 10,000 synthetic LiCoO₂ (lithium cobalt oxide)
training spectra and 2,000 validation spectra, scored as RMSE in raw
counts. The validation spectra are never trained on, but in the LCN
runs their score also picks which epoch's weights are kept
(restore-best), so the validation figures below are selection scores,
not fully held-out ones.

On this task the frozen-stage siblings — Etalon, WTF, and Cascade,
each feeding the same one-layer, one-channel readout — all landed on
one floor: 4.76 to 4.82 validation, three preprocessors with no
shared mechanism separated by six hundredths of a count.

The LCN, with a dim-11 cube matched to the 2048-bin spectrum and
every weight trained, scores **1.98 training / 2.03 validation**.

![Validation extract, spectra 351 through 354](examples/RamanBaseline/extracted_baselines.png)

Grey is the raw spectrum, red the true baseline, blue the extract. At
two counts of RMSE the residual is at the scale of the label's own
noise, and the red trace all but disappears under the blue — through
peak clusters, along noisy troughs, down steep flanks, on all 2,000
validation spectra. The full write-up, knobs, and scoring definition
are in [`examples/RamanBaseline/`](examples/RamanBaseline/README.md).

### Narrow IO: free hidden vertices

The dim-11 run has a peculiar symmetry: input, output, and every unit
of computation share the same 2048 vertices. A second experiment
evaluates what happens when that symmetry is broken. Keep the
2048-wide IO but run a dim-12 cube: the spectrum occupies half the
vertices, and the other 2048 are fed zeros and owe nothing to the
loss — free hidden units, the network's first.

Result: **1.64 training / 1.69 validation** — 17 % below the dim-11
baseline, with the same 0.05-count train/validation gap. The free
half of the cube earns its keep, and the door opens to tasks whose
natural width is not a power of two. The write-up is
[`examples/RamanBaselineNarrowIO/`](examples/RamanBaselineNarrowIO/README.md).

The 1,572,864 trainable weights sound alarming next to 10,000
training spectra, but consider that each spectrum constrains all
2048 output bins — some 20 million scalar constraints in total — and
both runs hold a train/validation gap of only five hundredths of a
count.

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
end to end. There are no command-line arguments anywhere — every
knob is a `constexpr` at the top of the example's source file, so
configuring a run means editing a few lines and rebuilding.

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
| LCN | Locally Connected Network: every unit reads a small neighborhood through its own private weights. |
| Boolean hypercube | The graph whose vertices are the dim-bit integers, with an edge between any two that differ in one bit. |
| dim | Hypercube dimension: the number of bits in a vertex index. The Raman runs use 11 and 12. |
| N | Vertex count, 2ᵈⁱᵐ. 2048 at dim 11, 4096 at dim 12. |
| vertex | One node of the cube, addressed by an integer 0 … N−1. |
| neighbor | A vertex one bit-flip away. Every vertex has dim neighbors. |
| field | N floats, one per vertex. The input, the output, and every intermediate are fields. |
| depth | One pass in which every vertex gathers from its neighbors and writes a new field. |
| lookback window | How many of a neighbor's most recent fields a vertex reads, two to six. |
| MLP | Multilayer perceptron: every unit in a layer reads every unit of the layer before. Also called dense. |
| fan-in | How many units one unit reads in one field: dim for the LCN, N for a dense layer. |
| history stack | The fields written so far in one forward pass, in order. |
| weight table | A vertex's private weights at one depth: one per neighbor and per field in the window. |
| tanh | The squashing function applied to each vertex's sum at every depth but the last. |
| Core | The class that owns the weights and runs the forward pass. |
| Training | The class that runs the pass in reverse, accumulates gradients, and steps the weights. |
| Adam | The optimizer Training uses to step the weights. |
| frozen stage, readout | In the sibling projects: an untrained hypercube stage, and the small trained layer that reads it. |
| IO | The vertices that carry the input and the output. |
| free hidden units | Vertices outside the IO: fed zeros, with no target in the loss. |
| RMSE | Root mean squared error, here in raw counts. |
| validation spectra | The 2,000 spectra the network is never trained on. |
| restore-best | Keeping the weights from the epoch with the lowest validation score, not the last epoch. |
| selection score | A score on data that also chose the model (here, the restore-best epoch), so it is slightly optimistic. |
| HypercubeLCNCore | The CMake library target: `Core.cpp` and `Training.cpp`. |
| hypercube-lcn, hypercube_lcn | The Python package's name on PyPI, and the name it is imported under. |
| baseline | The slow fluorescence background under a Raman spectrum's peaks. |
