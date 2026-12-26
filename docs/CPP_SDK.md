# HypercubeLCN C++ SDK

HypercubeLCN is a **locally connected network on a Boolean hypercube**:
a deep feedforward network in which each vertex is wired only to its
neighbors on the cube and to itself, and the weights are trained.

> **REQUIRED: YOU MUST SCALE EVERY INPUT VALUE TO [−1, 1].**
>
> **This is the caller's responsibility. The library does not do it for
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

The library is two classes:

- `Core` owns the weights and runs the forward pass.
- `Training` runs the pass backwards and steps the weights.

They live in `Core.h` and `Training.h` at the repository root, in the
namespace `lcn`, written in C++23 with no dependencies beyond the standard
library. This guide leaves out the `lcn::` in its text.

The Python package: **[Python_SDK.md](Python_SDK.md)**.  
Worked programs: **[examples/README.md](../examples/README.md)**.

## Contents

- [Build and link](#build-and-link)
- [Quick start](#quick-start)
- [API reference](#api-reference)
- [Input data layout](#input-data-layout)
  - [**Scaling your inputs (required)**](#scaling-your-inputs-required)
- [Error handling](#error-handling)
- [Model persistence](#model-persistence)
- [Dependencies](#dependencies)

## Build and link

Requirements:

- A **C++23** compiler: GCC 13+, Clang 17+, or MSVC 2022+
- **CMake ≥ 3.20**

The library target is **`HypercubeLCNCore`**: `Core.cpp`,
`Training.cpp` and `Workers.cpp` as a static library, with the
repository root as its public include directory. If you compile the
sources yourself, copy the headers beside them too: `Core.h`,
`Training.h`, `AlignedBlock.h`, `Kernels.h`, `Rng.h`, `Shape.h` and
`Workers.h`. Your code includes only the first two. On Linux, also link
the system's thread library (`-pthread`).

The compiler flags are then yours to set, and the speed depends on them.
With GCC use `-O3 -ffast-math`, with MSVC `/O2 /fp:fast`. With Clang use
`-O3 -ffast-math -fno-finite-math-only`: without the last one, Clang may
drop the library's checks for infinite and NaN values.

### From your own project

```cmake
add_subdirectory(path/to/HypercubeLCN)
add_executable(my_app main.cpp)
target_link_libraries(my_app PRIVATE HypercubeLCNCore)
```

```cpp
#include "Core.h"
#include "Training.h"
```

Your project gets the library only, not the examples or the tests. A
target that links it is compiled as C++23, because `Core.h` needs C++20 or
later.

Build your project in Release: the library is only optimized there. Inside
your project it is compiled for any x86-64 processor from about 2011 on, so
that your program runs on other machines too. If it will only run on the
machine that builds it, configure with `-DHYPERCUBE_ARCH=native`, which can
be faster.

If the HypercubeLCN folder is not inside your project, `add_subdirectory`
needs a second argument naming a build folder for it.

### Building this repository

In CLion: open the folder, reload CMake, build. From a shell with the
toolchain on the path:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release
ctest --test-dir build -C Release
```

Visual Studio picks the configuration at build time, so it needs
`--config Release` and `-C Release`: without the first it builds Debug.
Generators that fix the configuration up front, such as Ninja, ignore
them.

Use **Release** for real runs. With GCC or Clang, Release compiles with
`-O3 -ffast-math` (and `-fno-finite-math-only` for Clang), plus `-march` as
set by the `HYPERCUBE_ARCH` cache variable:

| `HYPERCUBE_ARCH` | Effect |
|------------------|--------|
| `native` | `-march=native`, for the machine that builds. The default for this repository on its own |
| `x86-64-v2` | Portable x86-64 binaries. The default inside another project on x86-64 |
| `none` | No `-march` flag (ARM, MSVC). The default inside another project elsewhere |

With MSVC, Release compiles with `/O2 /fp:fast`, and `HYPERCUBE_ARCH`
has no effect.

The Python wheel uses the same variable.

### Example binaries

| Binary | Role |
|--------|------|
| `lcn_raman` | Raman baseline regression on a dim-11 cube |
| `lcn_raman_extract` | Writes baseline extracts from a trained run |
| `lcn_raman_narrow` | The same task on a dim-12 cube, with input and output on 2048 of its 4096 vertices |
| `lcn_raman_narrow_extract` | Writes baseline extracts from that run |
| `lcn_mnist` | MNIST digit classification |
| `lcn_dct` | Learns a cosine transform of 1,024 values; makes its own data |
| `lcn_smoketest` | The API contract of Core and Training, one printed line per check; run it with `ctest` |
| `lcn_test_embedding` | Unit test for the examples' grid-placement helper; `ctest` runs it too |

The examples take no command-line arguments. Every setting is a
`constexpr` near the top of a source or header file.

Data locations and run notes: [examples/README.md](../examples/README.md).

## Quick start

A complete toy regression. It compiles as shown. Built with GCC in
Release, the printed loss falls from about 12 to about 0.08; the exact
figures depend on the compiler and its standard library.

```cpp
#include "Core.h"
#include "Training.h"
#include <cstdio>
#include <random>
#include <vector>

using namespace lcn;

int main() {
    CoreConfig cfg;
    cfg.dim = 7;               // N = 128
    cfg.gather_span = 3;

    TrainingConfig tcfg;
    tcfg.lr = 1e-2f;
    tcfg.lr_min_frac = 0.01f;  // cosine decay to 1 % of lr

    auto core = Core::Create(cfg);
    Training train(*core, tcfg);
    const size_t N = core->N();

    // Toy task: each target is the mean of the input at that vertex and
    // at its neighbor across bit 0 (v ^ 1).
    std::mt19937 rng(0);
    std::uniform_real_distribution<float> dist(-1.f, 1.f); // inputs MUST be in [-1, 1]
    const int count = 256;
    std::vector<float> fields(count * N), targets(count * N);
    for (auto& f : fields)
        f = dist(rng);
    for (int i = 0; i < count; ++i)
        for (size_t v = 0; v < N; ++v)
            targets[i * N + v] =
                0.5f * (fields[i * N + v] + fields[i * N + (v ^ 1)]);

    const int epochs = 30, batch = 16;
    for (int epoch = 0; epoch < epochs; ++epoch) {
        train.SetEpoch(epoch, epochs);
        float loss_sum = 0.f;
        for (int start = 0; start < count; start += batch)
            loss_sum += train.Step({&fields[start * N], batch * N},
                                   {&targets[start * N], batch * N});
        if (epoch % 10 == 0 || epoch == epochs - 1)
            std::printf("epoch=%d mean_loss=%.5f\n",
                        epoch, loss_sum / count);
    }
    return 0;
}
```

`Step` takes a whole batch: its samples one after another, and their
targets the same way.

Two rules the program follows, which nothing enforces:

- **Scale every input to [−1, 1] yourself.** Nothing does it for you.
- Call `SetEpoch` at the start of every epoch.

Training ends with the weights of the last epoch. With a learning rate
that falls to near zero, as here, that is nearly always as good as any
epoch before it. To keep an earlier epoch, copy `Weights()` and `Shared()`
yourself and give them back to `LoadWeights`. The copy costs 2 bytes for
each weight.

### Using the trained network

```cpp
// x MUST already be in [-1, 1], scaled by you as the training data was
core->Forward(x);
const std::vector<float>& prediction = core->Output();
```

For many samples, one call with all of them is much faster than one call
for each:

```cpp
std::vector<float> outputs(inputs.size());  // inputs: N floats per sample
core->Forward(inputs, outputs);
```

## API reference

The exact signatures and contracts are in **`Core.h`** and
**`Training.h`**, both fully doc-commented. This section is a summary.

### Configuration

Everything is fixed at construction. Both constructors validate their
config and throw `std::invalid_argument` on a value out of range.

```cpp
struct CoreConfig {
    size_t dim = 8;           // hypercube dimension [7, 24]; N = 1 << dim
    uint64_t seed = ...;      // seed for the random initial weights
    size_t z_max = 0;         // depths; 0 = use dim, else must be >= 2
    size_t gather_span = 3;   // lookback: layers each depth reads [2, 6]
    size_t threads = 1;       // 0 = half the logical processors
    bool pin_threads = false; // Windows: tie each thread to a fast core
};

struct TrainingConfig {
    float lr = 1e-2f;           // learning rate at the start (finite, > 0)
    float lr_min_frac = 1.f;    // lowest rate = lr * lr_min_frac; [0, 1]; 1 = constant
    int lr_decay_epochs = 0;    // epochs the lr decay takes; 0 = SetEpoch's num_epochs
};
```

| Setting | How to choose it |
|---------|------------------|
| `dim` | Large enough that N = 2<sup>dim</sup> holds one sample. The Raman runs use 11 and 12. |
| `z_max` | Each depth passes values one step along the cube, so two vertices whose addresses differ in z bits need z depths to affect each other. The default, dim, covers every pair. |
| `gather_span` | The lookback: each depth reads the outputs of the last `gather_span` layers, with the input counted as one. A larger value adds weights in proportion. The Raman runs use 4. |
| `seed` | Any value. A seed gives the same starting weights on every compiler and platform. |
| `threads` | See [Threads](#threads). |
| `lr`, `lr_min_frac` | The Raman and MNIST examples use 0.01 for both: the rate begins at 0.01 and falls to 1 % of that. If the loss jumps up early in training, try a lower `lr`. |

### Core

| Member | What it does |
|--------|--------------|
| `Core::Create(cfg)` | Builds a network and returns a `unique_ptr<Core>`. Throws on a bad config. |
| `Forward(input)` | Runs one pass on one input field, a span of N floats. **Every value must be in [−1, 1]**; this is not checked. Read the result with `Output()`. |
| `Forward(inputs, outputs)` | Runs many fields, one after another in `inputs`, and writes their outputs to `outputs`. **Every value must be in [−1, 1]**; this is not checked. Leaves `Output()` as it was. |
| `Output()` | The result of the last one-field `Forward`: N floats, valid until the next one. Zeros before the first. |
| `Weights()` | The neighbor weights as stored: a span of `N × dim × gather_span × z_max` values of type `int16_t`. `Core.h` documents the order. |
| `Shared()` | The numbers all vertices share: a span of `(dim + 1) × gather_span × z_max` floats, the scales and then the self-tap numbers. |
| `LoadWeights(weights, shared)` | Replaces the whole network by another one's `Weights()` and `Shared()`. Throws unless both counts are exact. |
| `Threads()`, `PinnedThreads()` | The number of threads in use, and how many are tied to a fast core. |
| `Dim()`, `N()`, `ZMax()`, `GatherSpan()`, `Seed()` | The values the network was built with. `ZMax()` is the real depth count, never the 0 placeholder. |
| `Config()` | The same values as a `CoreConfig`. |

The output is unbounded: the last depth writes its sum without tanh. For
an output confined to (−1, 1), apply `std::tanh` to `Output()` yourself.

### Training

| Member | What it does |
|--------|--------------|
| `Training(core, cfg)` | Binds a trainer to a `Core`, which must outlive it. Throws on a bad config. |
| `Step(inputs, targets)` | Trains on one batch: forward, loss, gradient and one step. `inputs` holds the samples one after another, N floats each, **every value in [−1, 1]** (not checked). It is read in place, so do not change it before the call returns. `targets` holds one target for each. Targets shorter than N are compared with the first vertices only. Returns 0.5 × the sum of squared error over the batch, taken before the step. |
| `Gradient(inputs, targets, grad)` | Writes the gradient `Step` would use for this batch and returns the loss. `grad` holds one float for each of `Weights()`, then one for each of `Shared()`. A weight's gradient is for its value, not for the stored number. Changes nothing. For checks and experiments; training does not need it. |
| `SetEpoch(epoch, num_epochs)` | Sets the learning rate for this epoch. It falls along a cosine curve from `lr` to `lr × lr_min_frac`, over `lr_decay_epochs` if that is set, else over `num_epochs`. With neither, the rate stays at `lr`. |
| `Lr()` | The learning rate now in effect. |
| `Reset()` | Returns the trainer to its just-constructed state. The weights are untouched. |
| `Config()` | The `TrainingConfig` it was built with. |
| `CosineLR(lr_max, lr_min, epoch, num_epochs)` | The formula `SetEpoch` uses, as a free function. |

### How a step works

You need none of this to train, but it explains what you may see.

- **Steps are smaller than the stored numbers can show.** The change to a
  weight is often a small part of one stored step. It is rounded up or
  down at random, with the odds set so that small changes add up
  correctly. The random numbers follow from `seed` and the step count, so
  a run can be repeated exactly.
- **The first `Step` only measures.** It finds how large the gradients
  usually are. It moves the shared numbers, but no neighbor weight. A
  loaded model starts this way too, and so does a trainer after `Reset`.
- **A step's length hardly depends on the batch size.** Each gradient is
  divided by its usual size.
- **One unusual batch cannot throw the weights far off.** A gradient
  counts as at most 4 times its usual size.

### Threads

Set `CoreConfig::threads`, and `Forward` and `Step` run on that many
threads. There is nothing else to do: call them from one thread, and do
not split the batch yourself.

- **The results are the same for any number of threads,** bit for bit,
  on the same build and processor.
- **More threads need no more memory.** They share out the vertices, not
  the samples.
- **Small cubes use fewer.** A cube of dim 8 or less runs on one thread,
  and larger ones on at most N / 128. `Threads()` says how many are in
  use.
- **Small batches gain less.** Very short steps, such as single samples
  at dim 9, can be slower on several threads than on one.
- **`pin_threads`** matters on Windows, on a processor that mixes fast
  and slow cores. It ties each thread to a fast core of its own, so run
  times stay steady. It takes the same cores every time, so leave it off
  if several networks run at once. The calling thread is one of the
  threads: it is tied during a call and then put back as it was.

One `Core` and its `Training` must not be used from two threads at once.
Separate pairs share nothing and may run side by side.

On Linux and macOS, a `Core` with more than one thread does not work in a
process made by `fork` after it was created. Create it in the new process.

### Memory

Training takes 3 bytes for each weight: 2 for the weight and 1 for the
direction it has been moving in. The gradient is never stored. On top of
that come:

- 4 × z_max × N floats for the usual sizes of errors and values
- the batch's own fields. Each sample takes gather_span + 1 fields of N
  floats, and z_max − 1 fields of N two-byte numbers

A network that only runs `Forward` needs the 2 bytes for each weight, plus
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

## Input data layout

**Input.** One sample is N numbers, one for each vertex. Number `v`
goes to vertex `v`.

Getting your data (an image, a spectrum) into those N numbers is your
job. You choose which vertex holds which piece, and that choice decides
which values are neighbors. `examples/common/` has optional helpers for
it.

### Scaling your inputs (required)

**Every input value must be in [−1, 1], and putting it there is your
job.** The library does not scale, clip or check the values, so an input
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
own units after `Forward`. The simplest way is one number for the whole
data set, its largest input value by size (needs `<algorithm>` and
`<cmath>`):

```cpp
float scale = 0.f;
for (float f : fields)
    scale = std::max(scale, std::abs(f));
for (float& f : fields)  f /= scale;
for (float& t : targets) t /= scale;
// ... train, then for a new sample x already divided by scale:
core->Forward(x);
std::vector<float> out = core->Output();
for (float& o : out) o *= scale;         // back in your own units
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

The length of the targets you pass to `Step` is what selects between the
two: divided by the number of samples, it is the length of one target.
All targets in a batch have the same length.

**Length checks.** `Forward` and `Step` take a `std::span` and throw on a
length that does not fit.

**Types.** Every input, output and target value is `float`. Sizes and indices are `size_t`.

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

```cpp
// build the target
for (size_t v = 0; v < N; ++v)
    y[v] = (v % num_classes == label) ? 1.f : -1.f;

// read the prediction
std::vector<double> sum(num_classes, 0.0);
std::vector<size_t> cnt(num_classes, 0);
const auto& out = core->Output();
for (size_t v = 0; v < N; ++v) {
    sum[v % num_classes] += out[v];
    ++cnt[v % num_classes];
}
size_t predicted = 0;
for (size_t c = 1; c < num_classes; ++c)
    if (sum[c] / cnt[c] > sum[predicted] / cnt[predicted])
        predicted = c;
```

The full program is [lcn_mnist](../examples/mnist/lcn_mnist.cpp).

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

The library throws `std::invalid_argument` for:

- A config value out of range, from either constructor.
- A wrong length passed to `Forward`, `Step`, `Gradient` or
  `LoadWeights`, or a batch with no samples.

**Input values outside [−1, 1] are NOT caught.** The library never looks
at the values. Scaling them is the caller's responsibility: see
[Scaling your inputs](#scaling-your-inputs-required).

A network too large for memory throws `std::bad_alloc` (or
`std::length_error`) from `Core::Create`. Some memory is taken only when it
is first needed, so these can throw `std::bad_alloc` too:

- `Forward`, at its first call or one with more samples than before
- `Step` and `Gradient`, at the first call or one with a larger batch than
  before

The weights then stay as they were.

If the system cannot start the threads, `Core::Create` throws
`std::system_error`.

## Model persistence

The library does not read or write files. Saving and loading a model is
your code's job, and a model is exactly three things:

- its `CoreConfig`, from `core->Config()`
- its weights, from `core->Weights()`
- its shared numbers, from `core->Shared()`

**To save:** write those three things to a file, in any format you like.

**To load:**

1. Read all three back.
2. Build the network: `Core::Create(config)`.
3. Put the weights in: `core->LoadWeights(weights, shared)`.

A minimal version, with `<fstream>`:

```cpp
// save
const CoreConfig cfg = core->Config();
const std::span<const int16_t> w = core->Weights();
const std::span<const float> shared = core->Shared();
std::ofstream out("model.bin", std::ios::binary);
out.write(reinterpret_cast<const char*>(&cfg), sizeof cfg);
out.write(reinterpret_cast<const char*>(w.data()), w.size_bytes());
out.write(reinterpret_cast<const char*>(shared.data()), shared.size_bytes());
out.close();

// load
CoreConfig cfg2;
std::ifstream in("model.bin", std::ios::binary);
in.read(reinterpret_cast<char*>(&cfg2), sizeof cfg2);
auto core2 = Core::Create(cfg2);
std::vector<int16_t> w2(core2->Weights().size());
std::vector<float> shared2(core2->Shared().size());
in.read(reinterpret_cast<char*>(w2.data()), w2.size() * sizeof(int16_t));
in.read(reinterpret_cast<char*>(shared2.data()), shared2.size() * sizeof(float));
core2->LoadWeights(w2, shared2);
```

This writes the raw bytes of the struct and the numbers, so the file is
only readable by a program built the same way. A real format would
write each field explicitly.

Weights saved by 2.0.0 or earlier were floats and do not load. Retrain.

## Dependencies

The library needs only the C++ standard library. The examples also need
the datasets described in [examples/README.md](../examples/README.md).

## Definitions

| Symbol / term | Meaning |
|---------------|---------|
| Core, Training | The network (weights, forward pass and threads), and its trainer (backward pass and steps). |
| dim | Hypercube dimension. Valid range [7, 24]. |
| N | Vertex count, N = 2<sup>dim</sup>. |
| vertex | A cube address, an integer 0 .. N−1. Its neighbors are the dim addresses that differ from it in one bit. |
| field | N floats, one per vertex. Inputs, outputs and full-length targets are fields. |
| depth, z_max | A depth is one layer: every vertex computes a new value from its neighbors and itself. A pass runs z_max of them. |
| lookback, gather_span | Each depth reads values from the last `gather_span` layers (2 to 6), not only the one before it. The input counts as one of them. |
| self-tap | Each vertex's read of its own value, from every layer in the lookback. Its weights, one number per depth and lookback step, are shared by all vertices. |
| axis | One of the dim directions of the cube. The neighbor along axis a differs in bit a. |
| scale | A trained number per depth, axis and lookback step, shared by all vertices. A weight's value is scale × stored / 32768. |
| shared numbers | The scales and the self-tap numbers together: `Shared()`. |
| batch | The samples one `Step` trains on. |
| striped target | A class target on all N vertices: vertex v belongs to class v % num_classes; +1 on the correct class's vertices, −1 on the others. |
| short target | A class target on the first num_classes vertices only: +1 at the label, −1 elsewhere. |
