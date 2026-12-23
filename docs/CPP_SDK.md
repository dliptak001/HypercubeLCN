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

The library is two classes:

- `Core` owns the weights and runs the forward pass.
- `Training` runs the pass backwards and steps the weights with Adam.

They live in `Core.h` and `Training.h` at the repository root, written in
C++23 with no dependencies beyond the standard library.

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

The library target is **`HypercubeLCNCore`**: `Core.cpp` and
`Training.cpp` as a static library, with the repository root as its
public include directory. `Core.cpp` also includes `Rng.h`, which sits
beside it; copy that header too if you compile the sources yourself.

### From your own project

```cmake
set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

add_subdirectory(path/to/HypercubeLCN EXCLUDE_FROM_ALL)
add_executable(my_app main.cpp)
target_link_libraries(my_app PRIVATE HypercubeLCNCore)
```

```cpp
#include "Core.h"
#include "Training.h"
```

Your own code needs the C++23 setting too, because `Core.h` uses C++20
features and many compilers still default to C++17.

`EXCLUDE_FROM_ALL` builds only the library you link. Without it, the
example executables build too.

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
`-O3 -ffast-math`, plus `-march` as set by the `HYPERCUBE_ARCH` cache
variable:

| `HYPERCUBE_ARCH` | Effect |
|------------------|--------|
| `native` (default) | `-march=native`, for local builds |
| `x86-64-v2` | Portable x86-64 binaries |
| `none` | No `-march` flag (ARM, MSVC) |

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
| `lcn_smoketest` | The API contract of Core and Training, one printed line per check; run it with `ctest` |
| `lcn_test_embedding` | Unit test for the examples' grid-placement helper; `ctest` runs it too |

The examples take no command-line arguments. Every setting is a
`constexpr` near the top of a source or header file.

Data locations and run notes: [examples/README.md](../examples/README.md).

## Quick start

A complete toy regression. It compiles as shown. Built with GCC in
Release, the printed loss falls from about 2.5 to about 0.01; the exact
figures depend on the compiler and its standard library.

```cpp
#include "Core.h"
#include "Training.h"
#include <cstdio>
#include <random>
#include <vector>

int main() {
    CoreConfig cfg;
    cfg.dim = 5;               // N = 32
    cfg.gather_span = 3;

    TrainingConfig tcfg;
    tcfg.lr = 1e-2f;
    tcfg.lr_min_frac = 0.05f;  // cosine decay to 5 % of lr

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
        for (int start = 0; start < count; start += batch) {
            train.ZeroGrad();
            for (int i = start; i < start + batch; ++i) {
                core->Forward(std::span<const float>{&fields[i * N], N});
                loss_sum += train.Loss(
                    std::span<const float>{&targets[i * N], N});
                train.Backward();
            }
            train.Adam();
        }
        if (epoch % 10 == 0 || epoch == epochs - 1)
            std::printf("epoch=%d mean_loss=%.5f\n",
                        epoch, loss_sum / count);
    }
    return 0;
}
```

Three rules the program follows, which nothing enforces:

- **Scale every input to [−1, 1] yourself before `Forward`.** Nothing
  does it for you.
- Call `ZeroGrad` at the start of every batch.
- Call `SetEpoch` at the start of every epoch.

### Keeping the best epoch

The program above ends with the weights of the last epoch. To end with
the best epoch instead, turn on `restore_best` and report a score each
epoch:

```cpp
tcfg.restore_best = true;                  // before constructing Training

// at the end of each epoch; a lower score is better
train.Observe(validation_error, epoch);

// after the last epoch
train.RestoreBest();
```

### Using the trained network

```cpp
// x MUST already be in [-1, 1], scaled by you as the training data was
core->Forward(std::span<const float>{x});
const std::vector<float>& prediction = core->Output();
```

## API reference

The exact signatures and contracts are in **`Core.h`** and
**`Training.h`**, both fully doc-commented. This section is a summary.

### Configuration

Everything is fixed at construction. Both constructors validate their
config and throw `std::invalid_argument` on a value out of range.

```cpp
struct CoreConfig {
    size_t dim = 8;           // hypercube dimension [4, 24]; N = 1 << dim
    uint64_t seed = ...;      // seed for the random initial weights
    size_t z_max = 0;         // depths; 0 = use dim, else must be >= 2
    size_t gather_span = 3;   // lookback: layers each depth reads [2, 6]
};

struct TrainingConfig {
    float lr = 5e-3f;           // learning rate at the start (finite, > 0)
    float lr_min_frac = 1.f;    // lowest rate = lr * lr_min_frac; [0, 1]; 1 = constant
    int lr_decay_epochs = 0;    // epochs the lr decay takes; 0 = SetEpoch's num_epochs
    bool restore_best = false;  // keep the weights of the best epoch
    float beta1 = 0.9f;         // Adam first-moment decay [0, 1)
    float beta2 = 0.999f;       // Adam second-moment decay [0, 1)
    float eps = 1e-8f;          // Adam epsilon (finite, > 0)
};
```

| Setting | How to choose it |
|---------|------------------|
| `dim` | Large enough that N = 2<sup>dim</sup> holds one sample. The Raman runs use 11 and 12. |
| `z_max` | Each depth passes values one step along the cube, so two vertices whose addresses differ in z bits need z depths to affect each other. The default, dim, covers every pair. |
| `gather_span` | The lookback: each depth reads the outputs of the last `gather_span` layers, with the input counted as one. A larger value adds weights in proportion. The Raman runs use 4. |
| `seed` | Any value. A seed gives the same starting weights on every compiler and platform. |
| `restore_best` | Turn it on for real runs, and give `Observe` a validation score. |

### Core

| Member | What it does |
|--------|--------------|
| `Core::Create(cfg)` | Builds a network and returns a `unique_ptr<Core>`. Throws on a bad config. |
| `Core::CreateBorrowing(owner)` | Builds a network of the same shape that reads `owner`'s weights instead of holding its own. `owner` must outlive it. See [Data-parallel training](#data-parallel-training). |
| `Forward(span)` | Runs one pass on an input field. **Every value must be in [−1, 1]**; this is not checked. Throws if the length is not N. |
| `Forward(ptr)` | The same, from a pointer to N floats. **Every value must be in [−1, 1]**. Neither the values nor the length is checked. |
| `Output()` | The result of the last `Forward`: N floats, valid until the next one. Zeros before the first. |
| `Weights()` | All weights, as one vector of `(N × dim + 1) × gather_span × z_max` floats: the neighbor weights, then the self-tap numbers. `Core.h` documents the order. |
| `LoadWeights(span)`, `LoadWeights(ptr, count)` | Replaces all weights. Throws unless the count is exact. |
| `Dim()`, `N()`, `ZMax()`, `GatherSpan()`, `Seed()` | The values the network was built with. `ZMax()` is the real depth count, never the 0 placeholder. |
| `Config()` | The same values as a `CoreConfig`. |

The output is unbounded: the last depth writes its sum without tanh. For
an output confined to (−1, 1), apply `std::tanh` to `Output()` yourself.

### Training

| Member | What it does |
|--------|--------------|
| `Training(core, cfg)` | Binds a trainer to a `Core`, which must outlive it. Throws on a bad config. |
| `ZeroGrad()` | Clears the accumulated gradient. Call it at the start of each batch. |
| `Loss(span)` | Returns 0.5 × the sum of squared error against the last `Forward`. A target shorter than N is compared with the first vertices only. |
| `Loss(ptr)`, `Loss(ptr, count)` | The same, from a pointer to N floats or to `count` floats. |
| `Backward()` | Adds this sample's gradient to the accumulated gradient. Once per `Loss`. |
| `Adam()` | Takes one step with the accumulated gradient. Does not clear it. |
| `SetEpoch(epoch, num_epochs)` | Sets the learning rate for this epoch. It falls along a cosine curve from `lr` to `lr × lr_min_frac`, over `lr_decay_epochs` if that is set, else over `num_epochs`. With neither, the rate stays at `lr`. |
| `Lr()` | The learning rate now in effect. |
| `Observe(metric, epoch)` | Reports an epoch's score. Lower is better. Does nothing unless `restore_best` is on. |
| `RestoreBest()` | Writes the best epoch's weights back into the `Core`. |
| `HasBest()`, `BestEpoch()`, `BestMetric()` | Whether a best epoch has been recorded, and its epoch and score. |
| `Reset()` | Returns the trainer to its just-constructed state. The weights are untouched. |
| `Grad()` | The accumulated gradient, laid out like `Weights()`. |
| `AccumulateGrad(span)` | Adds another gradient into this one. Throws unless the length matches. |
| `BeginStep()` | Starts an Adam step that is taken in parts. Call it once, then `StepPart` for every part. |
| `StepPart(grads, part, parts)` | For one share of the weights: sets the gradient to the sum of `grads` and takes the Adam step. Different parts may run on different threads at once. `grads` must not include this trainer's own `Grad()`. |
| `Config()` | The `TrainingConfig` it was built with. |
| `CosineLR(lr_max, lr_min, epoch, num_epochs)` | The formula `SetEpoch` uses, as a free function. |

### Data-parallel training

The gradient is a sum, so a batch can be split across threads. Keep one
main `Core` + `Training` pair, and give each thread a pair of its own.
Build each thread's `Core` with `Core::CreateBorrowing(main)`: it reads
the main weights directly, so no thread keeps or copies a set of its
own. Then, for each batch:

1. Each thread calls `ZeroGrad` on its own `Training`, then computes the
   gradient for its share of the batch on its own pair.
2. The main `Training` calls `ZeroGrad`, adds in each thread's `Grad()`
   with `AccumulateGrad`, in a fixed order, and takes the one `Adam`
   step. Leave out either `ZeroGrad` and the gradient of earlier batches
   is added in again, with no error.
   To share this step across the threads too, call `BeginStep()` once
   and then `StepPart(grads, t, T)` from each thread `t` of `T`. Each
   call handles its own share of the weights, and the result is the
   same. `StepPart` replaces the main `ZeroGrad`, `AccumulateGrad` and
   `Adam` calls. Call `BeginStep` before every step: see
   [Error handling](#error-handling).

A borrowing `Core` can run `Forward`, and its `Training` can run `Loss`
and `Backward`. Neither can change the weights: `LoadWeights`, `Adam`
and `BeginStep` throw, and so does a `RestoreBest` that has weights to
write. Only the main pair steps.

One pair must not be used from two threads at once, except for
`StepPart` calls with different parts. Separate pairs may run on
separate threads at the same time, but nothing may change the weights
while a borrowing `Core` is in `Forward` or its `Training` in
`Backward`: finish step 1 on every thread before step 2 starts.

Giving each thread a `Core` from `Core::Create` and copying the main
weights in with `LoadWeights` after every step gives the same results.
It is slower: the examples take 14 to 40 % less time with borrowing.

The worked recipe is `examples/common/worker_pool.h`, used by the MNIST
and Raman examples.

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
core->Forward(std::span<const float>{x});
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

The length of the target you pass to `Loss` is what selects between the
two.

**Length checks.** `Forward` and `Loss` each take a `std::span` or a
raw pointer. The span forms throw on a wrong length. The pointer forms
cannot check, so the buffer must really hold the N (or `count`) floats.

**Types.** Every value is `float`. Sizes and indices are `size_t`.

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
- A wrong length passed to `Forward`, `Loss`, `LoadWeights`,
  `AccumulateGrad`, or `StepPart`.
- A `StepPart` whose part is not below `parts`, given the trainer's own
  `Grad()`, or called before the first `BeginStep`.
- A null pointer passed to a pointer overload.
- A `Backward` out of order; see [Call order](#call-order).
- A `LoadWeights`, `Adam`, `BeginStep`, `StepPart` or `RestoreBest` on
  a `Core` that borrows its weights.
- A `Backward` after the weights have changed with no `Forward` since.

**Input values outside [−1, 1] are NOT caught.** The library never looks
at the values. Scaling them is the caller's responsibility: see
[Scaling your inputs](#scaling-your-inputs-required).

**A `BeginStep` left out of a later step is NOT caught.** The step runs
with the wrong step count, and `Backward` cannot tell that the weights
changed. Call `BeginStep` once before each round of `StepPart` calls.

A config too large for memory throws `std::bad_alloc` (or
`std::length_error`) from allocation.

### Call order

For each sample, make these three calls in this order, with nothing
between them:

```cpp
core->Forward(x);
train.Loss(target);
train.Backward();
```

If the order is broken, `Backward` throws `std::invalid_argument`
rather than compute a wrong gradient.

## Model persistence

The library does not read or write files. Saving and loading a model is
your code's job, and a model is exactly two things:

- its `CoreConfig`, from `core->Config()`
- its weights, from `core->Weights()`

**To save:** write those two things to a file, in any format you like.

**To load:**

1. Read the config and the weights back.
2. Build the network: `Core::Create(config)`.
3. Put the weights in: `core->LoadWeights(weights)`.

A minimal version, with `<fstream>`:

```cpp
// save
const CoreConfig cfg = core->Config();
const std::vector<float>& w = core->Weights();
std::ofstream out("model.bin", std::ios::binary);
out.write(reinterpret_cast<const char*>(&cfg), sizeof cfg);
out.write(reinterpret_cast<const char*>(w.data()), w.size() * sizeof(float));
out.close();

// load
CoreConfig cfg2;
std::ifstream in("model.bin", std::ios::binary);
in.read(reinterpret_cast<char*>(&cfg2), sizeof cfg2);
auto core2 = Core::Create(cfg2);
std::vector<float> w2(core2->Weights().size());
in.read(reinterpret_cast<char*>(w2.data()), w2.size() * sizeof(float));
core2->LoadWeights(w2);
```

This writes the raw bytes of the struct and the floats, so the file is
only readable by a program built the same way. A real format would
write each field explicitly.

## Dependencies

The library needs only the C++ standard library. The examples also need
the datasets described in [examples/README.md](../examples/README.md).

## Definitions

| Symbol / term | Meaning |
|---------------|---------|
| Core, Training | The network (weights and forward pass), and its trainer (backward pass and Adam). |
| dim | Hypercube dimension. Valid range [4, 24]. |
| N | Vertex count, N = 2<sup>dim</sup>. |
| vertex | A cube address, an integer 0 .. N−1. Its neighbors are the dim addresses that differ from it in one bit. |
| field | N floats, one per vertex. Inputs, outputs and full-length targets are fields. |
| depth, z_max | A depth is one layer: every vertex computes a new value from its neighbors and itself. A pass runs z_max of them. |
| lookback, gather_span | Each depth reads values from the last `gather_span` layers (2 to 6), not only the one before it. The input counts as one of them. |
| self-tap | Each vertex's read of its own value, from every layer in the lookback. Its weights, one number per depth and lookback step, are shared by all vertices. |
| borrowing Core | A `Core` made by `Core::CreateBorrowing`: it has its own activations but reads another `Core`'s weights. |
| striped target | A class target on all N vertices: vertex v belongs to class v % num_classes; +1 on the correct class's vertices, −1 on the others. |
| short target | A class target on the first num_classes vertices only: +1 at the label, −1 elsewhere. |
