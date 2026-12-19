# HypercubeLCN C++ SDK

HypercubeLCN is a **locally connected network on a Boolean hypercube** — a
deep feedforward net whose connectivity is the cube's own edges and whose
weights are **all trained**.

Two classes own the whole product:

- `Core` owns the weights and runs the forward pass.
- `Training` runs the pass backwards and steps the weights with Adam.

They live in `Core.h` and `Training.h` at the repository root, written in
C++23 with no dependencies beyond the standard library.

The same product from Python: **[Python_SDK.md](Python_SDK.md)**.  
Worked programs: **[examples/README.md](../examples/README.md)**.

## Contents

- [Build and link](#build-and-link)
- [Quick start](#quick-start)
- [API reference](#api-reference)
- [Input data layout](#input-data-layout)
- [Error handling](#error-handling)
- [Model persistence](#model-persistence)
- [Dependencies](#dependencies)

## Build and link

Requirements:

- A **C++23** compiler: GCC 13+, Clang 17+, or MSVC 2022+
- **CMake ≥ 3.20**

The library target is **`HypercubeLCNCore`**: `Core.cpp` and
`Training.cpp` as a static library, with the repository root as its
public include directory.

### From your own project

```cmake
add_subdirectory(path/to/HypercubeLCN EXCLUDE_FROM_ALL)
add_executable(my_app main.cpp)
target_link_libraries(my_app PRIVATE HypercubeLCNCore)
```

```cpp
#include "Core.h"
#include "Training.h"
```

`EXCLUDE_FROM_ALL` builds only the library you link. Without it, the
example executables build too.

If the HypercubeLCN folder is not inside your project, `add_subdirectory`
needs a second argument naming a build folder for it.

### Building this repository

In CLion: open the folder, reload CMake, build. From a shell with the
toolchain on the path:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build
```

Use **Release** for real runs. Release compiles with `-O3 -ffast-math`,
plus `-march` as set by the `HYPERCUBE_ARCH` cache variable:

| `HYPERCUBE_ARCH` | Effect |
|------------------|--------|
| `native` (default) | `-march=native`, for local builds |
| `x86-64-v2` | Portable x86-64 binaries |
| `none` | No `-march` flag (ARM, MSVC) |

The Python wheel uses the same variable.

### Example binaries

| Binary | Role |
|--------|------|
| `lcn_raman` | Raman baseline regression, dim-11 full-width |
| `lcn_raman_extract` | Writes baseline extracts from a trained run |
| `lcn_raman_narrow` | The dim-12 narrow-IO variant (free hidden vertices) |
| `lcn_raman_narrow_extract` | Extracts for the narrow-IO run |
| `lcn_mnist` | MNIST as striped one-hot regression |
| `lcn_test_embedding` | Unit test for the examples' grid-placement helper; run it with `ctest` |

The examples take no command-line arguments. Every knob is a `constexpr`
near the top of a source or header file.

Data locations and run notes: [examples/README.md](../examples/README.md).

## Quick start

A complete toy regression. It compiles as shown. Built with GCC in
Release, the printed loss falls from about 6.5 to about 0.07; the exact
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

    // Toy task: predict the mean of each vertex and its axis-0 neighbor.
    std::mt19937 rng(0);
    std::normal_distribution<float> dist(0.f, 1.f);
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

Two rules the program follows, which nothing enforces:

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
    uint64_t seed = ...;      // weight-init seed (normal, Xavier-style scale)
    size_t z_max = 0;         // depths; 0 = use dim, else must be >= 2
    size_t gather_span = 2;   // lookback window width [2, 6]
};

struct TrainingConfig {
    float lr = 5e-3f;           // learning rate at the start (finite, > 0)
    float lr_min_frac = 1.f;    // lowest rate = lr * lr_min_frac; [0, 1]; 1 = constant
    int lr_decay_epochs = 0;    // epochs the lr decay takes; 0 = SetEpoch's num_epochs
    bool restore_best = false;  // snapshot weights on a new low metric
    float beta1 = 0.9f;         // Adam first-moment decay [0, 1)
    float beta2 = 0.999f;       // Adam second-moment decay [0, 1)
    float eps = 1e-8f;          // Adam denominator floor (finite, > 0)
};
```

| Knob | Guidance |
|------|----------|
| `dim` | Sized to your data: N = 2^dim must hold one sample. The Raman runs use 11 and 12 |
| `z_max` | Each depth moves information one bit-flip, so z depths let vertices up to z bits apart interact. The default (dim) reaches across the whole cube |
| `gather_span` | A wider window lets more depths read the input directly, at a proportional cost in weights. The Raman runs use 4 |
| `restore_best` | On for real runs; give `Observe` a validation metric |

### Core

| Member | What it does |
|--------|--------------|
| `Core::Create(cfg)` | Builds a network and returns a `unique_ptr<Core>`. Throws on a bad config. |
| `Forward(span)` | Runs one pass on an input field. Throws if the length is not N. |
| `Forward(ptr)` | The same, from a pointer to N floats. The length is not checked. |
| `Output()` | The result of the last `Forward`: N floats, valid until the next one. Zeros before the first. |
| `Weights()` | All weights, packed depth, axis, tap, vertex (vertex fastest). |
| `LoadWeights(span)`, `LoadWeights(ptr, count)` | Replaces all weights. Throws unless the count is exact. |
| `Dim()`, `N()`, `ZMax()`, `GatherSpan()`, `Seed()` | The values the network was built with. `ZMax()` is never 0. |
| `Config()` | The same values as a `CoreConfig`. |

The output is unbounded: the last depth writes its sum without tanh. For
an output confined to (−1, 1), apply `std::tanh` to `Output()` yourself.

### Training

| Member | What it does |
|--------|--------------|
| `Training(core, cfg)` | Binds a trainer to a `Core`, which must outlive it. Throws on a bad config. |
| `ZeroGrad()` | Clears the accumulated gradient. Call it at the start of each batch. |
| `Loss(span)` | Returns 0.5 × the sum of squared error against the last `Forward`. A target shorter than N masks the loss to the first vertices. |
| `Loss(ptr)`, `Loss(ptr, count)` | The same, from a pointer to N floats or to `count` floats. |
| `Backward()` | Adds this sample's gradient to the accumulated gradient. Once per `Loss`. |
| `Adam()` | Takes one step with the accumulated gradient. Does not clear it. |
| `SetEpoch(epoch, num_epochs)` | Sets the learning rate for this epoch from the cosine schedule. |
| `Lr()` | The learning rate now in effect. |
| `Observe(metric, epoch)` | Reports an epoch's score for restore-best. Lower is better. |
| `RestoreBest()` | Writes the best epoch's weights back into the `Core`. |
| `HasBest()`, `BestEpoch()`, `BestMetric()` | Whether a snapshot exists, and its epoch and score. |
| `Reset()` | Forgets the optimizer run. The weights are untouched. |
| `Grad()` | The accumulated gradient, laid out like `Weights()`. |
| `AccumulateGrad(span)` | Adds another gradient into this one. Throws unless the length matches. |
| `Config()` | The `TrainingConfig` it was built with. |
| `CosineLR(lr_max, lr_min, epoch, num_epochs)` | The schedule itself, as a free function. |

### Data-parallel training

The gradient is a sum, so a batch can be split across threads:

- Each worker is its own `Core` + `Training` pair, built from the same
  `CoreConfig` as the master.
- Each worker computes a private gradient over its share of the batch.
- The master adds each worker's `Grad()` with `AccumulateGrad`, in a
  fixed order, and takes the single `Adam` step.
- The workers then copy the master's weights with `LoadWeights`.

One instance is not thread-safe, but separate instances on separate
threads are independent.

The worked recipe is `examples/common/worker_pool.h`, used by the MNIST
and Raman examples.

## Input data layout

**Input.** One sample is N numbers, one for each vertex. Number `v`
goes to vertex `v`.

Getting your data (an image, a spectrum) into those N numbers is your
job. You choose which vertex holds which piece, and that choice decides
which values are neighbors. `examples/common/` has optional helpers for
it.

**Output.** N numbers, in the same order: number `v` comes from
vertex `v`.

**Target.** What you want the output to be. It can be either length:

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
- **Loss:** full width, over all N vertices.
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

**Masked targets.** A smaller alternative; no example in this repository
uses it.

Use only the first `num_classes` vertices: vertex `c` is the output for
class `c`.

- **Target:** `num_classes` values, +1 at the label and −1 elsewhere.
- **Loss:** a target that short masks the loss to those vertices. The
  rest of the cube is free hidden units.
- **Prediction:** the index of the largest of the first `num_classes`
  outputs.

## Error handling

The library throws `std::invalid_argument` for:

- A config value out of range, from either constructor.
- A wrong length passed to `Forward`, `Loss`, `LoadWeights`, or
  `AccumulateGrad`.
- A null pointer passed to a pointer overload.
- A `Backward` out of order; see [Call order](#call-order).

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

| Layer | What |
|-------|------|
| Library | C++ standard library only |
| Build | C++23 compiler, CMake ≥ 3.20 |
| Examples | Same, plus the datasets described in [examples/README.md](../examples/README.md) |

There are no third-party dependencies.

## Definitions

| Symbol / term | Meaning |
|---------------|---------|
| Core, Training | The network (weights and forward pass), and its trainer (backward pass and Adam). |
| dim | Hypercube dimension. Valid range [4, 24]. |
| N | Vertex count, N = 2ᵈⁱᵐ. Field length. |
| vertex | A cube address, an integer 0 .. N−1. Its neighbors are the dim addresses one bit-flip away. |
| field | Length-N float vector on the cube, indexed by vertex. |
| depth, z_max | One gather-and-write over all vertices; z_max of them per pass. Config 0 means use dim. |
| gather_span | Lookback window width, 2…6: how many of the most recently written fields each depth reads. |
| axis, tap | A bit position of a vertex address, and one field in the lookback window. Each weight belongs to one (depth, axis, tap, vertex). |
| free hidden vertices | With a target shorter than N: the vertices the loss ignores. |
| restore-best | Keep a copy of the weights from the epoch with the lowest observed metric and write it back at the end. |
| striped target | A class target on all N vertices: vertex v belongs to class v % num_classes; +1 on the correct class's vertices, −1 on the others. |
| masked target | A class target on the first num_classes vertices only: +1 at the label, −1 elsewhere. |
