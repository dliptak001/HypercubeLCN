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
- [What a pass is](#what-a-pass-is)
- [API reference](#api-reference)
- [Input data layout](#input-data-layout)
- [Error handling](#error-handling)
- [Model persistence](#model-persistence)
- [Limitations](#limitations)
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

### The cycle

Every real run is that same loop with restore-best around it:

```text
fill CoreConfig + TrainingConfig
Core::Create once, construct Training on it
for each epoch:
    SetEpoch                     (cosine learning rate)
    for each batch:
        ZeroGrad
        per sample: Forward → Loss → Backward
        Adam
    Observe                      (restore_best: lower wins)
RestoreBest
Forward                          (inference: Output() is the prediction)
```

The order of the calls matters:

- `Loss` reads the most recent `Forward`.
- `Backward` reads what `Forward` and `Loss` left behind.
- A `Backward` out of order throws; see [Call order](#call-order).
- Nothing catches a forgotten `ZeroGrad` or `SetEpoch`.

The gradient is a **sum** over the batch, not a mean. Adam divides each
step by the gradient's own running magnitude, so the batch-size factor
largely cancels out of the step length.

## What a pass is

```text
x  (length-N field, host-packed)
    │
    ▼
 history stack: [zeros … zeros | x]
    │
    ▼  for each depth (z_max of them):
 every vertex gathers its dim bit-flip neighbors × gather_span fields,
 weighs each value with its own private table, tanh (not on the last
 depth), writes the next field
    │
    ▼
 last field written  =  output (length N)
```

- **N = 2ᵈⁱᵐ** vertices / field length (dim 4…24).
- Every vertex owns a private weight table at every depth. Nothing is
  shared.
- **Everything trains**: the gradient reaches all
  N × dim × gather_span × z_max weights.
- Each depth reads the `gather_span` most recently written fields, and
  the input counts as one of them. So only depths `0 .. gather_span-1`
  read the input directly; later depths see it only through what earlier
  depths computed from it.
- Fields are in **vertex order**: entry `v` of an input, target, or
  output is cube vertex `v`.
- Packing your data (an image, a spectrum) into a length-N field is
  your job. The library does not reshape data onto the cube; which
  vertex holds which piece is your choice.
- Targets may be **narrower than N**. Then only vertices `0 .. width-1`
  carry loss, and the rest of the cube is free hidden units.
- The **output is unbounded**: the last depth writes its sum without
  tanh. For an output confined to (−1, 1), apply `std::tanh` to
  `Output()` yourself.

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
    float lr = 5e-3f;           // Adam step size; cosine peak (finite, > 0)
    float lr_min_frac = 1.f;    // floor = lr * lr_min_frac; [0, 1]; 1 = constant
    int lr_decay_epochs = 0;    // cosine horizon; 0 = SetEpoch's num_epochs; >= 0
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

**Sizing note:** the weight count is `N × dim × gather_span × z_max`,
which grows fast with dim.

- The dim-12 Raman configuration is about 1.6 M weights.
- At the top of the dim range, memory is the limit. A network that does
  not fit throws `std::bad_alloc`.

### Core — run the network

```cpp
auto core = Core::Create(cfg);        // unique_ptr; ctor validates

core->Forward(std::span<const float>{x});  // length-checked
core->Forward(x_ptr);                      // pointer form: N floats, trusted
const std::vector<float>& y = core->Output();   // length N; valid until next Forward

core->Dim();  core->N();  core->ZMax();  core->GatherSpan();
core->Seed();
core->Config();                        // resolved CoreConfig (z_max filled in)

const std::vector<float>& w = core->Weights();  // depth, axis, tap, vertex
core->LoadWeights(std::span<const float>{w2});  // exact-length replacement
core->LoadWeights(w_ptr, count);                // pointer form
```

- `Output()` is all zeros before the first `Forward`.
- `Weights()` is packed depth, axis, tap, vertex, with vertex the
  fastest index.
- `LoadWeights` leaves the current `Output()` as it was.

### Training — train it

```cpp
Training train(*core, tcfg);           // core must outlive train

train.ZeroGrad();                      // start of each batch
float e = train.Loss(std::span<const float>{target});   // after Forward;
                                       // target.size() == N: full width,
                                       // smaller: masked to 0..size-1
train.Backward();                      // once per Loss; accumulates
train.Adam();                          // one step per batch

train.SetEpoch(epoch, num_epochs);     // cosine lr; once per epoch
train.Lr();                            // rate currently in effect

train.Observe(metric, epoch);          // restore_best: lower wins
train.RestoreBest();                   // write the snapshot back
train.HasBest();  train.BestEpoch();  train.BestMetric();

train.Reset();                         // forget the optimizer run
const std::vector<float>& g = train.Grad();   // same layout as Weights()
train.AccumulateGrad(std::span<const float>{g2});  // add an external
                                       // gradient (a worker's Grad()) —
                                       // the data-parallel merge
train.Config();
```

Details:

- **`Loss` pointer forms:** for callers that already hold raw buffers.
  `Loss(ptr)` reads N floats; `Loss(ptr, count)` is the masked form.
- **`SetEpoch` horizon:** `lr_decay_epochs` when that is above 0,
  otherwise `num_epochs`.
  - A horizon of 0 or 1 keeps `lr` constant.
  - Epochs past the horizon stay at the floor.
- **`Observe`:**
  - Only a strictly lower metric takes a snapshot; a tie keeps the
    earlier epoch.
  - Non-finite metrics are ignored.
  - It does nothing unless `restore_best` is on.
- **`RestoreBest`:** does nothing if `restore_best` is off or no
  snapshot was taken. Adam state is not rewound.
- **No snapshot yet:** `HasBest()` is false, `BestEpoch()` is -1, and
  `BestMetric()` is +infinity.
- **`Reset` clears:** the accumulated gradient, the Adam moments and
  step count, the learning rate (back to `lr`), and the best snapshot.
  The Core's weights are untouched.
- **`CosineLR(lr_max, lr_min, epoch, num_epochs)`:** the schedule
  itself, as a free function.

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

**Fields** are length **N**.

- The span overloads check the length.
- The pointer overloads cannot; they trust you to pass N floats.

**Targets** have a width from 1 to N.

- Width equal to N is full-field regression.
- A smaller width masks the loss to vertices `0 .. width-1`, so pack
  your task there. The mask is always that leading range; there is no
  mask vector.

**Host packing** (images, spectra, sensors → N) is outside the library.
`examples/common/` holds optional recipes: spatial embedding,
augmentation, and grid-to-vertex placement.

**Types:** every value is `float`; sizes and indices are `size_t`.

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

| What you did | Why `Backward` throws |
|--------------|-----------------------|
| Called `Backward` with no `Loss` before it | There is no error to send back |
| Called `Backward` twice after one `Loss` | Each `Loss` is good for one `Backward` |
| Called `Forward` again between `Loss` and `Backward` | The loss was computed for the previous input |
| Called `Adam` or `LoadWeights` between `Loss` and `Backward` | The weights changed, so the loss no longer matches them |

### Typical mistakes

| Symptom / assumption | Fix |
|----------------------|-----|
| Throw on `Forward` | Span length must equal `core->N()`; pack first |
| Construct throws on dim | Valid range is [4, 24] |
| Construct throws on z_max | 0 means "use dim"; any other value must be ≥ 2 |
| Construct throws on a Training knob | `lr` finite > 0, `lr_min_frac` in [0, 1], `lr_decay_epochs` ≥ 0, betas in [0, 1), `eps` finite > 0 |
| Loss looks huge | It is 0.5 × **sum** of squared error over the target width, not a mean |
| Throw on `Backward` | The calls are out of order; see [Call order](#call-order) |
| Loss never falls | Check the cycle order, and that `ZeroGrad` runs per batch, not per epoch |
| Learning rate never decays | Call `SetEpoch(epoch, num_epochs)` each epoch; `lr_min_frac = 1` also means constant |
| Second run behaves oddly | `Reset()` the Training; Adam moments and step count persist otherwise |
| `RestoreBest` did nothing | `restore_best` must be true in the config, and `Observe` must have seen a finite metric |
| `Observe` never snapshots | It wants **lower is better**: give it a loss or error rate, not an accuracy |
| Weights load rejected | `LoadWeights` requires the exact current weight count: same dim, z_max, and gather_span |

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

Things to know:

- **The config must match.** `dim`, `z_max` and `gather_span` set how
  many weights there are. `LoadWeights` throws if the count is wrong.
- **The seed does not matter on load.** It only sets the initial
  weights, which `LoadWeights` replaces.
- **The reloaded network gives the same output.** On the same build,
  `Forward` reproduces the original bit for bit.
- **Training state is not part of the model.** The Adam moments, step
  count and best snapshot live in `Training` and cannot be saved. To
  keep training a loaded model, construct a new `Training`; Adam starts
  from scratch.

### The Raman examples' file format

The Raman examples carry a ready-made recipe: a small header plus the
weights, with a config check on load
([BaselineExtractor](../examples/RamanBaseline/BaselineExtractor.cpp)).

- The magic is `LCN3`. Its header also records the example's bin
  placement.
- A file with any other magic is refused.

The Python package pickles the same weights with its constructor
arguments; see [Python_SDK.md](Python_SDK.md#model-persistence).

## Limitations

**Threads**

- One `Core` + `Training` pair is **not thread-safe**: do not call it
  from two threads at once.
- Separate pairs on separate threads are independent.
- The library itself is single-threaded. Parallelism is the caller's
  job; see [Data-parallel training](#data-parallel-training).

**Lifetime and ownership**

- The Core must **outlive** the Training, which holds a reference to it.
- Neither class can be copied or moved. `Core::Create` returns a
  `unique_ptr`; heap-allocate the `Training` too if it must change
  hands.

**Cost per sample**

- `Forward` is `z_max × N × dim × gather_span` multiply-adds, plus one
  tanh per vertex at every depth but the last.
- `Backward` is roughly twice the forward.

**Memory**

- Weights: `N × dim × gather_span × z_max` floats.
- History stack: `(z_max + gather_span) × N` floats.
- `Training` adds up to four weight-sized buffers (the gradient, two
  Adam moments, and the snapshot when `restore_best` is on), plus one
  buffer the size of the history stack.
- Example: the dim-12 Raman run has about 1.6 M weights, so roughly
  30 MB in all.

**Not included**

- There is no built-in noise, augmentation, or packing helper. Add
  those around the loop; `examples/common/` has optional recipes.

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
| Core | The network: owns the weights and runs Forward. |
| Training | Friend class: Backward, Adam, cosine learning rate, restore-best. |
| CoreConfig, TrainingConfig | The two structs of constructor settings. |
| HypercubeLCNCore | The CMake target: `Core.cpp` and `Training.cpp` as a static library. |
| HYPERCUBE_ARCH | CMake cache variable that sets the `-march` flag. |
| dim | Hypercube dimension. Valid range [4, 24]. |
| N | Vertex count, N = 2ᵈⁱᵐ. Field length. |
| vertex, v | A cube address, an integer 0 .. N−1. Its neighbors are the dim addresses one bit-flip away. |
| field | Length-N float vector on the cube, indexed by vertex (the host packs domain data). |
| x | An input field. |
| depth, z_max | One gather-and-write over all vertices; z_max of them per pass. Config 0 means use dim. |
| gather_span | Lookback window width, 2…6: how many of the most recently written fields each depth reads. |
| history stack | The buffer of fields a pass writes: leading zeros, the input, then one field per depth. |
| axis | One of the dim bit positions of a vertex address. |
| tap | One field in the lookback window. |
| weights | All trainable weights: depth, axis, tap, vertex. Length N × dim × gather_span × z_max. |
| seed | Seed for the initial weight draw. |
| Xavier-style | Initial weights scaled so a sum of dim × gather_span products keeps about the size of its inputs: standard deviation 1 / √(dim × gather_span). |
| host | Your code around the library. Host packing is how it places domain data on the N vertices. |
| width | Length of one target, 1 .. N. |
| masked loss | A target narrower than N constrains only vertices 0..width−1. |
| free hidden vertices | The unconstrained rest of the cube — computation without loss. |
| SSE | Sum of squared errors between output and target over the target's width. |
| gradient | Derivative of the loss with respect to every weight, summed over the samples since `ZeroGrad`. |
| batch | The samples whose gradients are summed before one Adam step. |
| epoch | One pass over the sample set. |
| Adam | The optimizer: each step is the gradient's running mean divided by its running magnitude, times lr. |
| lr | Learning rate: the Adam step size. |
| cosine schedule | lr falls along a half cosine from `lr` to `lr × lr_min_frac` over the horizon. |
| horizon | Number of epochs the cosine schedule spans: `lr_decay_epochs`, or `num_epochs` when that is 0. |
| restore-best | Keep a copy of the weights from the epoch with the lowest observed metric and write it back at the end. |
| snapshot | That copy of the weights. |
| striped target | A class target on all N vertices: vertex v belongs to class v % num_classes; +1 on the correct class's vertices, −1 on the others. |
| masked target | A class target on the first num_classes vertices only: +1 at the label, −1 elsewhere. |
| num_classes, label | The number of classes, and the correct class of one sample. |
| master, worker | In data-parallel training: the pair that owns the Adam step, and the pairs that compute per-thread gradients. |
| LCN3 | Magic string of the Raman examples' weight-file format. |
