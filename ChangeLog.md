# HypercubeLCN - Change Log

## Unreleased
**Weights now take two bytes instead of four, in training too.** Training takes 3 bytes of memory for each weight (was 12): 2 for the weight and 1 for the direction it has been moving in. Running a network takes 2 (was 4). The fields of the batch come on top, and they take about 40 % less than before. **Models saved by 2.0.0 or earlier do not load; retrain them.**

### Two-byte weights
- Store each neighbor weight as a whole number from -32767 to 32767. All vertices share one trained scale for each depth, axis and tap, and the weight is `scale * stored / 32768`. The self-tap numbers stay floats.
- Train the two-byte weights directly, without a float copy. Changes smaller than one stored step are rounded up or down at random, so that they still add up. The random numbers follow from the seed, so a run can be repeated exactly, and the result is still the same for any number of threads.
- Keep one byte of optimizer state for each weight, the direction it has been moving in, where Adam's two running averages took eight. As in 2.0.0, the gradient is never stored.
- Speed: a forward pass reads half as many bytes of weights, and training moves a quarter as many, counting what the optimizer keeps. At dim 11 and 12 training takes about as long as with 2.0.0. Larger cubes have not been compared.
- Accuracy: the Raman examples score better than with 2.0.0, and MNIST about the same. The Walsh-Hadamard transform scores worse. The numbers are below.

### Two-byte fields
- Training saves what every depth wrote, for every sample, until the way back. Each of those values now takes two bytes, rounded to the nearest step of 1/32767. Only the gather_span + 1 layers in use are floats, and the input is read from your own array instead of being copied.
- The forward pass, the loss and the predictions do not use the rounded values. The gradient does: a value is off by up to about 0.003 % of the largest one.
- The examples score about the same and train in about the same time as with float fields.
- Do not change the inputs of a `Step` before it returns, from another thread for example. They are read on the way back too.

### Memory
Memory for training in batches of 32, calculated, not measured, for `z_max` = dim and a lookback of 4. It leaves out your own data. 1 MB is 1,000,000 bytes.

<table>
<tr><td colspan="3" align="center"><b>Network</b></td><td colspan="2" align="center"><b>Weights only</b></td><td colspan="2" align="center"><b>Batch's fields only</b></td><td colspan="2" align="center"><b>Everything, in training</b></td></tr>
<tr><td align="center"><b>dim</b></td><td align="center"><b>N</b></td><td align="center"><b>Weights</b></td><td align="center"><b>2.0.0,<br>12 bytes each</b></td><td align="center"><b>Now,<br>3 bytes each</b></td><td align="center"><b>2.0.0</b></td><td align="center"><b>Now</b></td><td align="center"><b>Total,<br>2.0.0</b></td><td align="center"><b>Total,<br>now</b></td></tr>
<tr><td align="right">8</td><td align="right">256</td><td align="right">65,536</td><td align="right">0.79 MB</td><td align="right"><b>0.20 MB</b></td><td align="right">0.46 MB</td><td align="right"><b>0.28 MB</b></td><td align="right">1.2 MB</td><td align="right"><b>0.53 MB</b></td></tr>
<tr><td align="right">10</td><td align="right">1,024</td><td align="right">409,600</td><td align="right">4.9 MB</td><td align="right"><b>1.2 MB</b></td><td align="right">2.1 MB</td><td align="right"><b>1.2 MB</b></td><td align="right">7.0 MB</td><td align="right"><b>2.7 MB</b></td></tr>
<tr><td align="right">12</td><td align="right">4,096</td><td align="right">2,359,296</td><td align="right">28.3 MB</td><td align="right"><b>7.1 MB</b></td><td align="right">9.4 MB</td><td align="right"><b>5.5 MB</b></td><td align="right">37.8 MB</td><td align="right"><b>13.7 MB</b></td></tr>
<tr><td align="right">14</td><td align="right">16,384</td><td align="right">12,845,056</td><td align="right">154 MB</td><td align="right"><b>38.5 MB</b></td><td align="right">41.9 MB</td><td align="right"><b>24.1 MB</b></td><td align="right">196 MB</td><td align="right"><b>68.1 MB</b></td></tr>
<tr><td align="right">16</td><td align="right">65,536</td><td align="right">67,108,864</td><td align="right">805 MB</td><td align="right"><b>201 MB</b></td><td align="right">185 MB</td><td align="right"><b>105 MB</b></td><td align="right">990 MB</td><td align="right"><b>328 MB</b></td></tr>
<tr><td align="right">18</td><td align="right">262,144</td><td align="right">339,738,624</td><td align="right">4,077 MB</td><td align="right"><b>1,019 MB</b></td><td align="right">805 MB</td><td align="right"><b>453 MB</b></td><td align="right">4,883 MB</td><td align="right"><b>1,554 MB</b></td></tr>
</table>

The READMEs and both SDK guides have this table, and one for running a network.

### The network
- One unusual batch can no longer throw the weights far off: a gradient counts as at most 4 times its usual size.
- The smallest `dim` is 7 (was 4).

### What you need to change
- Retrain saved models. The Python package refuses older pickles, and the Raman examples refuse older `.w` files, each with a message that says to retrain.
- Remove `beta1`, `beta2` and `eps`. Training has three settings left: `lr`, `lr_min_frac` and `lr_decay_epochs`.
- Remove `restore_best`. Training no longer keeps a copy of the best epoch's weights, which cost 2 more bytes for each weight; it ends on the last epoch. The setting is gone, and so are `Observe`, `RestoreBest`, `HasBest`, `BestEpoch` and `BestMetric`, and `observe`, `restore_best`, `has_best`, `best_epoch` and `best_metric` in Python. To keep an earlier epoch, copy the weights and shared numbers yourself.
- Check your learning rate. The default `lr` is 0.01 (was 0.005), and a rate tuned for 2.0.0 may not be the best one now.
- C++: `Core::Weights()` is a span of `int16_t` and holds the neighbor weights only. `Core::Shared()` holds the scales and the self-tap numbers. Save both, and pass both to `LoadWeights(weights, shared)`. `Training::Gradient` writes one value for each of the first, then one for each of the second.
- C++: `Core`, `CoreConfig`, `Training`, `TrainingConfig` and `CosineLR` are now in the namespace `lcn`. Write `lcn::Core`, or add `using namespace lcn;`.
- C++: if you compile the sources yourself, `AlignedFloats.h` is now `AlignedBlock.h`.
- CMake: a project that adds this folder now gets only the library, without the examples and tests. It is compiled as portable code there, not for the machine that builds; set `HYPERCUBE_ARCH=native` for the old behavior. You no longer need to set C++23 yourself.
- Python: `weights` is int16 and can no longer be assigned to. Use `load_weights(weights, shared)`, with the new `shared` property. `gradient` returns `(loss, grad, shared_grad)`, and `num_weights` counts the neighbor weights only.

### Examples
- The learning rate is 0.01, falling to 1 % of that, in both Raman examples and MNIST. It was 0.005, falling to 1 % for Raman and 5 % for MNIST.
- All scores are now from the last epoch. The 2.0.0 scores beside them are from its best epoch.
- Raman: validation RMSE is 1.449 at dim 11 (was 1.477) and 1.339 at dim 12 (was 1.451), with the same networks and seed. The run times and figures are updated to match.
- MNIST: 99.34 % test accuracy (was 99.24 %), with the same network and seed.
- New: `lcn_dct` learns a cosine transform of 1,024 values from examples. It makes its own data, random signals and their exact transforms. Its error on random signals it did not train on is 0.0012 on average over four seeds, where 1.0 means nothing was learned.

### Comparison with Butterfly networks
- The report is now a Markdown page, `docs/LCN_vs_Butterfly.md` (was a Word file). It has the scores, charts and training times of the two-byte LCN. The Butterfly networks were not run again, and the LCN's scores there are from before the two-byte fields.
- Raman baselines: a narrow win for the LCN, with an average error 4.3 % below the Butterfly's. It was called a tie at 1.5 %. The LCN's learning rate now falls to 1 % here (was 5 %), so not all of the gain comes from the new weights.
- Discrete cosine transform: the LCN's average error is 0.022 (was 0.041).
- Walsh-Hadamard transform: the LCN's average error is 0.024 (was 0.011), so it does worse than with four-byte weights. The Butterfly is still exact.
- The report now also says how far the LCN can go on the cosine transform: with four more layers and 350 epochs, its error is about 0.001. On Walsh-Hadamard, 350 epochs and more tuning bring the same LCN to 0.008. The Butterfly was not given extra weights or training.

## v2.0.0 (Dec 25, 2026)
Training now takes a whole batch in one call, and the library does its own threading. Training takes 12 bytes of memory for each weight, whatever the number of threads, plus the fields of the batch. It used to take 16 bytes plus 4 more for each thread when several shared the work. **Code that calls the trainer needs changes; saved models still load.**

### Training
- `Training::Step` takes a batch of inputs and targets, updates the weights and returns the loss. The threads share the work by splitting the vertices, not the examples, so no thread needs a gradient of its own.
- The result is the same, bit for bit, for any number of threads.
- Set the number of threads in `CoreConfig` with `threads` (1 by default). In Python it is an argument of `LCN`. In C++, `pin_threads` also ties each thread to a fast core on Windows processors that have fast and slow cores.
- `Core::Forward` also takes many fields at once and runs them on the same threads.
- A network that only runs forward takes 4 bytes of memory for each weight. In Python it used to take 16, because the trainer's memory came with it.
- Python: `LCN.load(path, threads=2)` loads a model onto a number of threads other than the one it was saved with.

### What you need to change
- C++: replace the loop of `Forward`, `Loss`, `Backward` and `Adam` with one call to `Training::Step`. `Training::Gradient` gives the gradient of a batch and changes nothing. `ZeroGrad`, `Loss`, `Backward`, `Adam`, `AccumulateGrad`, `BeginStep`, `StepPart`, `Grad` and `Core::CreateBorrowing` are gone, and so are the versions that take pointers.
- C++: remove your own training threads and set `threads`. If you compile the sources yourself, add `Workers.cpp` and link your system's thread library.
- C++: `Core::Weights()` is read-only. Use `LoadWeights` to set the weights.
- Python: call `step(fields, targets)` for a batch, or `fit` as before. `gradient(fields, targets)` returns the loss and the gradient. `zero_grad`, `loss`, `backward`, `adam`, `accumulate_grad` and `grad` are gone.
- Python: `forward` returns shape `(1, N)` for an input of shape `(1, N)`. It used to return `(N,)`.
- Weights keep their layout. Pickles from 1.5.0 and `.w` files from its Raman examples load.

### Examples
- The examples no longer run threads of their own for the network; `worker_pool.h` is gone. The MNIST example prepares the next batch of images on one side thread.
- Run times, with the same settings and threads: Raman at dim 12 takes 4 min 3 s (was 7 min 42 s), Raman at dim 11 takes 2 min 16 s (was 2 min 13 s), and MNIST, now with the side thread, takes 4.9 min (was 5.7).
- MNIST: 99.24 % test accuracy (was 99.32 %), with the same settings and seed. The new trainer leaves the Raman scores as they were.
- Raman: the learning rate now falls to 1 % of its starting value (`lr_min_frac` 0.01, was 0.05). Validation RMSE is 1.477 at dim 11 (was 1.504) and 1.451 at dim 12 (was 1.475), with the same networks and seed. The run times and figures are updated to match.

## v1.5.0 (Dec 23, 2026)
Each vertex now reads its own value as well as its neighbors'. On the Raman task at dim 11, with the same settings and seed, that takes the validation error from 1.569 to 1.504. This release also has the first side-by-side comparison with Butterfly networks. **Models saved by 1.4.0 or earlier do not load; retrain them.**

### The network
- Add the self-tap: at every depth, a vertex also adds its own value from each field in the lookback, times one trained number that all vertices share. There is one such number per depth and tap. It is always on, and there is no new setting.
- The gain depends on the network. At dim 12, where the spectrum fills only half the cube, the same change takes the Raman validation error only from 1.477 to 1.475.
- The cost is `gather_span * z_max` extra weights (24 in the Raman networks, on top of 540,672) and some speed: the same MNIST run takes 5.7 min, was 4.4.
- A seed gives the same neighbor weights as in 1.4.0. The self-tap numbers are drawn after them.

### What you need to change
- Retrain saved models. The Python package refuses older pickles, and the Raman examples refuse older `.w` files, each with a message that says to retrain.
- If you size or index the weights yourself, the count is now `(N * dim + 1) * gather_span * z_max`. The neighbor weights keep their places, and the self-tap numbers follow them. `Training::Grad()` has the same layout.
- Scale every input value to [-1, 1] before you pass it in. The docs did not say so before, and the quick starts broke the rule. The library does not check the values. Both SDK guides now show how to scale the inputs and targets, and how to convert the output back.
- The macOS wheels need macOS 15 or later (was 13). On an older macOS, pip compiles the source package.

### Fixes
- `Training::Backward` throws if no `Forward` has run. Calling `Loss` and then `Backward` on a new network used to give a zero gradient and no error.
- Release builds with Visual Studio use its own flags, `/O2 /fp:fast`. They were given GCC's.

### Comparison with Butterfly networks
- Add a report, `docs/LCN vs Butterfly.docx`: the LCN against networks built from Butterfly matrices (Dao et al., 2019), using those authors' own code for the matrix multiplication.
- Raman baselines: a tie, at about the same weight count.
- Discrete cosine transform, reordered to suit the hypercube: a clear win for the LCN, with an average error of 0.041 against 0.345 at about the same weight count.
- Walsh-Hadamard transform: a clear win for the Butterfly. One matrix learns the exact answer; the LCN's error is about 1 %, with 20 times the weights.
- Add `prior_work/`: the protocol, the code and a table of all 202 runs.

### Examples
- Raman: 6 layers (was 8), 350 epochs (was 100), 8 threads (was 4) and a new seed. Validation RMSE is 1.504 at dim 11 (was 1.641) and 1.475 at dim 12 (was 1.519), with a quarter fewer weights.
- MNIST: 99.32 % test accuracy (was 99.31 %), with the same settings.
- Raman: `plot_extracted.py` also draws each spectrum with its extracted baseline removed.

### Tests and docs
- Add a C++ smoke test of Core and Training. CI builds the library, the examples and the tests on Linux (x86 and ARM), Windows and macOS (Intel and Apple silicon), and nothing is published unless they pass.
- C++ guide: the recipe for your own CMake project now sets C++23, without which it did not compile on compilers that default to an older standard. The multi-thread steps now include `ZeroGrad`.
- Python guide: say how `fit` picks its best epoch, what a second `fit` carries over, and that `save` leaves out the optimizer state.

## v1.4.0 (Dec 20, 2026)
- Make the random numbers portable: a seed gives the same starting weights on every compiler and platform. The new `Rng.h` takes the bits of `std::mt19937_64` directly; the standard library's distributions and `std::shuffle` give different numbers on GCC, Clang and MSVC.
- Change the starting weights for every seed. Each weight is close to normal (the sum of twelve uniform integers) and never beyond 6 standard deviations, with standard deviation `1 / sqrt(dim * gather_span)` as before. Saved models hold their weights and are not affected.
- C++: `Core.cpp` includes the new header `Rng.h`. Add it when you compile the sources into your own project.
- Examples: shuffle the samples, augment and add noise with the portable draws. `SpatialAugmenter` takes a `std::mt19937_64`, and the MNIST augmentation seed uses all 64 bits.
- Examples: train Raman at batch 24 (was 48) and MNIST at batch 96 for 60 epochs (was batch 48 for 50).
- Example results: Raman validation RMSE 1.64 at dim 11 (was 1.89) and 1.52 at dim 12 (was 1.60); MNIST test accuracy 99.31 % (was 99.28 %).
- Python: add tests that rebuild the starting weights in Python integers and require a bit-for-bit match; put `Rng.h` in the source package.
- Docs: add a prior-work section on Butterfly, Kaleidoscope and Monarch matrices to both READMEs: what the LCN shares with them, where it differs, and that no head-to-head comparison is in the repository.
- Docs: shorten the HypercubeAI introduction and add clone steps for the Python example.

## v1.3.0 (Dec 19, 2026)
- Train much faster. With the same networks and schedules as 1.2.0: the Raman dim-11 example takes 1 min 4 s on 4 threads (was 22 min 23 s on 1 thread), the dim-12 narrow-IO example 3 min 2 s on 4 threads (was 1 h 37 min on 1 thread), and MNIST 4.4 min on 4 threads (was 30.3 min on 12 threads).
- Speed up the forward and backward passes: skip the taps that only read zero padding, vectorize the neighbor loops, and compute tanh with a vectorizable routine.
- Add `Core::CreateBorrowing`: a worker thread's network reads the main network's weights instead of keeping a copy.
- Add `Training::BeginStep` and `StepPart`: several threads share the gradient merge and one Adam step, with the same result as a single-thread step.
- Remove `tanh_last` (C++ and Python). The last depth always writes its raw sum, as `tanh_last=false` did; apply tanh to the output yourself if you want it confined. A model saved with `tanh_last=True` no longer loads; other 1.2.0 models do.
- Change the default `gather_span` from 2 to 3 (C++ and Python). Pass 2 to keep the old behaviour; saved models keep their own value.
- Fix Adam turning weights into NaN when a second moment is too small to be a normal float. It happened on threads other than the main one.
- Make `Backward` throw if the weights changed since the last `Forward`, for every network.
- Fix macOS builds with Apple Clang 17, which never recorded a best epoch and accepted an infinite `eps`. Clang builds now add `-fno-finite-math-only`.
- Examples: train on 4 threads, each pinned to a fast core on Windows processors that mix fast and slow cores.
- Examples: add grid-to-hypercube embeddings (`examples/common/Embedding`) and place the Raman spectra on the cube in Gray-code order.
- Example results: Raman validation RMSE 1.89 at dim 11 (was 2.03) and 1.60 at dim 12 (was 1.69); MNIST test accuracy 99.28 % (was 99.25 %).
- Python: `LCN(dim=...)` accepts any integer type, NumPy integers included; `fit` raises `ValueError` on an empty sample set.
- Python: the source package on PyPI holds Core and Training, so pip can compile it on a system that has no matching wheel. CI installs from it and runs the tests.
- Python: add tests for a tiny Adam gradient and for non-finite scores; build the macOS wheels on macos-15.
- Docs: plain-wording pass over the READMEs and both SDK guides; state what the wheels need; fix the hand-written training loops and the MinGW build recipe; remove forward.md and training.md.
