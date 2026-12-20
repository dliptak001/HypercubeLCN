# HypercubeLCN - Change Log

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
