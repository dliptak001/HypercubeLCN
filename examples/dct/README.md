# Learning a cosine transform

The network learns a discrete cosine transform of 1,024 values from
examples alone. It is shown random signals and their exact transforms,
and is never given the formula.

The transform is the standard one, the DCT-II, taken over all 1,024
values at once. It is scaled so that a signal and its transform have the
same size.

## What it is good for

**Not for computing a cosine transform 😄.** A fast DCT gives the exact
answer with roughly 5,000 multiplications. This network has 573,440
weights and gives a close approximation.

## The data

There is nothing to download. The program makes 14,000 signals of normal
random numbers and computes their transforms exactly:

| Set | Signals | Used for |
|-----|---------|----------|
| Training | 10,000 | Training the weights |
| Validation | 2,000 | A score after every epoch, to follow the training |
| Test | 2,000 | One score at the end. It plays no part in any choice |

## From signal to field

1. **Scale.** The signal is multiplied by 0.02. An LCN needs every input
   in [−1, 1], and the cosine transform is linear, so small values are
   better still: tanh is close to linear only near zero. Results are
   divided by 0.02 again.
2. **Order the inputs.** The even positions go in first, going up, then
   the odd ones, going down.
3. **Order the outputs.** The coefficient at vertex v is the one whose
   number is v with its bits read backwards.

The two orders are common in fast algorithms for this transform, which
combine values whose positions differ in one bit. Those are the
connections the network has. The order changes only where each value
sits, not the values.

## Running it

Build and run `lcn_dct`. Every setting is a `constexpr` near the top of
[lcn_dct.cpp](lcn_dct.cpp):

| Setting | Value |
|---------|-------|
| `dim`, `z_max`, `gather_span` | 10, 14, 4 |
| `lr`, `lr_min_frac` | 0.08, falling to 0.05 % of that |
| `kEpochs`, `kBatch` | 350, 24 |
| `kScale` | 0.02 |
| `kThreads` | 8. The results are the same for any number |

`z_max` matters most. Ten layers, one for each dimension, are enough for
every input to reach every output, but 14 give a much lower error.

Each epoch prints the validation error. The last lines give the training
time and the errors on all three sets.

The program also writes one test signal and both of its transforms, the
exact one and the network's, to `C:\HypercubeLCN\Dct`.
[plot_dct.py](plot_dct.py) draws them and saves `learned_dct.png`. It
needs numpy and matplotlib.

## Results

The recorded run, with the settings above and seed 1:

| Metric | Value |
|--------|-------|
| Test error | **0.0017** |
| Validation error | 0.0017 |
| Training error | 0.0017 |
| Training time | **3.0 min** on 8 threads of a laptop processor (Intel Core i9-13900HX) |

The time includes scoring the 2,000 validation signals after every
epoch. All the scores are on random signals like the ones it trained on.

The error depends on the seed. Seeds 2, 3 and 4 gave test errors of
0.0010, 0.0013 and 0.0009, which makes the average over the four 0.0012.

The figure shows one of the test signals.

![A random test signal, its exact and learned transforms, and the difference between them](learned_dct.png)

## Definitions

| Symbol / term | Meaning |
|---------------|---------|
| LCN | Locally Connected Network: the library's `Core` and `Training` classes. |
| dim, N | Hypercube dimension and vertex count. Here dim 10, so N = 1024. |
| vertex | A cube address, 0 … 1023. |
| field | N floats, one per vertex. |
| z_max | Number of layers. |
| gather_span | The lookback: how many of the most recent layers each layer reads. |
| DCT-II | The most common form of the discrete cosine transform. |
| size | A signal's root mean square. |
| error | Root-mean-square error. The random signals have a size of about 1, so always answering zero scores 1.0. |
