# Raman Baseline Extraction

A Raman spectrum is an array of intensity values: sharp molecular
peaks sitting on a slow fluorescence background, the baseline. The task
is to recover that baseline, so that it can be subtracted and leave
only the peaks. In this dataset the spectrum's random noise is part of
the baseline.

This is where conventional methods fail. Polynomial fits, asymmetric
least squares and ordinary convolutional networks follow the baseline
where there are no peaks, then either rise into the peaks or dip under
them.

## How the example works

**One vertex for each bin.** A spectrum has 2048 values, called bins.
A dim-11 cube has 2<sup>11</sup> = 2048 vertices, so every bin gets a vertex of
its own.

**Which bin goes on which vertex.** A vertex is connected only to the
vertices whose numbers differ from its own in one bit. The example
places the bins in Gray-code order, bin i on vertex `i XOR (i >> 1)`,
so that bins next to each other in the spectrum are always connected.
The network's output is put back into bin order afterwards.

**The network.** Six layers (`z_max = 6`). Each layer reads the
outputs of the four before it (`gather_span = 4`), with the input
counted as one of them. A vertex reads its neighbors and itself (the
self-tap).

To run it: train with `lcn_raman`, write chosen predictions with
`lcn_raman_extract`, and plot them with `plot_extracted.py`. The
programs and their settings are described in
[examples/README.md](../README.md).

## Results

The dataset is LCOHard: 10,000 training spectra and 2,000 validation
spectra. Scores are RMSE in raw counts.

| Split | RMSE |
|-------|-----:|
| Training | 1.381 |
| Validation | 1.446 |

Training takes **2 min 4 s**. That is all 350 epochs on
eight threads of a laptop processor (Intel Core i9-13900HX),
and it includes scoring the validation set after every epoch. The
validation score also decides which epoch is kept, so it may be slightly
better than the score on spectra that played no part in that choice.

The network has 540,672 weights, stored in two bytes each, and 288
numbers that all vertices share.

The extract recovers the random noise along with the baseline, so
subtracting it from a spectrum leaves pristine peaks.

A dim-12 cube does better. It has 4096 vertices: the spectrum
uses 2048 of them, and the other 2048 get no input and no target. It
reaches **1.334** validation in 3 min 55 s. That experiment is
[RamanBaselineNarrowIO](../RamanBaselineNarrowIO/README.md).

### Against the fixed preprocessors

The sibling repositories ran this same task, with the same splits,
normalization and scoring. Each puts a fixed random preprocessor in
front of a small trained readout of one convolutional layer and one
channel. Their scores are from the
[HypercubeCascade example](https://github.com/dliptak001/HypercubeCascade/blob/main/examples/RamanBaselineExtraction/README.md):

| Project | What is trained | Training | Validation |
|---------|-----------------|---------:|-----------:|
| HypercubeEtalon | readout only | 4.705 | 4.767 |
| HypercubeCascade | readout only | 4.779 | 4.819 |
| HypercubeWTF | readout only | 4.714 | 4.756 |
| **HypercubeLCN** | **everything** | **1.381** | **1.446** |

## The extracts

The figure shows four validation spectra, 351 to 354. Grey is the raw
spectrum, red the true baseline, blue the extract. The blue is drawn
on top of the red and covers it almost everywhere, so little red
shows: where you see only blue, the extract and the true baseline
agree.

![LCN extract, Validation 351 through 354](extracted_baselines.png)

## Settings

All of these are set in [BaselineExtractor.h](BaselineExtractor.h):

| Setting | Value |
|---------|-------|
| Cube | dim 11, N = 2048 |
| Placement | Gray code (`AxisGray`) |
| Network | 6 layers (`z_max`), `gather_span` 4, seed 4 |
| Weights | 540,672 (N × dim × gather_span × z_max), plus 288 shared numbers ((dim + 1) × gather_span × z_max) |
| Training | 350 epochs, batch 24 |
| Learning rate | 0.01, falling along a cosine curve to 1 % of that over the full run |
| Kept epoch | `restore_best` on |
| Threads | `kThreads = 8`. `0` means half the logical CPUs. The results are the same for any number. On Windows, on a processor with fast and slow cores, each thread is pinned to a fast core of its own, which keeps run times steady |

## Dataset

The programs read the data from a fixed folder. The download and
install steps are in [examples/README.md](../README.md).

```text
C:\HypercubeAI\data\RamanSpectraLCOHard\
  Training\
  Validation\
```

| Split | Spectra | Index range |
|-------|---------|-------------|
| Training | 10,000 | `0` … `9999` |
| Validation | 2,000 | `0` … `1999` |

Both splits use the same numbers as file names, in their own folders.
They are different spectra.

Each spectrum `X` is three files, and each split has one shared axis
file:

```text
X.data.txt      the input spectrum
X.label.txt     the true baseline (the training and scoring target)
X.peaks.txt     not used by this example
xaxis.txt       2048 wavenumbers, used only to label the plot's x axis
```

Every file is one line with no header: 2048 comma-separated
floating-point values.

## Normalization

Each spectrum is scaled to [−1, 1] by its own minimum and maximum, and
its label is scaled by the same two numbers. The network trains on
scaled values, and predictions are converted back to counts before
they are scored.

## Definitions

| Symbol / term | Meaning |
|---------------|---------|
| LCN | Locally Connected Network: the library's `Core` and `Training` classes. |
| baseline | The slow fluorescence background under a spectrum's peaks. |
| dim, N | Hypercube dimension and vertex count. Here dim 11, so N = 2048. |
| bin | One of the 2048 spectral positions, in wavenumber order. |
| vertex | A cube address, 0 … N−1. |
| placement, AxisGray | Which vertex each bin is written to. AxisGray puts bin i on vertex `i XOR (i >> 1)`, so adjacent bins are cube neighbors. |
| z_max | Number of layers. |
| gather_span | The lookback: how many of the most recent layers each layer reads. |
| self-tap | Each vertex's read of its own value, through one trained number per layer and lookback step that all vertices share. |
| shared numbers | The scales that turn stored weights into their values, and the self-tap numbers. All vertices share them. |
| LCOHard | The Raman dataset: 10,000 training spectra and 2,000 validation spectra. |
| restore_best | Keep the weights of the epoch with the lowest validation RMSE, not the last epoch. |
