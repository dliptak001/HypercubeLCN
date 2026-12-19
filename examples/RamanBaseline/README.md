# Raman Baseline Extraction

A Raman spectrum is an array of intensity values: sharp molecular
peaks sitting on a slow fluorescence background, the baseline. The task
is to recover that baseline, so that it can be subtracted and leave
only the peaks and random noise.

This is where conventional methods fail. Polynomial fits, asymmetric
least squares and ordinary convolutional networks follow the baseline
where there are no peaks, then either rise into the peaks or dip under
them.

## How the example works

**One vertex for each bin.** A spectrum has 2048 values, called bins.
A dim-11 cube has 2^11 = 2048 vertices, so every bin gets a vertex of
its own.

**Which bin goes on which vertex.** A vertex is connected only to the
vertices whose numbers differ from its own in one bit. The example
places the bins in Gray-code order, bin i on vertex `i XOR (i >> 1)`,
so that bins next to each other in the spectrum are always connected.
The network's output is put back into bin order afterwards.

**The network.** Eight layers (`z_max = 8`). Each layer reads the
outputs of the four before it (`gather_span = 4`), with the input
counted as one of them.

To run it: train with `lcn_raman`, write chosen predictions with
`lcn_raman_extract`, and plot them with `plot_extracted.py`. The
programs and their settings are described in
[examples/README.md](../README.md).

## Results

The table is from a run made before two changes: the weight layout
changed in version 1.2.0, and the Gray-code placement was added (that
run put bin i on vertex i). A run today gives different numbers.

The dataset is LCOHard: 10,000 training spectra and 2,000 validation
spectra. Scores are RMSE in raw counts.

| Split | RMSE |
|-------|-----:|
| Training | 1.978 |
| Validation | 2.028 |

The validation score also picks which epoch is kept, so it is a
selection score, not a fully held-out one.

Validation sits only 0.05 counts above training, with 720,896 weights
trained on 10,000 spectra. Each spectrum supplies 2048 target values,
so the training set holds about 20 million of them.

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
| **HypercubeLCN** | **everything** | **1.978** | **2.028** |

The three fixed-preprocessor projects are within 0.06 counts of one
another, near 4.8. Training every weight brings the score to well
under half of that.

It costs more to train: this run backpropagated through eight layers
for 100 epochs, where the siblings fit one small readout.

A dim-12 cube does better still. It has 4096 vertices: the spectrum
uses 2048 of them, and the other 2048 get no input and no target. It
reaches **1.688** validation. That experiment is
[RamanBaselineNarrowIO](../RamanBaselineNarrowIO/README.md).

## The extracts

The figure shows four validation spectra, 351 to 354. Grey is the raw
spectrum, red the true baseline, blue the extract.

![LCN extract, Validation 351 through 354](extracted_baselines.png)

## Settings

All of these are set in [BaselineExtractor.h](BaselineExtractor.h):

| Setting | Value |
|---------|-------|
| Cube | dim 11, N = 2048 |
| Placement | Gray code (`AxisGray`). The recorded run predates it and put bin i on vertex i. |
| Network | 8 layers (`z_max`), `gather_span` 4, seed 934791766227647176 |
| Weights | 720,896 (N × dim × gather_span × z_max) |
| Training | 100 epochs, batch 48, Adam (β1 0.9, β2 0.999, ε 1e-8) |
| Learning rate | 0.005, falling along a cosine curve to 5 % of that over the full run |
| Kept epoch | `restore_best` on |
| Threads | `kThreads = 0`, which means half the logical CPUs |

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
| LCOHard | The Raman dataset: 10,000 training spectra and 2,000 validation spectra. |
| restore_best | Keep the weights of the epoch with the lowest validation RMSE, not the last epoch. |
| selection score | A score on data that also chose the model, so it is slightly optimistic. |
