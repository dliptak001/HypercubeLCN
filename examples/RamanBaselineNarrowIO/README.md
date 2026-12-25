# Raman Baseline Extraction, Narrow IO

In the [dim-11 baseline](../RamanBaseline/README.md), every vertex of
the cube carries a spectrum bin: all 2048 vertices are both input and
output.

This example uses a larger cube, so that half the vertices carry
neither. "Narrow IO" means the input and output use only part of the
cube. The question is whether those extra vertices train, and whether
they help.

They do, a little: validation RMSE falls from 1.477 to 1.451, a 2 %
improvement, for about twice the weights.
Training takes 7 min 42 s.

## How the example works

**A cube twice the size.** dim 12, so 4096 vertices. The spectrum
still has 2048 bins.

**Where the spectrum goes.** On vertices 0 to 2047, in the same
Gray-code order as the baseline. Vertices 2048 to 4095 get zeros as
input. Each of those extra vertices is connected to one spectrum
vertex and to 11 other extra vertices.

**The loss.** Only vertices 0 to 2047 are compared with the target.
The extra vertices have no target of their own, so they are trained
only through their effect on the spectrum vertices.

**Everything else matches the baseline:** the data, normalization and
scoring, the 6 layers, `gather_span`, seed, learning rate, 350 epochs,
batch 24 and 8 threads. The weight count rises to 1,179,672, because the cube
has twice the vertices and each has 12 neighbors, not 11.

To run it: train with `lcn_raman_narrow`, write chosen predictions
with `lcn_raman_narrow_extract`, and plot them with this folder's
`plot_extracted.py`. They work like the baseline's programs, which are
described in [examples/README.md](../README.md).

## Results

The dataset is LCOHard: 10,000 training spectra and 2,000 validation
spectra. Scores are RMSE in raw counts.

| Cube | Vertices carrying the spectrum | Training | Validation | Training time |
|------|--------------------------------|---------:|-----------:|--------------:|
| dim 11, N = 2048 | all 2048 | 1.418 | 1.477 | 2 min 13 s |
| **dim 12, N = 4096** | **2048 of 4096** | **1.383** | **1.451** | **7 min 42 s** |

The times are for all 350 epochs on
eight threads of a laptop processor (Intel Core i9-13900HX),
and include scoring the validation set after every epoch.

The network has 1,179,672 weights.

## The extracts

The same four validation spectra as the
[baseline's figure](../RamanBaseline/README.md#the-extracts), 351 to
354. Grey is the raw spectrum, red the true baseline, blue the
extract. The blue is drawn on top of the red and covers it almost
everywhere, so little red shows: where you see only blue, the extract
and the true baseline agree.

![Narrow-IO extract, Validation 351 through 354](extracted_baselines_narrowIO.png)

The extract follows not only the baseline's overall shape but also
its point-to-point noise, which is clearest in 352.

## Settings

These are set in [NarrowConfig.h](NarrowConfig.h), which starts from
the baseline's settings and changes the cube and the layout:

| Setting | Value |
|---------|-------|
| Cube | dim 12, N = 4096 |
| Layout | A 2 × 2048 grid (`shape = {2, 2048}`): row 0 is the spectrum, row 1 is zeros |
| Placement | Gray code (`AxisGray`): row 0 lands on vertices 0 to 2047, row 1 on 2048 to 4095 |
| Network | 6 layers (`z_max`), `gather_span` 4, the baseline's seed |
| Weights | 1,179,672 ((N × dim + 1) × gather_span × z_max) |
| Training | As the baseline: 350 epochs, batch 24, learning rate 0.005 falling to 1 % of that, `restore_best` on, 8 threads |
| Model file | `C:/HypercubeLCN/RamanModels/narrow12.w` |
| Extract folder | `C:/HypercubeLCN/RamanModels/extracted_narrow` |

The dataset, normalization and the rest of the settings are the
baseline's; see [its README](../RamanBaseline/README.md).

## Definitions

| Symbol / term | Meaning |
|---------------|---------|
| narrow IO | The input and output use only part of the cube: here 2048 of 4096 vertices. |
| dim, N | Hypercube dimension and vertex count. Here dim 12, so N = 4096. |
| bin | One of the 2048 spectral positions, in wavenumber order. |
| vertex | A cube address, 0 … N−1. It is connected to the dim vertices whose numbers differ from its own in one bit. |
| spectrum vertices | Vertices 0 to 2047, which carry the spectrum and the target. |
| extra vertices | Vertices 2048 to 4095: zero input, no target. Called free hidden units elsewhere in this repository. |
| placement, AxisGray | Which vertex each bin is written to. AxisGray puts bin i on vertex `i XOR (i >> 1)`, so adjacent bins are cube neighbors. |
| z_max | Number of layers. |
| gather_span | The lookback: how many of the most recent layers each layer reads. |
| LCOHard | The Raman dataset: 10,000 training spectra and 2,000 validation spectra. |
| restore_best | Keep the weights of the epoch with the lowest validation RMSE, not the last epoch. |
