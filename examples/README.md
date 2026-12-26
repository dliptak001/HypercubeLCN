# HypercubeLCN examples

Four worked examples of the `Core` / `Training` library, built as six
programs:

| Program | What it does |
|---------|--------------|
| `lcn_raman` | Trains the Raman baseline extractor, scores it, saves the weights |
| `lcn_raman_extract` | Loads saved weights and writes chosen predictions to disk |
| `lcn_raman_narrow` | The same task on a dim-12 cube, using half its vertices for input and output |
| `lcn_raman_narrow_extract` | Writes predictions from that model |
| `lcn_mnist` | MNIST digit classification on a dim-11 cube |
| `lcn_dct` | Learns a 1,024-value cosine transform from examples, on a dim-10 cube |

Every setting is a `constexpr` near the top of a source or header file.
There are no command-line arguments: change the constant, rebuild, run.

## The examples

### Raman baseline (dim 11)

A Raman spectrum is 2048 amplitudes: sharp molecular peaks on a slow,
unwanted background (mostly fluorescence). The task is regression from
the spectrum to that background, so it can be subtracted and the peaks
measured cleanly.

With `dim = 11` the cube has N = 2048 vertices, one for each spectral
bin.

**Placement.** A vertex is connected only to the vertices whose
numbers differ from its own in one bit, so where a bin is put decides
which other bins it is connected to. The example orders the bins by
Gray code (bin i on vertex `i XOR (i >> 1)`), which keeps bins that are
side by side in the spectrum connected on the cube. In the code this
is the `AxisGray` mode of [common/Embedding.h](common/Embedding.h).

**Configuration.** It is in
[RamanBaseline/BaselineExtractor.h](RamanBaseline/BaselineExtractor.h),
in `MakeCoreConfig()`, `MakeTrainConfig()` and `MakeGridConfig()`:

- `z_max = 6`, `gather_span = 4`
- learning rate `1e-2`, falling to 1 % of that
- `restore_best` on
- `kEpochs = 350`, `kBatch = 24`

The write-up and results are in
[RamanBaseline/README.md](RamanBaseline/README.md).

### Raman, narrow IO (dim 12)

The same task on a dim-12 cube. The spectrum uses 2048 of the 4096
vertices. The other 2048 are free hidden units: their input is zero,
and the loss ignores their output.

It scores 1.334 validation RMSE against the baseline's 1.446, and
trains in 3 min 55 s against 2 min 4 s.

The write-up and results are in
[RamanBaselineNarrowIO/README.md](RamanBaselineNarrowIO/README.md).

### MNIST

Digit classification on a dim-11 cube, the first classification task on
the LCN:

- **Input:** the 28 × 28 image is resized onto two 32 × 32 planes, the
  ink and its gradient magnitude. Together they fill the 2048 vertices.
- **Target:** striped. Vertex `v` belongs to class `v % 10`; the target
  is +1 on the correct class's vertices and −1 on the others.
- **Prediction:** the class whose vertices have the highest mean
  output.
- **Augmentation:** each epoch, every training digit gets a small
  random rotation, scale, shift, shear and noise before it is resized.
- **Noise sweep (optional):** scores the trained network on test images
  with increasing added noise.

The recorded run scores 99.32 % test accuracy and trains in 5.0
minutes. The write-up, the results and the data files it needs are in
[mnist/README.md](mnist/README.md).

### Cosine transform

Learning a known linear transform, the 1,024-value DCT-II, from random
signals and their exact transforms. The program makes its own data, so
this is the example to run first: there is nothing to download.

A fast DCT is exact and far cheaper. The example is a test with a known
answer, not a replacement. The write-up is in
[dct/README.md](dct/README.md).

## Raman data

The dataset is a release asset of the
[HypercubeAIData](https://github.com/dliptak001/HypercubeAIData)
repository (about 75 MB zipped, roughly 1 GB unpacked). Download
[RamanSpectraLCOHard.zip](https://github.com/dliptak001/HypercubeAIData/releases/download/v1.0/RamanSpectraLCOHard.zip)
and unpack it into `C:\HypercubeAI\data`, so the tree is:

```text
C:\HypercubeAI\data\RamanSpectraLCOHard\
  Training\      0.data.txt, 0.label.txt, 1.data.txt, ...
  Validation\    same layout
```

The four Raman programs read it from that path, which is
`kRamanDataRoot` in
[RamanBaseline/RamanPaths.h](RamanBaseline/RamanPaths.h).

Each `.data.txt` is one spectrum: 2048 comma-separated floats on one
line. The matching `.label.txt` is its true baseline.

**Normalization.** An LCN **requires** every input value to be in
`[-1, 1]`, and scaling is the caller's job. Here each spectrum is scaled
to that range using its own minimum and maximum. Its label is scaled with the same two numbers (the
spectrum's, not the label's own), so a prediction converts straight
back to real counts.

The epoch log has one column in each unit:

- `train_loss (norm)`: the training loss, in scaled units.
- `eval_rmse (counts)`: the validation RMSE, in real counts.

## `lcn_raman`: train and score

What a run does:

1. Loads `kTrainSamples` spectra from `Training` and `kTestSamples`
   from `Validation`. Both constants are at the top of
   [RamanBaseline/lcn_raman.cpp](RamanBaseline/lcn_raman.cpp); 0 means
   the whole split.
2. Trains for `kEpochs` epochs with batch size `kBatch`.
3. After each epoch, prints the training loss and the RMSE over the
   first `kEval` validation spectra (all of them by default).
4. Saves the weights to a `.w` file, reloads them into a fresh
   extractor, and checks that both give the same output on one
   spectrum.
5. Prints the RMSE over the full training and validation splits.

**Which epoch is kept.** The per-epoch validation RMSE is the score
`restore_best` uses, so the run ends on the epoch with the lowest
validation RMSE, not the last one.

**The weight file.** Its path is `kRamanModelStem` plus `.w`, under
`C:/HypercubeLCN/RamanModels/`. The file starts with a four-character
tag, `LCN5`, that marks it as this format. After the tag come dim,
`z_max`, `gather_span`, and the extractor's placement (mode and shape),
then the weights and the shared numbers. Loading refuses a file whose
tag or any of those values does not match. Files from 2.0.0 or earlier
are refused; train again.

**Scoring without training.** Set `kSkipTrain = true` to load an
already-saved `.w` file and score it.

## `lcn_raman_extract` and the plot

`lcn_raman` prints only overall RMSE. To look at individual
predictions, run `lcn_raman_extract`.

Its settings are at the top of
[RamanBaseline/lcn_raman_extract.cpp](RamanBaseline/lcn_raman_extract.cpp):
the split (`kSplit`), the spectra (`kIndices`), and the output folder
(`kOutDir`).

It loads the saved weights, predicts a baseline for each listed
spectrum, and writes:

- one `{index}.pred.txt` per spectrum
- a `manifest.txt` recording the model, the split and the indices

[RamanBaseline/plot_extracted.py](RamanBaseline/plot_extracted.py)
reads that manifest, so the list of spectra is kept in one place. It
saves two figures: `extracted_baselines.png` overlays each spectrum, its
true baseline and the prediction, and `baseline_removed.png` shows each
spectrum with the prediction subtracted. It needs numpy and matplotlib.

The narrow-IO example has its own two programs and plot script, which
work the same way.

## Folder layout

```text
examples/
  README.md               this file
  common/
    print_config.h            prints a run's Core / Training settings
    Embedding.*               grid order <-> vertex order (AxisGray, HilbertGray)
    pack_field.h              pack a short pattern into a length-N field
    find_data_dir.h           MNIST IDX location check
    SpatialEmbed.*            image -> cube embedding (HypercubeCNN port)
    SpatialAug.*              affine/elastic/noise augmentation (HypercubeCNN port)
  RamanBaseline/
    README.md                 the dim-11 baseline: task, results, figure
    lcn_raman.cpp             train-and-score entry point
    lcn_raman_extract.cpp     extraction entry point
    BaselineExtractor.*       Core + Training wrapper, bin placement; the config lives here
    RamanDataset.*            split loading
    RamanNorm.h               the [-1, 1] normalization
    RamanScore.h              RMSE in counts
    RamanExtract.*            prediction writing and the manifest
    RamanPaths.h              data root and model stem
    plot_extracted.py         the two plots
    extracted_baselines.png   the README's figure
    baseline_removed.png      the same spectra with the prediction subtracted
  RamanBaselineNarrowIO/
    README.md                 the dim-12 narrow-IO experiment and results
    NarrowConfig.h            dim-12 config, model stem, extract dir
    lcn_raman_narrow.cpp      train-and-score entry point
    lcn_raman_narrow_extract.cpp   extraction entry point
    plot_extracted.py         the two plots (reads extracted_narrow)
    extracted_baselines_narrowIO.png   the README's figure
    baseline_removed_narrowIO.png      the same spectra with the prediction subtracted
  mnist/
    README.md                 the MNIST example: scheme and results
    lcn_mnist.cpp             train-and-score entry point
    mnist_idx.h               MNIST IDX loader
  dct/
    README.md                 the cosine transform example: data, value order, settings
    lcn_dct.cpp               train-and-score entry point
    plot_dct.py               plots one test signal's exact and learned transforms
    learned_dct.png           the README's figure
```

The narrow-IO example reuses the baseline folder's helpers
(`BaselineExtractor`, dataset, scoring, extraction) via the include
path; only its config and entry points are its own.

## Definitions

| Symbol / term | Meaning |
|---------------|---------|
| Core, Training | The library's network class and its trainer. |
| dim, N | Hypercube dimension and vertex count, N = 2<sup>dim</sup>. |
| bin | One of a spectrum's 2048 positions, in wavenumber order. |
| placement, AxisGray | Which vertex each bin is written to. AxisGray puts bin i on vertex `i XOR (i >> 1)`, so adjacent bins are cube neighbors. |
| z_max | Number of depths (layers). |
| gather_span | The lookback: how many of the most recent layers each depth reads. |
| free hidden units | Vertices that carry neither input nor target: fed zeros, and ignored by the loss. |
| restore_best | Keep the weights of the epoch with the lowest validation RMSE. |
| shared numbers | The few trained numbers that all vertices share: `Core::Shared()`. |
| .w file, LCN5 | The saved weights, and the four-character tag at the start of the file. |
| DCT-II | The most common form of the discrete cosine transform. |
| manifest.txt | The extractor's record of model, split and indices, read by `plot_extracted.py`. |
