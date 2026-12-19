# MNIST on the LCN

The first classification task on the LCN. The SDK surface is a
field-to-field regressor (length-N field in, length-N field out,
squared-error loss), so this example does classification the
standard way for a regressor: one-hot regression — ±1 targets, argmax
readout — with the labels living entirely in the host-side target
construction and readout, not in the network.

## From image to cube

`SpatialEmbedder` in `DualPlaneResize` mode resizes the 28 × 28 digit
to 32 × 32 and writes a 2 × 32 × 32 row-major layout: plane 0 is the
ink, plane 1 its gradient magnitude. That is 2048 cells, exactly N, so
there is no padding. The field is then remapped from [-1, 1] to [0, 1]
so the background is 0, and goes to `Core::Forward` as-is: cell i of
the layout is vertex i.

Augmentation runs on the raw 28 × 28 before the embed, fresh each
epoch. The test set is embedded once, clean.

## Classification as striped regression

- **Answer on every vertex.** The 10-class one-hot pattern is
  striped across the whole output field: vertex `v` carries the
  target for class `v % 10` — +1 where that class is the label, -1
  elsewhere — and the loss runs full width (`Training::Loss` over
  all 2048 outputs). Every output vertex trains; each class ends up
  with 204 or 205 replica readouts.
- **Read the answer by averaged argmax.** Predicted class = the
  argmax of the ten per-class means over each class's replicas. No
  softmax; the fit pushes the right stripe toward +1 and the rest
  toward -1.

## Data

Uncompressed MNIST IDX files, read in place from `C:\HypercubeAI\data\mnist`:

```text
train-images-idx3-ubyte   train-labels-idx1-ubyte
t10k-images-idx3-ubyte    t10k-labels-idx1-ubyte
```

Train is 60000 images, test 10000.

## Results

**Status: Release run of `lcn_mnist`. The table was produced before the weight layout changed (1.2.0); the same seed now draws a different net, so a re-run gives different numbers with the same picture.**

`DualPlaneResize` embed at full occupancy, zero-centered [0, 1]
fields, striped targets over all 2048 outputs, augmentation on.
Network: dim 11, z_max 10, span 4, tanh off on the last depth,
901,120 weights, seed 234791766227647176. Schedule: 50 epochs at
batch 48, lr 5e-3 cosine-decayed to 5 %, restore-best on.
`restore_best` observes the clean test error — the same metric
reported below — so the restored epoch is selected on the test set;
there is no separate validation split.

| Metric | Value |
|--------|-------|
| Test accuracy (clean) | **99.25 %** |
| Train accuracy | 99.30 % |
| Best epoch (restored) | 43 of 50 |
| Wall time | 30.3 min at 12 threads |

For scale, the MNIST ladder runs roughly: logistic regression 92 %,
a good MLP 98 %, a small CNN 99.3 %. The LCN reaches the small-CNN
class with every weight untied — no shared kernels, so no built-in
translation prior; augmentation supplies the invariance instead.

## Definitions

| Symbol / term | Meaning |
|---------------|---------|
| LCN | Locally Connected Network: the trained hypercube, class `Core` + `Training`. |
| dim | Hypercube dimension. This example uses 11. |
| N | Vertex count, N = 2ᵈⁱᵐ = 2048. Field length. |
| z_max | Depth count. This example uses 10. |
| span, gather_span | Lookback window width. This example uses 4. |
| vertex | A cube address, 0 … 2047. Cell i of the `SpatialEmbedder` layout is vertex i. |
| DualPlaneResize | `SpatialEmbedder` mode: resized ink plane plus gradient-magnitude plane. |
| striped one-hot | Vertex v targets class v mod 10; +1 on the true class, −1 elsewhere. |
| replica | One of the 204 or 205 vertices trained toward the same class. |
| averaged argmax | Predicted class = argmax of the ten per-class means over the replicas. |
| restore_best | Keep the weights of the epoch with the lowest observed error, here the clean test error. |
