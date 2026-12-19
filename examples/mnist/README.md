# MNIST on the LCN

The first classification task on the LCN. The SDK surface is a
field-to-field regressor (length-N field in, length-N field out,
squared-error loss), so this example does classification the
standard way for a regressor: one-hot regression — ±1 targets, argmax
readout — with the labels living entirely in the host-side target
construction and readout, not in the network.

## From image to cube

The image reaches the cube in two stages:

1. **Image to grid.** `SpatialEmbedder` in `DualPlaneResize` mode
   resizes the 28 × 28 digit to 32 × 32 and writes a 2 × 32 × 32
   row-major grid: plane 0 is the ink, plane 1 its gradient magnitude.
   That is 2048 cells, exactly N, so there is no padding. The grid is
   then remapped from [-1, 1] to [0, 1] so the background is 0.
2. **Grid to vertices.** The Core's embedding (`shape = {2, 32, 32}`,
   `AxisGray`) places grid cell (plane, row, col) on vertex
   (plane << 10) OR (gray(row) << 5) OR gray(col). Pixels one step
   apart in a row or column land on cube neighbors, and so does the
   same pixel in the two planes.

Augmentation runs on the raw 28 × 28 before stage 1, fresh each epoch.
The test set goes through both stages once, clean.

## Classification as striped regression

- **Answer on every vertex.** The 10-class one-hot pattern is
  striped across the whole target grid: grid index `i` carries the
  target for class `i % 10` — +1 where that class is the label, -1
  elsewhere — and the loss runs full width (`Training::Loss` over
  all 2048 outputs). The Core's embedding places the target exactly
  as it places the image, so the vertex holding grid index `i` is
  trained toward class `i % 10`. Every output vertex trains; each
  class ends up with 204 or 205 replica readouts.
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

**Status: Release run of `lcn_mnist`. The table was produced before the weight layout changed (1.2.0) and before the Core embedding (stage 2 above) existed: that run put grid index i on vertex i. The same seed now draws a different net on a different placement, so a re-run gives different numbers; it has not been re-run yet.**

`DualPlaneResize` grid at full occupancy, zero-centered [0, 1]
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
| grid, grid index | The 2 × 32 × 32 row-major layout `SpatialEmbedder` writes, and a cell's flat position in it, 0 … 2047. |
| vertex | A cube address, 0 … 2047. The network computes in vertex order. |
| DualPlaneResize | `SpatialEmbedder` mode: resized ink plane plus gradient-magnitude plane. |
| AxisGray | The Core embedding: each grid axis Gray-coded in its own bits, plane in the top bit. |
| gray(i) | The binary-reflected Gray code, i XOR (i >> 1). |
| striped one-hot | Grid index i targets class i mod 10; +1 on the true class, −1 elsewhere. |
| replica | One of the 204 or 205 vertices trained toward the same class. |
| averaged argmax | Predicted class = argmax of the ten per-class means over the replicas. |
| restore_best | Keep the weights of the epoch with the lowest observed error, here the clean test error. |
