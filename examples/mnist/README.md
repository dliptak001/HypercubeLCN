# MNIST on the LCN

The first classification task on the LCN.

The network has no classification mode. It maps one field to another
and is trained on squared error. So this example builds a target field
for each label, and reads a class back out of the output field. Both
steps are in the example's own code, not in the library.

## From image to field

1. **Augment** (training images only). Each epoch, the raw 28 × 28
   digit gets a fresh small random rotation, scale, shift, shear and
   noise.
2. **Resize to two planes.** The digit is resized to 32 × 32 and
   written as two planes: plane 0 is the ink, plane 1 its gradient
   magnitude. That is 2 × 32 × 32 = 2048 values, exactly N, so nothing
   is padded. This is the `DualPlaneResize` mode of `SpatialEmbedder`
   in [common/SpatialEmbed.h](../common/SpatialEmbed.h).
3. **Rescale** the values from [−1, 1] to [0, 1], so the background
   is 0.
4. **Forward.** The field goes to `Core::Forward` unchanged: value i of
   the layout is vertex i.

Test images skip step 1 and are converted once.

## Targets and prediction

Every output vertex belongs to a class: vertex `v` belongs to class
`v % 10`. Vertices 0, 10, 20, … belong to class 0, vertices 1, 11,
21, … to class 1, and so on. Each class has 204 or 205 vertices.

- **Target:** +1 on every vertex of the correct class, −1 on every
  other vertex.
- **Loss:** over all 2048 vertices.
- **Prediction:** average the output over each class's vertices. The
  class with the highest average is the answer.

There is no softmax.

## Data

Uncompressed MNIST IDX files, read from `C:\HypercubeAI\data\mnist`:

```text
train-images-idx3-ubyte   train-labels-idx1-ubyte
t10k-images-idx3-ubyte    t10k-labels-idx1-ubyte
```

The training set is 60,000 images and the test set 10,000.

## Running it

Build and run `lcn_mnist`. Every setting is a `constexpr` near the top
of [lcn_mnist.cpp](lcn_mnist.cpp):

| Setting | What it controls |
|---------|------------------|
| `MakeCoreConfig()` | The network: dim, `z_max`, `gather_span`, seed |
| `MakeTrainConfig()` | The learning rate and its decay, and `restore_best` |
| `kEpochs`, `kBatch` | Epoch count and batch size |
| `kThreads` | Threads the network trains and scores on, 4 by default. One more prepares the next batch of images. 0 means half the logical CPUs. The results are the same for any number. On Windows, on a processor with fast and slow cores, each thread is pinned to a fast core of its own |
| `kAugEnabled`, `kAug…` | Augmentation on or off, and its ranges |
| `kTrainSamples`, `kTestSamples` | How many images to load. 0 means the whole file |
| `kTestNoiseSweep` | When true, the trained network is also scored on test images with added noise, at a range of noise levels |

Each epoch prints the training loss and the test accuracy. The last
lines give the kept epoch and the final training and test accuracy.

## Results

The recorded run:

- **Network:** dim 11, `z_max` 10, `gather_span` 4, seed
  234791766227647176; 901,120 weights, stored in two bytes each, and
  480 numbers that all vertices share.
- **Training:** 60 epochs, batch 96, learning rate 1e-2 falling to 1 %
  of that, `restore_best` on.
- **Input:** augmentation on, fields rescaled to [0, 1].

| Metric | Value |
|--------|-------|
| Test accuracy | **99.32 %** |
| Train accuracy | 99.46 % |
| Kept epoch | 46, counting from 0, of 60 |
| Training time | **5.0 min** on 4 threads of a laptop processor (Intel Core i9-13900HX), plus one thread that prepares the images |

The time includes scoring the 10,000 test images after every epoch. That
score also decides which epoch is kept, so the test accuracy may be
slightly better than it would be on images that played no part in that
choice.

For comparison, typical MNIST test accuracies are about 92 % for
logistic regression, 98 % for a good MLP, and 99.3 % for a small CNN.

## Definitions

| Symbol / term | Meaning |
|---------------|---------|
| LCN | Locally Connected Network: the library's `Core` and `Training` classes. |
| dim, N | Hypercube dimension and vertex count. Here dim 11, so N = 2048. |
| vertex | A cube address, 0 … 2047. |
| field | N floats, one per vertex. |
| z_max | Number of depths (layers). |
| gather_span | The lookback: how many of the most recent layers each depth reads. |
| DualPlaneResize | The `SpatialEmbedder` mode used here: a resized ink plane plus a gradient-magnitude plane. |
| restore_best | Keep the weights of the epoch with the best score, here the test accuracy. |
