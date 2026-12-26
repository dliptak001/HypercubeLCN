# Python examples

One demo script for the `hypercube_lcn` package. It uses only the
installed package.

| Script | What it does |
|--------|--------------|
| [`synthetic_regression.py`](synthetic_regression.py) | Trains on a made-up task with `fit`, printing the loss each epoch, then scores samples it was not trained on |

The task: each target value is the mean of the input at that vertex and
at its neighbor across bit 0.

The inputs are made in the range [−1, 1], which an LCN **requires**. Your
own data you must scale yourself, and convert the outputs back.

The data is made up to show the API. Its scores are not results.

## How to run

The script is in the GitHub repository; pip does not install it. If you
only want a snippet, use the [Quick start](../README.md#quick-start) in
the package README.

Download the repository, install the package, and start the script from
the repository's top folder:

```bash
git clone https://github.com/dliptak001/HypercubeLCN.git
cd HypercubeLCN
pip install hypercube-lcn
python python/examples/synthetic_regression.py
```

To use the package built from the downloaded source instead of the one on
PyPI, replace the third line with `pip install ./python`, which needs a
C++ compiler.

## See also

| Doc | What it covers |
|-----|----------------|
| [`docs/Python_SDK.md`](../../docs/Python_SDK.md) | The Python reference |
| [`docs/CPP_SDK.md`](../../docs/CPP_SDK.md) | The C++ library |
| [`python/README.md`](../README.md) | The package overview |
| [`examples/README.md`](../../examples/README.md) | The C++ examples: Raman, MNIST and a cosine transform |
| [`tests/test_basic.py`](../tests/test_basic.py) | The package's tests |

## Definitions

| Symbol / term | Meaning |
|---------------|---------|
| N | Vertex count, N = 2<sup>dim</sup>. The script uses dim 7, so N = 128. |
| vertex | A cube address, an integer 0 .. N−1. Its neighbors are the dim addresses that differ from it in one bit. |
