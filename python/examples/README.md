# Python examples

Demo scripts for the `hypercube-lcn` API. They call only the installed
package.

| Script | What it shows |
|--------|----------------|
| [`synthetic_regression.py`](synthetic_regression.py) | Toy length-N field map → `fit` with verbose loss → held-out MSE |

## How to run

These files live in the GitHub repository. They are not part of `pip install`
— use the [Quick start](../README.md#quick-start) if you only want a snippet.

From a clone of HypercubeLCN (repository root), after installing the
package:

```bash
pip install hypercube-lcn
# or from this tree:  pip install ./python
python python/examples/synthetic_regression.py
```

## What these are not

- **Not** the C++ demos (`lcn_raman`, `lcn_mnist`, and friends) or the study
  write-ups. Those live under [`examples/`](../../examples/).
- **Not** automated tests. Package tests are [`tests/test_basic.py`](../tests/test_basic.py).
- **Not** hard tasks. Synthetic field maps are easy onboarding so the
  training API is obvious; do not cite their metrics as research results.

## Going further

| Want… | See… |
|-------|------|
| Full Python API | [`docs/Python_SDK.md`](../../docs/Python_SDK.md) |
| C++ product guide | [`docs/CPP_SDK.md`](../../docs/CPP_SDK.md) |
| Package readme | [`README.md`](../README.md) |

## Definitions

| Symbol / term | Meaning |
|---------------|---------|
| hypercube-lcn | The Python package's name on PyPI; imported as `hypercube_lcn`. |
| N | Field length, 2ᵈⁱᵐ: one value per cube vertex. |
| field | A length-N float32 array, the network's input or output. |
| fit | The package's one-call training loop. |
| MSE | Mean squared error. |
| held-out | Data the network was not trained on. |
