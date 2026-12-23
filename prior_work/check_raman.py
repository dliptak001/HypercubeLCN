# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 David Charles Liptak
"""Check 3 of PROTOCOL.md: the Python Raman data path is lcn_raman's.

    python -I check_raman.py

The weights lcn_raman saved are put into the published package and
scored here, in Python, on the same spectra. The two scores must match
the ones lcn_raman printed. That shows raman.py loads, scales, places
and scores the way the example does.

Needs the Raman data and the weight file lcn_raman wrote.
"""

import struct
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np

import hypercube_lcn
import raman

WEIGHTS = Path('C:/HypercubeLCN/RamanModels/lcn11.w')
# The last line lcn_raman printed. The validation score is the run
# raman/lcn_raman_output.txt in results/all_runs.csv.
PRINTED_TRAIN = 1.524916
PRINTED_VAL = 1.569043


def read_weights(path):
    """BaselineExtractor::SaveWeights, format LCN3."""
    raw = path.read_bytes()
    if raw[:4] != b'LCN3':
        raise ValueError(f"{path}: not an LCN3 weight file")
    dim, z_max, span, embed, rank = struct.unpack_from('<5I', raw, 4)
    at = 24
    shape = struct.unpack_from(f'<{rank}Q', raw, at)
    at += 8 * rank
    (count,) = struct.unpack_from('<Q', raw, at)
    at += 8
    weights = np.frombuffer(raw, dtype='<f4', count=count, offset=at)
    return {'dim': dim, 'z_max': z_max, 'span': span, 'embed': embed,
            'shape': shape, 'weights': weights}


def main():
    saved = read_weights(WEIGHTS)
    print(f"weight file: dim={saved['dim']} z_max={saved['z_max']} "
          f"gather_span={saved['span']} shape={saved['shape']} "
          f"weights={saved['weights'].size}")
    net = hypercube_lcn.LCN(saved['dim'], seed=1, z_max=saved['z_max'],
                            gather_span=saved['span'])
    net.weights = saved['weights']

    data = raman.make_data('gray')
    failed = False
    for name, printed in (('fit', PRINTED_TRAIN), ('val', PRINTED_VAL)):
        split = data[name]
        out = np.stack([net.forward(row) for row in split.x])
        got = split.score(out)
        ok = abs(got - printed) < 5e-6
        failed |= not ok
        label = 'training' if name == 'fit' else 'validation'
        print(f"{'PASS' if ok else 'FAIL'}  {label} RMSE in Python = lcn_raman's  "
              f"{got:.6f} against {printed:.6f}")
    sys.exit(1 if failed else 0)


if __name__ == '__main__':
    main()
