# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 David Charles Liptak
"""Write the Walsh-Hadamard data for tune_hadamard.cpp.

The arrays are transforms.make_data('hadamard'), the ones the
comparison trains on, as raw float32: training inputs, training
targets, validation inputs, validation targets.
"""

from pathlib import Path

import transforms

out = Path(__file__).resolve().parent / 'cache' / 'hadamard_dim10.f32'
out.parent.mkdir(exist_ok=True)
data = transforms.make_data('hadamard')
with open(out, 'wb') as f:
    for part in ('fit', 'val'):
        for a in data[part]:
            f.write(a.astype('<f4').tobytes())
print(out, out.stat().st_size, 'bytes')
