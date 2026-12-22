# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 David Charles Liptak
"""Write the two transforms' data for train_transforms.cpp.

The arrays are transforms.make_data(task), the ones the comparison
trains on, as raw float32: training inputs, training targets,
validation inputs, validation targets.
"""

from pathlib import Path

import transforms

cache = Path(__file__).resolve().parent / 'cache'
cache.mkdir(exist_ok=True)
for task in transforms.TASKS:
    out = cache / f'{task}_dim10.f32'
    data = transforms.make_data(task)
    with open(out, 'wb') as f:
        for part in ('fit', 'val'):
            for a in data[part]:
                f.write(a.astype('<f4').tobytes())
    print(out, out.stat().st_size, 'bytes')
