# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 David Charles Liptak
"""Tune the 10-layer LCN on the Walsh-Hadamard transform, one run at a time.

    python tune_hadamard.py --epochs 300 --lr 0.005 --min-frac 0.05

The network is the one of PROTOCOL.md, Task 2: dim 10, z_max 10,
lookback 4, 409,600 weights, batch 24, the same data and the same
example order. Only the epochs, the learning rate and its floor change.
--min-frac is the floor, as a fraction of --lr.

Only the first tuning run was made with this program (lcn_ep300_*). It
is slow: every batch copies the weights and gradients between threads.
tune_hadamard.cpp gives the same scores about 8 times faster and made
the rest (lcn_cpp_*).

These runs are outside the comparison. The Butterfly network was not
tuned this way, and run_transforms.py does not read their results.

Every step is the published package's own. The batch is split across
threads the way docs/Python_SDK.md shows. Each run writes a JSON file
and a log under results/transforms/hadamard_tuning/, and a run whose
file exists is not repeated. --stop-after N ends a run early, for
timing, and writes nothing.
"""

import argparse
import json
import math
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

import hypercube_lcn
import transforms
from portable_rng import Mt19937_64, rng_shuffle

RESULTS = Path(__file__).resolve().parent / 'results' / 'transforms' / 'hadamard_tuning'
DIM, Z_MAX, SPAN, BATCH = 10, 10, 4, 24


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--epochs', type=int, required=True)
    ap.add_argument('--lr', type=float, required=True)
    ap.add_argument('--min-frac', type=float, required=True)
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--threads', type=int, default=8)
    ap.add_argument('--stop-after', type=int, default=0)
    a = ap.parse_args()

    name = f"lcn_ep{a.epochs}_lr{a.lr:g}_min{a.min_frac:g}_s{a.seed}"
    path = RESULTS / f"{name}.json"
    if path.exists():
        raise SystemExit(f"already done: {path}")
    log = None
    if not a.stop_after:
        RESULTS.mkdir(parents=True, exist_ok=True)
        log = open(RESULTS / f"{name}.txt", 'w', newline='\n')

    def say(text):
        print(text, flush=True)
        if log:
            log.write(text + '\n')
            log.flush()

    data = transforms.make_data('hadamard')
    xf, yf = data['fit']
    xv, yv = data['val']
    shape = dict(z_max=Z_MAX, gather_span=SPAN)
    net = hypercube_lcn.LCN(DIM, seed=a.seed, lr=a.lr, lr_min_frac=a.min_frac,
                            restore_best=True, **shape)
    workers = [hypercube_lcn.LCN(DIM, **shape) for _ in range(a.threads)]
    pool = ThreadPoolExecutor(a.threads)

    def grad_part(w, idx):
        w.zero_grad()
        ok = True
        for i in idx:
            w.forward(xf[i])
            ok = math.isfinite(w.loss(yf[i])) and ok
            w.backward()
        return ok

    def error_part(w, x, y):
        total = 0.0
        for i in range(x.shape[0]):
            d = w.forward(x[i]).astype(np.float64) - y[i]
            total += float(d @ d)
        return total

    def load_workers():
        weights = net.weights
        for w in workers:
            w.weights = weights

    def rmse(x, y):
        load_workers()
        t = a.threads
        parts = pool.map(error_part, workers, [x[k::t] for k in range(t)],
                         [y[k::t] for k in range(t)])
        return math.sqrt(sum(parts) / y.size)

    say(f"dim={DIM} z_max={Z_MAX} gather_span={SPAN} |w|={net.num_weights} "
        f"seed={a.seed} batch={BATCH} threads={a.threads} "
        f"hypercube-lcn {hypercube_lcn.__version__}")
    say(f"epochs={a.epochs} lr={a.lr:g} lr_min_frac={a.min_frac:g}")

    n = xf.shape[0]
    n_use = n - n % BATCH
    order = list(range(n))
    rng = Mt19937_64(a.seed)
    curve, status = [], 'ok'
    best, best_epoch = math.inf, -1
    start_time = time.perf_counter()
    for epoch in range(a.epochs):
        net.set_epoch(epoch, a.epochs)
        rng_shuffle(order, rng)
        for start in range(0, n_use, BATCH):
            idx = order[start:start + BATCH]
            load_workers()
            ok = list(pool.map(grad_part, workers,
                               [idx[k::a.threads] for k in range(a.threads)]))
            if not all(ok):
                status = 'diverged'
                break
            net.zero_grad()
            for w in workers:
                net.accumulate_grad(w.grad)
            net.adam()
        score = rmse(xv, yv) if status == 'ok' else math.nan
        if not math.isfinite(score):
            status = 'diverged'
            say(f"epoch={epoch} diverged")
            break
        curve.append(score)
        net.observe(score, epoch)
        if score < best:
            best, best_epoch = score, epoch
        say(f"epoch={epoch}/{a.epochs} lr={net.lr:.3g} val_rmse={score:.6f} "
            f"t={time.perf_counter() - start_time:.1f}s")
        if a.stop_after and epoch + 1 >= a.stop_after:
            say("stopped early; nothing saved")
            return

    seconds = time.perf_counter() - start_time
    out = {'task': 'hadamard', 'net': 'lcn', 'dim': DIM, 'z_max': Z_MAX,
           'gather_span': SPAN, 'weights': net.num_weights, 'epochs': a.epochs,
           'lr': a.lr, 'lr_min_frac': a.min_frac, 'seed': a.seed, 'batch': BATCH,
           'threads': a.threads, 'seconds': seconds,
           'trained_by': f"hypercube-lcn {hypercube_lcn.__version__}",
           'status': status, 'epochs_run': len(curve), 'best_epoch': best_epoch,
           'best_score': None, 'last_score': None, 'fit_rmse_at_best': None,
           'val_curve': curve}
    if status == 'ok':
        net.restore_best()
        out.update(best_score=best, last_score=curve[-1],
                   fit_rmse_at_best=rmse(xf, yf))
        say(f"done in {seconds:.1f}s  best_epoch={best_epoch}  "
            f"train_rmse={out['fit_rmse_at_best']:.6f}  val_rmse={best:.6f}")
    tmp = path.with_suffix('.json.writing')
    tmp.write_text(json.dumps(out, indent=1))
    os.replace(tmp, path)


if __name__ == '__main__':
    main()
