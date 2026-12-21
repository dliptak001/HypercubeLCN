# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 David Charles Liptak
"""Run the Butterfly network on Task 1 of PROTOCOL.md, the Raman baseline.

    python -I run_raman.py --workers 8 --seed1-only
    python -I run_raman.py --plan                 list the missing runs only

The LCN is not run here. Its Raman score is the one lcn_raman prints
(results/raman/lcn_raman_output.txt), and check_raman.py shows that the
data path used here reproduces it.

Each run writes one JSON file under results/raman/. A run whose file
exists is not repeated. --workers sets how many separate runs go side
by side, and --seed1-only leaves out the runs with seeds 2 and 3.

The size run so far is a single Butterfly matrix, 2048 wide: 45,056
weights, no tanh, no bias. It is tried with both of the authors'
starting-weight schemes and with the spectrum in natural order and in
Gray-code order. For each of those four:
  1. seed 1 is run at three learning rates;
  2. while the best rate is the lowest or highest tried, the next rate
     in that direction is run too.
Then seeds 2 and 3 are run with the best of the four at its best rate.
Choices go by the validation RMSE in counts at a run's best epoch.
"""

import argparse
import json
import math
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from run_transforms import LR_LADDER, LR_START, score_of   # noqa: E402

RESULTS = HERE / 'results' / 'raman'

DIM = 11
EPOCHS = 250                 # lcn_raman kEpochs
BATCH = 24
SEEDS = (1, 2, 3)

# One Butterfly matrix at dim 11: 2 * N * dim = 45,056 weights.
UNIT = 2 * (1 << DIM) * DIM

# size in Butterfly matrices -> build arguments
SHAPES = {1: {'blocks': 1}}
# Choices made by validation score: starting-weight scheme and input order.
OPTIONS = tuple(f"{init}-{order}" for order in ('natural', 'gray')
                for init in ('randn', 'ortho'))


def result_path(job):
    name = (f"butterfly_u{job['units']}_{job['option']}"
            f"_lr{job['lr']:g}_s{job['seed']}.json")
    return RESULTS / name


def load_result(job):
    p = result_path(job)
    if not p.exists():
        return None
    return json.loads(p.read_text())


def make_job(units, option, lr_index, seed):
    return {'task': 'raman', 'net': 'butterfly', 'units': units, 'option': option,
            'lr': LR_LADDER[lr_index], 'seed': seed}


def size_plan(units):
    """The runs this size needs next. Empty when it is finished."""
    jobs, finals = [], []
    for option in OPTIONS:
        tried = set(LR_START)
        while True:
            scores = {}
            for i in sorted(tried):
                r = load_result(make_job(units, option, i, SEEDS[0]))
                if r is None:
                    jobs.append(make_job(units, option, i, SEEDS[0]))
                else:
                    scores[i] = score_of(r)
            if len(scores) < len(tried):
                break
            best = min(tried, key=lambda i: (scores[i], i))
            lo, hi = min(tried), max(tried)
            nxt = None
            if math.isinf(scores[best]) or best == lo:
                nxt = lo - 1 if lo > 0 else None
            elif best == hi:
                nxt = hi + 1 if hi < len(LR_LADDER) - 1 else None
            if nxt is None:
                finals.append((scores[best], option, best))
                break
            tried.add(nxt)
    if jobs:
        return jobs
    score, option, best = min(finals)
    if math.isinf(score):
        return []                           # nothing trained; reported as such
    more = [make_job(units, option, best, s) for s in SEEDS[1:]]
    return [j for j in more if load_result(j) is None]


def pending_jobs(seed1_only=False):
    jobs = []
    for units in SHAPES:
        jobs += size_plan(units)
    if seed1_only:
        jobs = [j for j in jobs if j['seed'] == SEEDS[0]]
    return jobs


_data_cache = {}


def run_job(job):
    """Worker: train one Butterfly network and write its result file."""
    import numpy
    import torch
    import networks
    import raman
    import train
    torch.set_num_threads(1)

    init, order = job['option'].split('-')
    if order not in _data_cache:
        _data_cache.clear()                 # one input order's data per process
        _data_cache[order] = raman.make_data(order)
    data = _data_cache[order]
    fit, val = data['fit'], data['val']
    xv = torch.from_numpy(val.x)

    @torch.no_grad()
    def score(model):
        out = torch.cat([model(xv[i:i + 250]) for i in range(0, xv.shape[0], 250)])
        return val.score(out.numpy())

    gen = torch.Generator().manual_seed(job['seed'])
    model = networks.ButterflyLinear(DIM, SHAPES[job['units']]['blocks'], init, gen)
    tensors = {'fit': (torch.from_numpy(fit.x), torch.from_numpy(fit.y))}
    scores = train.train(model, tensors, job['lr'], EPOCHS, BATCH, job['seed'],
                         score=score)

    out = dict(job)
    out['epochs'] = EPOCHS
    out['batch'] = BATCH
    out['score_unit'] = 'validation RMSE in counts'
    out['versions'] = {'torch': torch.__version__, 'numpy': numpy.__version__}
    out['weights'] = networks.count_weights(model)
    out['trained_by'] = (f"torch {torch.__version__}; Butterfly multiply: the "
                         f"authors' compiled extension, commit {networks.AUTHORS_COMMIT}")
    out['budget_weights'] = job['units'] * UNIT
    out.update(scores)

    path = result_path(job)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.json.writing')
    tmp.write_text(json.dumps(out, indent=1))
    os.replace(tmp, path)
    return job, out['status'], out['best_score'], out['last_score']


def describe(job):
    return (f"raman butterfly u{job['units']:<2d} {job['option']:13s} "
            f"lr={job['lr']:<7g} seed={job['seed']}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=1)
    ap.add_argument('--plan', action='store_true', help='list missing runs and stop')
    ap.add_argument('--seed1-only', action='store_true',
                    help='leave out the runs with seeds 2 and 3')
    args = ap.parse_args()

    if args.plan:
        jobs = pending_jobs(args.seed1_only)
        for j in jobs:
            print(describe(j))
        print(f"{len(jobs)} runs can start now; more may follow from the "
              f"learning-rate rule and the extra seeds.")
        return

    done = 0
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        while True:
            jobs = pending_jobs(args.seed1_only)
            if not jobs:
                break
            print(f"--- starting {len(jobs)} runs", flush=True)
            futures = [pool.submit(run_job, j) for j in jobs]
            for f in as_completed(futures):
                job, status, best, last = f.result()
                done += 1
                shown = ('diverged' if best is None
                         else f"best_epoch={best:.4f} last_epoch={last:.4f}")
                print(f"[{done}] {describe(job)}  {status}  val_rmse {shown}", flush=True)
    print(f"finished: {done} runs this session", flush=True)


if __name__ == '__main__':
    main()
