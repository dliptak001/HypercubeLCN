# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 David Charles Liptak
"""Run Task 2 of PROTOCOL.md: the Butterfly network and the LCN on the
two transforms.

    python run_transforms.py --workers 8 --nets butterfly
    python run_transforms.py --workers 4 --nets lcn
    python run_transforms.py --plan                list the missing runs only

Each run writes one JSON file under results/transforms/. A run whose
file exists is not repeated, so the program can be stopped and started
again. --workers sets how many separate runs go side by side, --nets
limits which networks are run, and --seed1-only leaves out the runs
with seeds 2 and 3.

The LCN here is dim 10 with a lookback of 4, run at two depths: 10
layers (z_max = dim), 409,600 weights, and 8 layers, 327,680 weights.
The Butterfly network is a product of 20 Butterfly matrices, which is
the 10-layer LCN's 409,600. It is also run as a single Butterfly
matrix.

For each network:
  1. seed 1 is run at three learning rates;
  2. while the best rate is the lowest or highest tried, the next rate
     in that direction is run too;
  3. seeds 2 and 3 are run at the best rate.
The Butterfly network is run with both of the authors' starting-weight
schemes, and step 3 uses the better of the two. Choices go by the
validation RMSE at a run's best epoch.

On dct_reordered the LCN's runs are made by train_transforms.cpp, not
here. That task has one more network, butterfly_skips: the product of 20
Butterfly matrices with a skip connection around each. It has the same
409,600 weights. Besides the search above it is run at three rates
in between, 0.02, 0.03 and 0.04, with all three seeds.
"""

import argparse
import json
import math
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESULTS = HERE / 'results' / 'transforms'

DIM = 10
EPOCHS = 100
BATCH = 24
SEEDS = (1, 2, 3)
# Learning rates, a factor of about 3 apart. Runs start at the three in
# the middle and move outward only by the edge rule.
LR_LADDER = (5e-5, 1.5e-4, 5e-4, 1.5e-3, 5e-3, 1.5e-2, 5e-2, 1.5e-1)
LR_START = (3, 4, 5)

# One Butterfly matrix: 2 * N * dim = 20,480 weights. Sizes are counted
# in these: 20 of them is the 10-layer LCN's 409,600, and 16 of them is
# the 8-layer LCN's 327,680.
UNIT = 2 * (1 << DIM) * DIM

# network -> {size in Butterfly matrices: build arguments}
SHAPES = {
    'butterfly': {1: {'blocks': 1}, 20: {'blocks': 20}},
    'butterfly_skips': {20: {'blocks': 20, 'skips': True}},
    'lcn': {20: {'span': 4, 'z_max': 10}, 16: {'span': 4, 'z_max': 8}},
}
# Choices made by validation score, per network: the Butterfly network's
# starting-weight scheme.
OPTIONS = {'butterfly': ('randn', 'ortho'), 'butterfly_skips': ('randn', 'ortho')}
TASKS = ('hadamard', 'dct', 'dct_reordered')
# Runs added by hand, outside the learning-rate search.
ADDED = [{'task': 'dct_reordered', 'net': 'butterfly_skips', 'units': 20,
          'option': 'ortho', 'lr': lr, 'seed': seed}
         for seed in SEEDS for lr in (0.02, 0.03, 0.04)]


def build(net, units, option, seed):
    import torch
    import networks
    shape = SHAPES[net][units]
    gen = torch.Generator().manual_seed(seed)
    if net in ('butterfly', 'butterfly_skips'):
        return networks.ButterflyLinear(DIM, shape['blocks'], option, gen,
                                        skips=shape.get('skips', False))
    raise ValueError(net)            # the LCN is not built here: see run_job


def result_path(job):
    name = (f"{job['net']}_u{job['units']}_{job['option']}"
            f"_lr{job['lr']:g}_s{job['seed']}.json")
    return RESULTS / job['task'] / name


def load_result(job):
    p = result_path(job)
    if not p.exists():
        return None
    return json.loads(p.read_text())


def score_of(result):
    """Validation RMSE at the best epoch, or infinity for a run that diverged."""
    if result['status'] != 'ok' or result['best_score'] is None:
        return math.inf
    return result['best_score']


def make_job(task, net, units, option, lr_index, seed):
    return {'task': task, 'net': net, 'units': units, 'option': option,
            'lr': LR_LADDER[lr_index], 'seed': seed}


def cell_plan(task, net, units):
    """The runs this network and budget needs next. Empty when it is finished.

    Returns (jobs, choice): choice is (option, lr) once seed 1 has
    settled it, else None.
    """
    jobs, finals = [], []
    for option in OPTIONS.get(net, ('none',)):
        tried = set(LR_START)
        while True:
            scores = {}
            for i in sorted(tried):
                r = load_result(make_job(task, net, units, option, i, SEEDS[0]))
                if r is None:
                    jobs.append(make_job(task, net, units, option, i, SEEDS[0]))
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
        return jobs, None
    score, option, best = min(finals)
    if math.isinf(score):
        return [], None                     # nothing trained; reported as such
    more = [make_job(task, net, units, option, best, s) for s in SEEDS[1:]]
    return [j for j in more if load_result(j) is None], (option, LR_LADDER[best])


def all_cells():
    for task in TASKS:
        for net, by_units in SHAPES.items():
            if net == 'lcn' and task == 'dct_reordered':
                continue                    # see train_transforms.cpp
            if net == 'butterfly_skips' and task != 'dct_reordered':
                continue
            for units in by_units:
                yield task, net, units


def pending_jobs(nets=None, seed1_only=False):
    jobs = []
    for cell in all_cells():
        if nets is None or cell[1] in nets:
            jobs += cell_plan(*cell)[0]
    jobs += [j for j in ADDED
             if (nets is None or j['net'] in nets) and load_result(j) is None]
    if seed1_only:
        jobs = [j for j in jobs if j['seed'] == SEEDS[0]]
    return jobs


_data_cache = {}


def run_job(job):
    """Worker: train one network and write its result file."""
    import numpy
    import torch
    import transforms
    torch.set_num_threads(1)

    task = job['task']
    if task not in _data_cache:
        _data_cache.clear()                 # one task's data per process
        _data_cache[task] = transforms.make_data(task)
    data = _data_cache[task]
    out = dict(job)
    out['epochs'] = EPOCHS
    out['batch'] = BATCH
    out['versions'] = {'torch': torch.__version__, 'numpy': numpy.__version__}

    if job['net'] == 'lcn':
        # The LCN: the published package, trained by its own code.
        import hypercube_lcn
        import lcn_package
        shape = SHAPES['lcn'][job['units']]
        net, scores = lcn_package.train_lcn(
            data, DIM, shape['z_max'], shape['span'], job['seed'], job['lr'],
            EPOCHS, BATCH, job['seed'])
        out['weights'] = net.num_weights
        out['trained_by'] = f"hypercube-lcn {hypercube_lcn.__version__}"
        out['versions']['hypercube_lcn'] = hypercube_lcn.__version__
    else:
        import networks
        import train
        tensors = {k: (torch.from_numpy(x), torch.from_numpy(y))
                   for k, (x, y) in data.items()}
        model = build(job['net'], job['units'], job['option'], job['seed'])
        scores = train.train(model, tensors, job['lr'], EPOCHS, BATCH, job['seed'])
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
    return job, out['status'], out['best_score']


def describe(job):
    return (f"{job['task']:8s} {job['net']:15s} u{job['units']:<2d} "
            f"{job['option']:5s} lr={job['lr']:<7g} seed={job['seed']}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=1)
    ap.add_argument('--plan', action='store_true', help='list missing runs and stop')
    ap.add_argument('--nets', nargs='+', choices=sorted(SHAPES), default=None,
                    help='run only these networks (default: all)')
    ap.add_argument('--seed1-only', action='store_true',
                    help='leave out the runs with seeds 2 and 3')
    args = ap.parse_args()

    if args.plan:
        jobs = pending_jobs(args.nets, args.seed1_only)
        for j in jobs:
            print(describe(j))
        print(f"{len(jobs)} runs can start now; more may follow from the "
              f"learning-rate rule and the extra seeds.")
        return

    done = 0
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        while True:
            jobs = pending_jobs(args.nets, args.seed1_only)
            if not jobs:
                break
            print(f"--- starting {len(jobs)} runs", flush=True)
            futures = [pool.submit(run_job, j) for j in jobs]
            for f in as_completed(futures):
                job, status, tune = f.result()
                done += 1
                shown = 'diverged' if tune is None else f"{tune:.5f}"
                print(f"[{done}] {describe(job)}  {status}  val_rmse={shown}", flush=True)
    print(f"finished: {done} runs this session", flush=True)


if __name__ == '__main__':
    sys.path.insert(0, str(HERE))
    main()
