# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 David Charles Liptak
"""Run the Butterfly networks on Task 1 of PROTOCOL.md, the Raman baseline.

    python -I run_raman.py --seed 1 --workers 8    the runs of one seed
    python -I run_raman.py --seed 1 --plan         list the missing runs only
    python -I run_raman.py --seed 1 --report       print that seed's scores
    python -I run_raman.py --seed 1 --workers 8 --only FORM@RATE ...
                                                   just the runs named

The LCN is not run here. Its Raman score is the one lcn_raman prints,
and check_raman.py shows that the data path used here reproduces it.

Each run writes one JSON file under results/raman/. A run whose file
exists is not repeated. Most finished runs are now only rows of
results/all_runs.csv, which this program does not read, so it would make
them again. --workers sets how many separate runs go side by side. Seed
1 runs everything below and makes every choice. Seeds 2 and 3 run only
the three networks that are reported, at the settings seed 1 chose: the
best single matrix, the best of all the 12-matrix versions, and the best
12-matrix version with no extras.

A form is one way of building and feeding the network. Each form is
searched for its learning rate:
  1. it is run at three learning rates;
  2. while the best rate is the lowest or highest tried, the next rate
     in that direction is run too.

One Butterfly matrix (45,056 weights, no tanh, no bias), 4 forms:
  two starting-weight schemes x the spectrum in natural or Gray order.

Twelve Butterfly matrices with tanh between them (540,672 weights, the
LCN's count), 16 forms, then 3 more:
  four sets of extras (none; bias; bias and residual connections; bias,
  residual connections and layer normalization) x two starting-weight
  schemes x two orders;
  then, from the best of those 16: the same form with six pairs in
  place of twelve matrices, with ReLU in place of tanh, and with both.

Choices go by the validation RMSE in counts at a run's best epoch.
"""

import argparse
import json
import math
import os
import sys
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from run_transforms import LR_LADDER, LR_START, score_of   # noqa: E402

RESULTS = HERE / 'results' / 'raman'

DIM = 11
EPOCHS = 250                 # lcn_raman kEpochs when these runs were made; it is 350 now
BATCH = 24
SEEDS = (1, 2, 3)

# One Butterfly matrix at dim 11: 2 * N * dim = 45,056 weights.
UNIT = 2 * (1 << DIM) * DIM
# Twelve of them is the lcn_raman network's 540,672.
MATCHED = 12

INITS = ('randn', 'ortho')
ORDERS = ('natural', 'gray')
# Extras for the 12-matrix network -> ButterflyNet arguments.
EXTRAS = {
    'none': {},
    'bias': {'bias': True},
    'bias-res': {'bias': True, 'residual': True},
    'bias-res-norm': {'bias': True, 'residual': True, 'norm': True},
}
# Tried on the best of the 16 forms. 'base' is twelve matrices with tanh.
VARIANTS = {
    'base': {},
    'pairs': {'pairs': True},
    'relu': {'act': 'relu'},
    'pairs-relu': {'pairs': True, 'act': 'relu'},
}


def single_forms():
    return [{'units': 1, 'init': init, 'order': order}
            for order in ORDERS for init in INITS]


def matched_forms():
    return [{'units': MATCHED, 'extras': extras, 'variant': 'base',
             'init': init, 'order': order}
            for extras in EXTRAS for order in ORDERS for init in INITS]


def form_name(form):
    tail = f"{form['init']}-{form['order']}"
    if form['units'] == 1:
        return tail
    return f"{form['extras']}_{form['variant']}_{tail}"


def make_job(form, lr_index, seed):
    job = {'task': 'raman', 'net': 'butterfly'}
    job.update(form)
    job['lr'] = LR_LADDER[lr_index]
    job['seed'] = seed
    return job


def result_path(job):
    name = (f"butterfly_u{job['units']}_{form_name(job)}"
            f"_lr{job['lr']:g}_s{job['seed']}.json")
    return RESULTS / name


def load_result(job):
    p = result_path(job)
    if not p.exists():
        return None
    return json.loads(p.read_text())


def search(form, seed):
    """The learning-rate search for one form.

    Returns (missing runs, None) while runs are owed, and
    ([], (score, rate index)) when the search is finished.
    """
    tried = set(LR_START)
    while True:
        jobs, scores = [], {}
        for i in sorted(tried):
            r = load_result(make_job(form, i, seed))
            if r is None:
                jobs.append(make_job(form, i, seed))
            else:
                scores[i] = score_of(r)
        if jobs:
            return jobs, None
        best = min(tried, key=lambda i: (scores[i], i))
        lo, hi = min(tried), max(tried)
        nxt = None
        if math.isinf(scores[best]) or best == lo:
            nxt = lo - 1 if lo > 0 else None
        elif best == hi:
            nxt = hi + 1 if hi < len(LR_LADDER) - 1 else None
        if nxt is None:
            return [], (scores[best], best)
        tried.add(nxt)


def best_matched_form(seed):
    """The best of the 16 forms, or None while any is unfinished or none trained."""
    found = []
    for form in matched_forms():
        jobs, done = search(form, seed)
        if jobs:
            return None
        found.append((done[0], form_name(form), form))
    score, _, form = min(found, key=lambda t: (t[0], t[1]))
    return None if math.isinf(score) else form


def variant_forms(seed):
    best = best_matched_form(seed)
    if best is None:
        return []
    return [dict(best, variant=v) for v in VARIANTS if v != 'base']


def all_forms(seed):
    return single_forms() + matched_forms() + variant_forms(seed)


def reported():
    """The three reported networks, from seed 1: [(label, form, rate index)].

    None while seed 1 still owes runs. A network none of whose runs
    trained is left out.
    """
    first = SEEDS[0]
    if variant_forms(first) == [] and best_matched_form(first) is None:
        return None
    groups = (('best single matrix', single_forms()),
              ('best 12-matrix version', matched_forms() + variant_forms(first)),
              ('best 12-matrix version with no extras',
               [f for f in matched_forms() if f['extras'] == 'none']))
    out = []
    for label, forms in groups:
        found = []
        for form in forms:
            jobs, done = search(form, first)
            if jobs:
                return None
            found.append((done[0], form_name(form), form, done[1]))
        score, _, form, rate = min(found, key=lambda t: (t[0], t[1]))
        if not math.isinf(score):
            out.append((label, form, rate))
    return out


def pending_jobs(seed):
    if seed == SEEDS[0]:
        jobs = []
        for form in all_forms(seed):
            jobs += search(form, seed)[0]
        return jobs
    chosen = reported()
    if chosen is None:
        raise SystemExit("seed 1 is not finished; seeds 2 and 3 use its choices")
    jobs, seen = [], set()
    for _, form, rate in chosen:
        job = make_job(form, rate, seed)
        if result_path(job) not in seen and load_result(job) is None:
            jobs.append(job)
        seen.add(result_path(job))
    return jobs


def chosen_jobs(specs, seed):
    """The runs named on the command line, each as 'form@rate'.

    Only these are run: no other learning rate is added.
    """
    forms = {form_name(f): f for f in single_forms()}
    for base in matched_forms():
        for variant in VARIANTS:
            form = dict(base, variant=variant)
            forms[form_name(form)] = form
    jobs = []
    for spec in specs:
        name, _, rate = spec.partition('@')
        if name not in forms:
            raise SystemExit(f"unknown form: {name}")
        index = [i for i, lr in enumerate(LR_LADDER)
                 if rate and math.isclose(lr, float(rate))]
        if not index:
            raise SystemExit(f"{spec}: the rate must be one of {LR_LADDER}")
        job = make_job(forms[name], index[0], seed)
        if load_result(job) is None:
            jobs.append(job)
    return jobs


def build(job, generator):
    import networks
    if job['units'] == 1:
        return networks.ButterflyLinear(DIM, 1, job['init'], generator)
    kw = dict(EXTRAS[job['extras']])
    kw.update(VARIANTS[job['variant']])
    stages = job['units'] // 2 if kw.get('pairs') else job['units']
    return networks.ButterflyNet(DIM, stages, job['init'], generator, **kw)


_data_cache = {}


def run_job(job, epochs=EPOCHS, write=True):
    """Worker: train one Butterfly network and write its result file."""
    import numpy
    import torch
    import networks
    import raman
    import train
    torch.set_num_threads(1)

    order = job['order']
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
    model = build(job, gen)
    tensors = {'fit': (torch.from_numpy(fit.x), torch.from_numpy(fit.y))}
    scores = train.train(model, tensors, job['lr'], epochs, BATCH, job['seed'],
                         score=score)

    out = dict(job)
    out['form'] = form_name(job)
    out['epochs'] = epochs
    out['batch'] = BATCH
    out['score_unit'] = 'validation RMSE in counts'
    out['versions'] = {'torch': torch.__version__, 'numpy': numpy.__version__}
    out['weights'] = networks.count_weights(model)
    out['trained_by'] = (f"torch {torch.__version__}; Butterfly multiply: the "
                         f"authors' compiled extension, commit {networks.AUTHORS_COMMIT}")
    out['budget_weights'] = job['units'] * UNIT
    out.update(scores)

    if write:
        path = result_path(job)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix('.json.writing')
        tmp.write_text(json.dumps(out, indent=1))
        os.replace(tmp, path)
    return job, out['status'], out['best_score'], out['last_score']


def describe(job):
    return (f"raman butterfly u{job['units']:<2d} {form_name(job):38s} "
            f"lr={job['lr']:<7g} seed={job['seed']}")


def report(seed):
    """Seed 1: one line per form. Seeds 2 and 3: the reported networks."""
    if seed != SEEDS[0]:
        chosen = reported()
        if chosen is None:
            raise SystemExit("seed 1 is not finished; seeds 2 and 3 use its choices")
        print("validation RMSE in counts at the best epoch, seeds "
              + ", ".join(str(s) for s in SEEDS if s <= seed))
        for label, form, rate in chosen:
            cells = []
            for s in SEEDS:
                if s > seed:
                    break
                r = load_result(make_job(form, rate, s))
                cells.append('owed' if r is None else
                             'diverged' if r['best_score'] is None else
                             f"{r['best_score']:.4f}")
            print(f"{label:38s} u{form['units']:<2d} {form_name(form):36s} "
                  f"lr={LR_LADDER[rate]:<7g} {'  '.join(cells)}")
        return
    print(f"seed {seed}: validation RMSE in counts")
    print(f"{'matrices':>8s}  {'form':38s} {'weights':>8s} {'best rate':>9s} "
          f"{'best epoch':>10s} {'last epoch':>10s}")
    for form in all_forms(seed):
        jobs, done = search(form, seed)
        if jobs:
            print(f"{form['units']:8d}  {form_name(form):38s} {'':8s} "
                  f"{len(jobs)} runs owed")
            continue
        r = load_result(make_job(form, done[1], seed))
        if r['best_score'] is None:
            print(f"{form['units']:8d}  {form_name(form):38s} {r['weights']:8d} "
                  f"every rate diverged")
            continue
        print(f"{form['units']:8d}  {form_name(form):38s} {r['weights']:8d} "
              f"{r['lr']:9g} {r['best_score']:10.4f} {r['last_score']:10.4f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', type=int, choices=SEEDS, required=True)
    ap.add_argument('--workers', type=int, default=1)
    ap.add_argument('--plan', action='store_true', help='list missing runs and stop')
    ap.add_argument('--report', action='store_true', help="print the seed's scores and stop")
    ap.add_argument('--only', nargs='+', metavar='FORM@RATE',
                    help='run just these runs, with no learning-rate search')
    args = ap.parse_args()

    if args.report:
        report(args.seed)
        return

    def due():
        if args.only:
            return chosen_jobs(args.only, args.seed)
        return pending_jobs(args.seed)

    if args.plan:
        jobs = due()
        for j in jobs:
            print(describe(j))
        if args.only:
            print(f"{len(jobs)} of the named runs are missing.")
        else:
            print(f"{len(jobs)} runs can start now; more may follow from the "
                  f"learning-rate rule and the three later forms.")
        return

    # A finished run can make new runs due (the next learning rate, or
    # the three later forms), so the list is worked out again after each.
    done = 0
    running = {}                            # future -> result file
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        while True:
            queued = set(running.values())
            fresh = [j for j in due() if result_path(j) not in queued]
            for j in fresh:
                running[pool.submit(run_job, j)] = result_path(j)
            if fresh:
                print(f"--- queued {len(fresh)} runs", flush=True)
            if not running:
                break
            finished, _ = wait(running, return_when=FIRST_COMPLETED)
            for f in finished:
                del running[f]
                job, status, best, last = f.result()
                done += 1
                shown = ('diverged' if best is None
                         else f"best_epoch={best:.4f} last_epoch={last:.4f}")
                print(f"[{done}] {describe(job)}  {status}  val_rmse {shown}", flush=True)
    print(f"finished: {done} runs this session", flush=True)


if __name__ == '__main__':
    main()
