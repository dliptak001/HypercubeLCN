# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 David Charles Liptak
"""One training run of the Butterfly network, in PyTorch.

The LCN is trained by its own package (lcn_package.py). Loss,
optimizer, learning-rate curve, data order and best-epoch rule here
follow lcn_raman (BaselineExtractor.cpp, Training.cpp):
  - loss: half the sum of squared errors over the batch;
  - Adam, beta1 0.9, beta2 0.999, eps 1e-8;
  - learning rate on a cosine curve from lr to 5 % of lr, set per epoch;
  - one list of example numbers, shuffled again before every epoch;
  - a tail that cannot fill a batch is dropped each epoch;
  - the validation set is scored after every epoch, and the weights
    kept are those of the epoch with the lowest score.
"""

import copy
import math

import torch

from portable_rng import Mt19937_64, rng_shuffle

LR_MIN_FRAC = 0.05


def cosine_lr(lr_max, lr_min, epoch, num_epochs):
    """Training.cpp CosineLR."""
    if num_epochs <= 1:
        return lr_max
    epoch = min(max(epoch, 0), num_epochs - 1)
    progress = epoch / (num_epochs - 1)
    return lr_min + 0.5 * (lr_max - lr_min) * (1.0 + math.cos(math.pi * progress))


@torch.no_grad()
def rmse(model, x, y, chunk=250):
    """Root of the mean squared error over every element."""
    total = 0.0
    for i in range(0, x.shape[0], chunk):
        d = model(x[i:i + chunk]) - y[i:i + chunk]
        total += float((d.double() ** 2).sum())
    return math.sqrt(total / y.numel())


def train(model, data, lr, epochs, batch, order_seed, score=None, on_epoch=None):
    """Train model on data['fit'] and score data['val'] after every epoch.

    data: {'fit': (x, y), 'val': (x, y)} of tensors.
    score: function(model) -> validation score, lower is better. The
    default is RMSE over data['val'].
    Returns a dict. status is 'ok' or 'diverged'; a diverged run stops
    at the first loss or score that is not finite. best_score is the
    score at the best epoch, last_score the score after the final one.
    The model is left holding the best epoch's weights.
    """
    xf, yf = data['fit']
    if score is None:
        xv, yv = data['val']
        score = lambda m: rmse(m, xv, yv)
    opt = torch.optim.Adam(model.parameters(), lr=lr, betas=(0.9, 0.999), eps=1e-8)

    n = xf.shape[0]
    n_use = n - (n % batch) or n
    order = list(range(n))
    rng = Mt19937_64(order_seed)
    best = {'score': math.inf, 'epoch': -1, 'state': None}
    curve = []
    status = 'ok'

    for epoch in range(epochs):
        for group in opt.param_groups:
            group['lr'] = cosine_lr(lr, lr * LR_MIN_FRAC, epoch, epochs)
        rng_shuffle(order, rng)
        perm = torch.tensor(order)
        model.train()
        for start in range(0, n_use, batch):
            idx = perm[start:start + batch]
            loss = 0.5 * ((model(xf[idx]) - yf[idx]) ** 2).sum()
            if not torch.isfinite(loss):
                status = 'diverged'
                break
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        if status != 'ok':
            break
        model.eval()
        s = score(model)
        if not math.isfinite(s):
            status = 'diverged'
            break
        curve.append(s)
        if s < best['score']:
            best = {'score': s, 'epoch': epoch,
                    'state': copy.deepcopy(model.state_dict())}
        if on_epoch:
            on_epoch(epoch, s)

    out = {'status': status, 'epochs_run': len(curve), 'val_curve': curve,
           'best_epoch': best['epoch'], 'best_score': None, 'last_score': None}
    if status == 'ok':
        out['best_score'] = best['score']
        out['last_score'] = curve[-1]
        model.load_state_dict(best['state'])
        model.eval()
    return out
