# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 David Charles Liptak
"""Train the LCN: the published hypercube-lcn package, and nothing else.

No LCN code is written here. The network, its forward and backward
passes, its loss and its Adam step are all the package's own. This file
only feeds it examples in the same order and batches the Butterfly
network gets (train.py), using the package's documented loop:
zero_grad, then forward / loss / backward per example, then adam.
"""

import math

import numpy as np

import hypercube_lcn
from portable_rng import Mt19937_64, rng_shuffle
from train import LR_MIN_FRAC


def val_rmse(net, xv, yv):
    """Root of the mean squared error over every element of the validation set."""
    total = 0.0
    for i in range(xv.shape[0]):
        d = net.forward(xv[i]).astype(np.float64) - yv[i]
        total += float(d @ d)
    return math.sqrt(total / yv.size)


def train_lcn(data, dim, z_max, gather_span, seed, lr, epochs, batch, order_seed):
    """Train one LCN on data['fit'] and score data['val'] after every epoch.

    data: {'fit': (x, y), 'val': (x, y)} of float32 arrays.
    Returns (net, scores) with the same score fields as train.train.
    """
    xf, yf = data['fit']
    xv, yv = data['val']
    net = hypercube_lcn.LCN(dim, seed=seed, z_max=z_max, gather_span=gather_span,
                            lr=lr, lr_min_frac=LR_MIN_FRAC, restore_best=True)

    n = xf.shape[0]
    n_use = n - (n % batch) or n
    order = list(range(n))
    rng = Mt19937_64(order_seed)
    best_score, best_epoch = math.inf, -1
    curve = []
    status = 'ok'

    for epoch in range(epochs):
        net.set_epoch(epoch, epochs)
        rng_shuffle(order, rng)
        for start in range(0, n_use, batch):
            net.zero_grad()
            for i in order[start:start + batch]:
                net.forward(xf[i])
                if not math.isfinite(net.loss(yf[i])):
                    status = 'diverged'
                    break
                net.backward()
            if status != 'ok':
                break
            net.adam()
        if status != 'ok':
            break
        s = val_rmse(net, xv, yv)
        if not math.isfinite(s):
            status = 'diverged'
            break
        curve.append(s)
        net.observe(s, epoch)
        if s < best_score:
            best_score, best_epoch = s, epoch

    out = {'status': status, 'epochs_run': len(curve), 'val_curve': curve,
           'best_epoch': best_epoch, 'best_score': None, 'last_score': None}
    if status == 'ok':
        out['best_score'] = best_score
        out['last_score'] = curve[-1]
        net.restore_best()
    return net, out
