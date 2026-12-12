# -*- coding: utf-8 -*-
"""Generator of recorded_23a88c2.json (REFAC-007 AC-10). Run once, on the tree of commit 23a88c2, from the repo root:

    .venv/bin/python tests/acceptance/REFAC-007/gen_recorded.py

Uses only Sequential, compile and train_on_batch (through a7common's model builders). float64, B.seed(7), 5 train_on_batch
calls with adam on batches of 4, in manual and in auto mode, for the MLP (dropout + batch normalisation), CNN and LSTM
models. Floats are stored as hex strings so that the comparison is bit-for-bit."""

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, '..', '..', '..'))

import numpy as np

import a7common as common


def record(kind, mode):
    from ztlearn import backend as B
    B.set_floatx('float64')
    B.set_differentiation(mode)
    B.seed(7)
    model  = common.make_model(kind)
    stats  = common.train(model, kind, 5)
    params = [[p.name, list(p.value.shape), [float(v).hex() for v in np.asarray(p.value).ravel()]] for p in model.parameters()]
    return {'losses': [float(l).hex() for l, a in stats], 'accs': [float(a).hex() for l, a in stats], 'parameters': params}


if __name__ == '__main__':
    data = {kind: {mode: record(kind, mode) for mode in ('manual', 'auto')} for kind in ('mlp', 'cnn', 'lstm')}
    path = os.path.join(HERE, 'recorded_23a88c2.json')
    with open(path, 'w') as f:
        json.dump(data, f, indent = 1)
    print('wrote', path)
