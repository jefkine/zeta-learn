# -*- coding: utf-8 -*-
"""Generator of recorded_1682a61.json and backend_all_1682a61.json (FEAT-001 AC-14 and AC-15). Run once, on the tree of commit
1682a61 (before the implementation), from the repo root:

    .venv/bin/python tests/acceptance/FEAT-001/gen_recorded.py

numpy backend, float64. Weights, inputs and labels come from seeded numpy generators, not from the backend's draws. Floats are
stored as hexadecimal strings. The output is deterministic: running the script twice gives byte-identical files.

Records, for a flat MLP (with BatchNormalization), a CNN and an LSTM model, in 'manual' and in 'auto' mode:
  layers      : the names of the top-level layers
  parameters  : names and shapes in order
  files       : the ordered key list of a weight file written with optimizer = True after the 5 steps (manual mode)
  <mode>      : the 5 losses and accuracies, and the final value of every parameter
The module is also imported by test_unchanged.py, which re-computes the same numbers on the tree under test.
"""

import json
import os
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, '..', '..', '..'))

import f1common as common

STEPS = 5
KINDS = ['mlp', 'cnn', 'lstm']


def flat_layers(kind):
    from ztlearn.dl.layers import Dense, BatchNormalization, Conv2D, MaxPooling2D, Flatten, LSTM
    if kind == 'mlp':
        return [Dense(8, activation = 'relu', input_shape = (6,)), BatchNormalization(), Dense(6, activation = 'tanh'), Dense(3, activation = 'softmax')]
    if kind == 'cnn':
        return [Conv2D(3, kernel_size = (3, 3), activation = 'relu', input_shape = (1, 8, 8)), MaxPooling2D(), Flatten(), Dense(3, activation = 'softmax')]
    return [LSTM(5, input_shape = (4, 4)), Flatten(), Dense(3, activation = 'softmax')]


def flat_data(kind, n = 4):
    shape = {'mlp': (n, 6), 'cnn': (n, 1, 8, 8), 'lstm': (n, 4, 4)}[kind]
    rng   = np.random.RandomState({'mlp': 1, 'cnn': 2, 'lstm': 3}[kind] + 5000)
    return 0.8 * rng.randn(*shape), np.eye(3)[rng.randint(0, 3, n)]


def flat_model(kind):
    from ztlearn.dl.models import Sequential
    model = Sequential(init_method = 'he_uniform')
    for layer in flat_layers(kind):
        model.add(layer)
    model.compile(loss = 'categorical_crossentropy', optimizer = common.optimizer())
    common.seed_params(model.parameters(), 6000 + KINDS.index(kind))
    return model


def run_kind(kind, mode):
    """ train 5 steps in the mode: returns the model and the list of (loss, accuracy) """
    common.setup('numpy', mode, 'float64', seed = 3)
    model = flat_model(kind)
    x, y  = flat_data(kind)
    return model, common.train_steps(model, x, y, STEPS)


def record_kind(kind):
    out = {}
    for mode in ('manual', 'auto'):
        model, stats = run_kind(kind, mode)
        out[mode] = {'losses': [float(l).hex() for l, a in stats], 'accuracies': [float(a).hex() for l, a in stats],
                     'values': [[p.name, common.encode(common.to_np(p.value))] for p in model.parameters()]}
        if mode == 'manual':
            out['layers']     = [layer.name for layer in model.layers]
            out['parameters'] = [[p.name, list(p.value.shape)] for p in model.parameters()]
            with tempfile.TemporaryDirectory() as folder:
                path = model.save_weights(os.path.join(folder, 'w'), optimizer = True)
                with np.load(path, allow_pickle = False) as f:
                    out['files'] = list(f.files)
    return out


def record_backend_all():
    from ztlearn.backend import numpy_backend, torch_backend
    return {'numpy': list(numpy_backend.__all__), 'torch': list(torch_backend.__all__)}


def main():
    folder = sys.argv[1] if len(sys.argv) > 1 else HERE
    with open(os.path.join(folder, 'recorded_1682a61.json'), 'w') as f:
        json.dump({kind: record_kind(kind) for kind in KINDS}, f, indent = 1, sort_keys = True)
    with open(os.path.join(folder, 'backend_all_1682a61.json'), 'w') as f:
        json.dump(record_backend_all(), f, indent = 1)
    print('wrote', folder)


if __name__ == '__main__':
    main()
