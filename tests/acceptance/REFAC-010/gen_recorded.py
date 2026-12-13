# -*- coding: utf-8 -*-
"""Generator of recorded_e2a2e47.json (REFAC-010 AC-03, AC-06, AC-08). Run once, on the tree of commit e2a2e47 (before the
implementation), from the repo root:

    .venv/bin/python tests/acceptance/REFAC-010/gen_recorded.py

numpy backend, manual mode, float64. Weights, inputs and upstream gradients come from seeded numpy generators (r10common),
not from the backend's draws. Floats are stored as hexadecimal strings. The output is deterministic: running the script
twice gives byte-identical files.

Records:
  layers   : per configuration C: parameter names / shapes / dtypes, forward output, input gradient, parameter gradients
  stacks   : per pair of recurrent layers (AC-06): output, input gradient, parameter gradients of both layers
  training : per recurrent kind, model layer -> Flatten -> Dense(softmax): 5 train_on_batch losses and final parameters
"""

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, '..', '..', '..'))

import r10common as common


def record_layer(kind, trunc, shape_key):
    layer, data   = common.build_layer(kind, trunc, shape_key)
    out, dx, grads = common.run_layer(layer, data['x'], data['g'])
    return {'parameters': common.param_info(layer), 'out': common.encode(out), 'dx': common.encode(dx),
            'grads': [common.encode(g) for g in grads]}


def record_stack(stack):
    layers, x, g   = common.build_stack(stack)
    out, dx, grads = common.run_stack(layers, x, g)
    return {'out': common.encode(out), 'dx': common.encode(dx),
            'grads': [[common.encode(a) for a in layer_grads] for layer_grads in grads],
            'parameters': [common.param_info(layer) for layer in layers]}


def record_training(kind, trunc):
    model = common.build_model(kind, trunc, 'train')
    stats = common.train_steps(model, kind, 'train', 5)
    return {'losses': [float(l).hex() for l, a in stats],
            'parameters': [[p.name, common.encode(common.to_np(p.value))] for p in model.parameters()]}


def main():
    from ztlearn import backend as B
    B.set_backend('numpy')
    B.set_floatx('float64')
    B.set_differentiation('manual')
    data = {'layers'  : {common.config_id(*c): record_layer(*c) for c in common.all_configs()},
            'stacks'  : {common.stack_id(s): record_stack(s) for s in common.STACKS},
            'training': {kind: record_training(kind, 5 if kind == 'rnn' else None) for kind in ('rnn', 'gru', 'lstm')}}
    path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, 'recorded_e2a2e47.json')
    with open(path, 'w') as f:
        json.dump(data, f, indent = 1, sort_keys = True)
    print('wrote', path)


if __name__ == '__main__':
    main()
