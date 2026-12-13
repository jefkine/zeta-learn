# -*- coding: utf-8 -*-
"""Times one training batch of a recurrent model: layer -> Flatten -> Dense(10, softmax)."""

import os
import sys
import json
import time
import argparse
import statistics

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))

from ztlearn import backend as B
from ztlearn.optimizers import Adam
from ztlearn.dl.models import Sequential
from ztlearn.dl.layers import RNN, GRU, LSTM, Dense, Flatten

SEED   = 5
LAYERS = ['rnn', 'gru', 'lstm']


def positive_int(minimum):
    def parse(text):
        try:
            value = int(text)
        except ValueError:
            raise argparse.ArgumentTypeError('invalid integer: {0!r}'.format(text))
        if value < minimum:
            raise argparse.ArgumentTypeError('must be >= {0}'.format(minimum))
        return value
    return parse


def build_model(layer, steps, inputs, units, truncate):
    if layer == 'rnn':
        recurrent = RNN(units, bptt_truncate = truncate, input_shape = (steps, inputs))
    elif layer == 'gru':
        recurrent = GRU(units, input_shape = (steps, inputs))
    else:
        recurrent = LSTM(units, input_shape = (steps, inputs))

    model = Sequential(init_method = 'glorot_uniform')
    model.add(recurrent)
    model.add(Flatten())
    model.add(Dense(10, activation = 'softmax'))
    model.compile(loss = 'categorical_crossentropy', optimizer = Adam(lr = 0.001))
    return model


def run_layer(layer, args):
    B.set_floatx(args.floatx)
    B.seed(SEED)
    rng    = np.random.RandomState(SEED)
    data   = rng.rand(args.batch_size, args.steps, args.inputs).astype(args.floatx)
    labels = np.eye(10, dtype = args.floatx)[rng.randint(0, 10, args.batch_size)]
    model  = build_model(layer, args.steps, args.inputs, args.units, args.truncate)

    # batch_num counts from 1 across warmup and timed batches, as Trainer.fit does
    batch_num = 0
    for _ in range(args.warmup):
        batch_num += 1
        model.train_on_batch(data, labels, epoch_num = 0, batch_num = batch_num, batch_size = args.batch_size)

    times = []
    for _ in range(args.repeats):
        batch_num += 1
        start = time.perf_counter()
        model.train_on_batch(data, labels, epoch_num = 0, batch_num = batch_num, batch_size = args.batch_size)
        times.append((time.perf_counter() - start) * 1000.0)

    for parameter in model.parameters():
        if not np.all(np.isfinite(B.to_numpy(parameter.value))):
            raise RuntimeError('non-finite {0} after training batches'.format(parameter.name))

    return {'backend'    : B.get_backend(),
            'model'      : layer,
            'layer'      : layer,
            'truncate'   : args.truncate if layer == 'rnn' else None,
            'steps'      : args.steps,
            'input_size' : args.inputs,
            'units'      : args.units,
            'batch_size' : args.batch_size,
            'dtype'      : B.floatx(),
            'diff'       : B.get_differentiation(),
            'optimizer'  : 'adam',
            'repeats'    : args.repeats,
            'warmup'     : args.warmup,
            'median_ms'  : statistics.median(times),
            'min_ms'     : min(times),
            'times_ms'   : times}


def main():
    parser = argparse.ArgumentParser(description = 'Time one training batch of a recurrent model.')
    parser.add_argument('--layer', choices = LAYERS + ['all'], default = 'all', help = 'recurrent layer (default: all)')
    parser.add_argument('--truncate', type = positive_int(1), default = 5, help = 'bptt_truncate of RNN (default: 5)')
    parser.add_argument('--steps', type = positive_int(1), default = 30, help = 'time steps (default: 30)')
    parser.add_argument('--inputs', type = positive_int(1), default = 30, help = 'inputs per step (default: 30)')
    parser.add_argument('--units', type = positive_int(1), default = 64, help = 'hidden units (default: 64)')
    parser.add_argument('--batch-size', type = positive_int(1), default = 128, help = 'batch size')
    parser.add_argument('--repeats', type = positive_int(1), default = 5, help = 'timed batches per layer')
    parser.add_argument('--warmup', type = positive_int(0), default = 1, help = 'untimed batches before timing')
    parser.add_argument('--floatx', choices = ['float32', 'float64'], default = 'float32', help = 'float type (default: float32)')
    parser.add_argument('--diff', choices = ['manual', 'auto'], default = 'manual', help = 'differentiation mode (default: manual)')
    parser.add_argument('--backend', choices = ['numpy', 'torch'], default = 'numpy', help = 'array backend (default: numpy)')
    parser.add_argument('--json', default = None, help = 'also write the results to this path')
    args = parser.parse_args()

    # the backend is chosen before anything else, then the mode
    B.set_backend(args.backend)
    # the mode is chosen before any model is built
    B.set_differentiation(args.diff)

    layers  = LAYERS if args.layer == 'all' else [args.layer]
    results = []
    for layer in layers:
        result = run_layer(layer, args)
        results.append(result)
        print('{0}: median {1:.1f} ms, min {2:.1f} ms'.format(layer, result['median_ms'], result['min_ms']))

    if args.json is not None:
        with open(args.json, 'w') as f:
            json.dump({'backend'      : args.backend,
                       'numpy_version': np.__version__,
                       'cpu_count'    : os.cpu_count(),
                       'results'      : results}, f, indent = 2)


if __name__ == '__main__':
    main()
