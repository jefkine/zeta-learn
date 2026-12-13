# -*- coding: utf-8 -*-
"""Times one training batch of the digits CNN at 8x8 and 28x28 input."""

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
from ztlearn.dl.layers import BatchNormalization, Conv2D
from ztlearn.dl.layers import Dropout, Dense, Flatten, MaxPooling2D

SEED = 5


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


def build_model(size):
    model = Sequential(init_method = 'he_uniform')
    model.add(Conv2D(filters = 32, kernel_size = (3, 3), activation = 'relu', input_shape = (1, size, size), padding = 'same'))
    model.add(Dropout(0.25))
    model.add(BatchNormalization())
    model.add(Conv2D(filters = 64, kernel_size = (3, 3), activation = 'relu', padding = 'same'))
    model.add(MaxPooling2D(pool_size = (2, 2)))
    model.add(Dropout(0.25))
    model.add(BatchNormalization())
    model.add(Flatten())
    model.add(Dense(256, activation = 'relu'))
    model.add(Dropout(0.5))
    model.add(BatchNormalization())
    model.add(Dense(10, activation = 'softmax'))
    model.compile(loss = 'categorical_crossentropy', optimizer = Adam(lr = 0.001))
    return model


def run_size(size, repeats, warmup, batch_size, floatx):
    B.set_floatx(floatx)
    B.seed(SEED)
    rng    = np.random.RandomState(SEED)
    data   = rng.rand(batch_size, 1, size, size).astype(floatx)
    labels = np.eye(10, dtype = floatx)[rng.randint(0, 10, batch_size)]
    model  = build_model(size)

    # batch_num counts from 1 across warmup and timed batches, as Trainer.fit does
    batch_num = 0
    for _ in range(warmup):
        batch_num += 1
        model.train_on_batch(data, labels, epoch_num = 0, batch_num = batch_num, batch_size = batch_size)

    times = []
    for _ in range(repeats):
        batch_num += 1
        start = time.perf_counter()
        model.train_on_batch(data, labels, epoch_num = 0, batch_num = batch_num, batch_size = batch_size)
        times.append((time.perf_counter() - start) * 1000.0)

    for parameter in model.parameters():
        if not np.all(np.isfinite(B.to_numpy(parameter.value))):
            raise RuntimeError('non-finite {0} after training batches'.format(parameter.name))

    return {'backend'    : B.get_backend(),
            'model'      : 'cnn_{0}x{0}'.format(size),
            'input_size' : size,
            'batch_size' : batch_size,
            'dtype'      : B.floatx(),
            'diff'       : B.get_differentiation(),
            'optimizer'  : 'adam',
            'repeats'    : repeats,
            'warmup'     : warmup,
            'median_ms'  : statistics.median(times),
            'min_ms'     : min(times),
            'times_ms'   : times}


def main():
    parser = argparse.ArgumentParser(description = 'Time one training batch of the digits CNN.')
    parser.add_argument('--size', choices = ['8', '28', 'all'], default = 'all',
                        help = 'input height and width (default: all)')
    parser.add_argument('--repeats', type = positive_int(1), default = 5, help = 'timed batches per size')
    parser.add_argument('--warmup', type = positive_int(0), default = 1, help = 'untimed batches before timing')
    parser.add_argument('--batch-size', type = positive_int(1), default = 128, help = 'batch size')
    parser.add_argument('--floatx', choices = ['float32', 'float64'], default = 'float32', help = 'float type (default: float32)')
    parser.add_argument('--diff', choices = ['manual', 'auto'], default = 'manual', help = 'differentiation mode (default: manual)')
    parser.add_argument('--backend', choices = ['numpy', 'torch'], default = 'numpy', help = 'array backend (default: numpy)')
    parser.add_argument('--json', default = None, help = 'also write the results to this path')
    args = parser.parse_args()

    # the backend is chosen before anything else, then the mode
    B.set_backend(args.backend)
    # the mode is chosen before any model is built
    B.set_differentiation(args.diff)

    sizes   = [8, 28] if args.size == 'all' else [int(args.size)]
    results = []
    for size in sizes:
        result = run_size(size, args.repeats, args.warmup, args.batch_size, args.floatx)
        results.append(result)
        print('{0}: median {1:.1f} ms, min {2:.1f} ms'.format(result['model'], result['median_ms'], result['min_ms']))

    if args.json is not None:
        with open(args.json, 'w') as f:
            json.dump({'backend'      : args.backend,
                       'numpy_version': np.__version__,
                       'cpu_count'    : os.cpu_count(),
                       'results'      : results}, f, indent = 2)


if __name__ == '__main__':
    main()
