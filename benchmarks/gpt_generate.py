# -*- coding: utf-8 -*-
"""Times GPT.generate without and with the key-value cache and checks that the two token arrays are equal."""

import os
import sys
import json
import time
import argparse

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))

from ztlearn import backend as B
from ztlearn.dl.models import GPT

SEED       = 5
VOCAB_SIZE = 64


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


def timed_generate(model, prompt, new, use_cache):
    start  = time.perf_counter()
    tokens = model.generate(prompt, new, temperature = 0, use_cache = use_cache)
    return (time.perf_counter() - start) * 1000.0, tokens


def main():
    parser = argparse.ArgumentParser(description = 'Time GPT.generate without and with the key-value cache.')
    parser.add_argument('--backend', choices = ['numpy', 'torch'], default = 'numpy', help = 'array backend (default: numpy)')
    parser.add_argument('--floatx', choices = ['float32', 'float64'], default = 'float32', help = 'float type (default: float32)')
    parser.add_argument('--length', type = positive_int(1), default = 256, help = 'max_length of the model (default: 256)')
    parser.add_argument('--embedding', type = positive_int(1), default = 64, help = 'embedding size (default: 64)')
    parser.add_argument('--layers', type = positive_int(1), default = 2, help = 'transformer blocks (default: 2)')
    parser.add_argument('--heads', type = positive_int(1), default = 4, help = 'attention heads (default: 4)')
    parser.add_argument('--positional', choices = ['learned', 'sinusoidal', 'rotary'], default = 'learned', help = 'position scheme (default: learned)')
    parser.add_argument('--prompt', type = positive_int(1), default = 8, help = 'prompt tokens (default: 8)')
    parser.add_argument('--new', type = positive_int(1), default = None, help = 'tokens to generate (default: length - prompt, at least 1)')
    parser.add_argument('--repeats', type = positive_int(1), default = 3, help = 'timed runs of each path (default: 3)')
    parser.add_argument('--json', default = None, help = 'also write the results to this path')
    args = parser.parse_args()

    B.set_backend(args.backend)
    B.set_floatx(args.floatx)
    B.seed(SEED)

    new    = args.new if args.new is not None else max(args.length - args.prompt, 1)
    model  = GPT(VOCAB_SIZE, args.length, args.embedding, args.layers, args.heads, positional = args.positional)
    prompt = np.random.RandomState(SEED).randint(0, VOCAB_SIZE, args.prompt)

    plain_times, cached_times = [], []
    plain_tokens = cached_tokens = None
    for _ in range(args.repeats):
        elapsed, plain_tokens = timed_generate(model, prompt, new, False)
        plain_times.append(elapsed)
        elapsed, cached_tokens = timed_generate(model, prompt, new, True)
        cached_times.append(elapsed)

    plain_ms, cached_ms = min(plain_times), min(cached_times)
    ratio = plain_ms / cached_ms
    equal = bool(np.array_equal(plain_tokens, cached_tokens))

    print('without cache: {0:.1f} ms'.format(plain_ms))
    print('with cache: {0:.1f} ms'.format(cached_ms))
    print('ratio (without / with): {0:.2f}'.format(ratio))
    print('tokens equal: {0}'.format(equal))

    if args.json is not None:
        with open(args.json, 'w') as f:
            json.dump({'backend'            : args.backend,
                       'dtype'              : args.floatx,
                       'positional'         : args.positional,
                       'length'             : args.length,
                       'embedding'          : args.embedding,
                       'layers'             : args.layers,
                       'heads'              : args.heads,
                       'prompt'             : args.prompt,
                       'new'                : new,
                       'repeats'            : args.repeats,
                       'no_cache_min_ms'    : plain_ms,
                       'cache_min_ms'       : cached_ms,
                       'no_cache_times_ms'  : plain_times,
                       'cache_times_ms'     : cached_times,
                       'ratio'              : ratio,
                       'tokens_equal'       : equal,
                       'numpy_version'      : np.__version__,
                       'cpu_count'          : os.cpu_count()}, f, indent = 2)

    if not equal:
        sys.exit(1)


if __name__ == '__main__':
    main()
