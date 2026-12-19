# -*- coding: utf-8 -*-
"""Shared helpers of the REL-001 acceptance tests. Expected values come from the spec (docs/specifications/REL-001.md) and from the stored
data of commit 103e62e (gen_stored.py). Nothing here imports ztlearn, and nothing needs git at test time."""

import difflib
import hashlib
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..'))

COMMIT = '103e62e'

# the fourteen locked test files that asserted 2.0.0 at 103e62e, and the name of the version test of each (the names do not change)
LOCKED = {
    'tests/acceptance/REFAC-004/test_misc.py'                      : 'test_ac28_version_is_2_0_0',
    'tests/acceptance/REFAC-004/carried_refac002/test_model.py'    : 'test_ac30_version',
    'tests/acceptance/REFAC-005/test_backend_and_repo.py'          : 'test_ac21_version_is_unchanged',
    'tests/acceptance/REFAC-006/test_slow.py'                      : 'test_ac23_version_is_unchanged',
    'tests/acceptance/REFAC-007/test_static.py'                    : 'test_ac12_version_is_unchanged',
    'tests/acceptance/REFAC-008/test_static.py'                    : 'test_ac20_version_is_unchanged',
    'tests/acceptance/FEAT-007/test_static_docs.py'                : 'test_ac15_the_version_is_unchanged',
    'tests/acceptance/FEAT-008/test_static_docs.py'                : 'test_ac09_the_version_is_unchanged',
    'tests/acceptance/FEAT-010/test_static_docs.py'                : 'test_ac10_the_version_is_unchanged',
    'tests/acceptance/FEAT-011/test_static_docs.py'                : 'test_ac13_the_version_is_unchanged',
    'tests/acceptance/FEAT-012/test_static_docs.py'                : 'test_ac12_the_version_is_unchanged',
    'tests/acceptance/FEAT-013/test_static_docs.py'                : 'test_ac11_the_version_is_unchanged',
    'tests/acceptance/FEAT-014/test_static_docs.py'                : 'test_ac10_the_version_is_unchanged',
    'tests/acceptance/FEAT-015/test_static_docs.py'                : 'test_ac11_the_version_is_unchanged',
}

# the earlier acceptance suites that contain tests (REFAC-001 to REFAC-003 hold none: REFAC-004 carries them)
EARLIER = ['FEAT-{:03d}'.format(n) for n in range(1, 16)] + ['REFAC-{:03d}'.format(n) for n in range(4, 11)]

CHANGELOG_NAMES = ['Stack', 'Residual', 'gelu', 'silu', 'LayerNormalization', 'RMSNorm', 'sparse_categorical_crossentropy', 'Attention',
                   'MultiHeadAttention', 'FeedForward', 'TransformerBlock', 'PositionalEmbedding', 'PositionalEncoding', 'GPT', 'generate',
                   'CharTokenizer', 'perplexity', 'MixtureOfExperts', 'TiedDense', 'rotary', 'use_cache', 'CrossAttention', 'DecoderBlock',
                   'EncoderDecoder', 'Transformer', 'translate', 'seq2seq_pairs', 'shakespeare_gpt.py', 'seq2seq_transformer.py']


def stored(name):
    with open(os.path.join(HERE, name)) as f:
        return json.load(f)


def sha(data):
    if isinstance(data, str):
        data = data.encode('utf-8')
    return hashlib.sha256(data).hexdigest()


def read(relative):
    with open(os.path.join(ROOT, relative), encoding = 'utf-8') as f:
        return f.read()


def run(cmd, timeout = 6000, extra_env = None, cwd = None, drop_env = ('ZTLEARN_BACKEND', 'ZTLEARN_DIFF', 'PYTHONHASHSEED')):
    env = {k: v for k, v in os.environ.items() if k not in drop_env}
    env['PYTHONPATH'] = os.pathsep.join([ROOT, env.get('PYTHONPATH', '')])
    env['MPLBACKEND'] = 'Agg'
    env.update(extra_env or {})
    return subprocess.run(cmd, capture_output = True, text = True, env = env, cwd = cwd or ROOT, timeout = timeout)


def pytest_cmd(targets, extra = ()):
    return [sys.executable, '-m', 'pytest'] + list(targets) + ['-q', '-p', 'no:cacheprovider'] + list(extra)


def outside_changes(old_digests, new_text, first, last):
    """ the opcodes (other than equal) of the line diff against the old per-line digests that are not inside the old lines first..last
    (1-based, inclusive) """
    new_digests = [sha(l) for l in new_text.split('\n')]
    bad = []
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, old_digests, new_digests, autojunk = False).get_opcodes():
        if tag != 'equal' and not (first - 1 <= i1 and i2 <= last):
            bad.append((tag, i1 + 1, i2, j1 + 1, j2))
    return bad
