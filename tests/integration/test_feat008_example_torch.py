# -*- coding: utf-8 -*-

import os
import re
import subprocess
import sys

import pytest

pytest.importorskip('torch')

ROOT        = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
EXAMPLE_DIR = os.path.join(ROOT, 'examples', 'text', 'shakespeare')


def run_example(*options):
    env = dict(os.environ, ZTLEARN_BACKEND = 'torch', MPLBACKEND = 'Agg')
    return subprocess.run([sys.executable, 'shakespeare_gpt.py'] + list(options),
                          cwd = EXAMPLE_DIR, env = env, capture_output = True, timeout = 300)


def test_example_runs_on_torch():
    result = run_example('--text', 'tinyshakespeare_short.txt', '--chars', '3000', '--length', '16', '--step', '4',
                         '--embedding', '16', '--layers', '1', '--heads', '2', '--epochs', '2', '--generate', '20',
                         '--prompt', 'ROMEO:')
    out = result.stdout.decode('utf-8')
    assert result.returncode == 0, result.stderr.decode('utf-8')

    assert len(re.findall(r'^shakespeare gpt: chars=3000 ', out, re.M)) == 1
    epochs = re.findall(r'^epoch (\d)/2: train loss/token (\d+\.\d{4}) \| valid loss/token (\d+\.\d{4}) \| valid perplexity (\d+\.\d{2})$', out, re.M)
    assert [e[0] for e in epochs] == ['1', '2']

    block = out.split('--- generated ---\n')[1].split('\n--- end ---')[0]
    assert len(block) == len('ROMEO:') + 20 and block.startswith('ROMEO:')
