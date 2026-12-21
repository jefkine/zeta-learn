# -*- coding: utf-8 -*-

import os
import re
import subprocess
import sys

import pytest

pytest.importorskip('torch')

ROOT        = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
EXAMPLE_DIR = os.path.join(ROOT, 'examples', 'text', 'shakespeare')


@pytest.mark.slow
def test_example_runs_on_torch():
    # the example takes no option: this is its full run, on the torch backend
    env    = dict(os.environ, ZTLEARN_BACKEND = 'torch', MPLBACKEND = 'Agg', OMP_NUM_THREADS = '4', OPENBLAS_NUM_THREADS = '4')
    result = subprocess.run([sys.executable, 'shakespeare_gpt.py'], cwd = EXAMPLE_DIR, env = env, capture_output = True, timeout = 1500)
    out    = result.stdout.decode('utf-8')
    assert result.returncode == 0, result.stderr.decode('utf-8')

    epochs = re.findall(r'^epoch (\d)/5: train loss/token (\d+\.\d{4}) \| valid loss/token (\d+\.\d{4}) \| valid perplexity (\d+\.\d{2})$', out, re.M)
    assert [e[0] for e in epochs] == ['1', '2', '3', '4', '5']
    assert float(epochs[-1][2]) < float(epochs[0][2])

    block = out.split('generated ---\n')[1].split('\n--- end')[0]
    assert len(block) == len('ROMEO:') + 300 and block.startswith('ROMEO:')
