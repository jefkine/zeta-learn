# -*- coding: utf-8 -*-
"""REFAC-011 AC-03: on torch, GPT.generate and Transformer.translate return the tokens stored from 6b19be5 for the same calls as AC-01 / AC-02
(each in a fresh interpreter with ZTLEARN_BACKEND = torch: the weights are the same numpy values, the draws are those of the torch generator),
and the next draw equals the stored one. Needs torch; the tests are not run without it (an import error of torch is an error of the environment)."""

import json
import os
import subprocess
import sys

import pytest

import r11common as common

torch = pytest.importorskip('torch')

STORED = common.stored('tokens_torch_6b19be5.json')

SCRIPT = ('import sys, json; sys.path.insert(0, {here!r}); import r11common as c; '
          'print(json.dumps({{"gpt": c.run_gpt(sys.argv[1], "torch"), "translate": c.run_translate(sys.argv[1], "torch")}} if sys.argv[1] in c.TRANSLATE_MODELS '
          'else {{"gpt": c.run_gpt(sys.argv[1], "torch")}}))')


def in_torch_process(name):
    env = {k: v for k, v in os.environ.items() if k != 'ZTLEARN_DIFF'}
    env.update(ZTLEARN_BACKEND = 'torch', PYTHONPATH = common.ROOT)
    proc = subprocess.run([sys.executable, '-c', SCRIPT.format(here = common.HERE), name], cwd = common.ROOT, env = env, capture_output = True, text = True, timeout = 1200)
    assert proc.returncode == 0, proc.stderr[-2000:]
    return json.loads(proc.stdout.strip().splitlines()[-1])


@pytest.mark.parametrize('name', sorted(common.GPT_MODELS))
def test_ac03_generate_on_torch_returns_the_stored_tokens_and_the_next_draw(name):
    """AC-03: the 30 calls of the model give the tokens and next draws stored at 6b19be5 on the torch backend."""
    got = in_torch_process(name)['gpt']
    bad = [k for k in got if got[k] != STORED['gpt'][name][k]]
    assert sorted(got) == sorted(STORED['gpt'][name]) and bad == [], bad[:5]


@pytest.mark.parametrize('name', sorted(common.TRANSLATE_MODELS))
def test_ac03_translate_on_torch_returns_the_stored_tokens_and_the_next_draw(name):
    """AC-03: the 24 translate calls give the tokens and next draws stored at 6b19be5 on the torch backend."""
    got = in_torch_process(name)['translate']
    bad = [k for k in got if got[k] != STORED['translate'][name][k]]
    assert sorted(got) == sorted(STORED['translate'][name]) and bad == [], bad[:5]
