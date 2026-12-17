# -*- coding: utf-8 -*-
"""FEAT-010 AC-03: the default model (no num_experts) is unchanged. Stored at commit f30bf15 (gen_stored.py): for two configurations of a
small GPT with every parameter set from the closed formula f10common.formula_values, the parameter names, the logits, the loss and every
parameter gradient (numpy, float64, manual) and a weight file written by save_weights at that commit."""

import json
import os

import numpy as np
import pytest

import f10common as common

with open(os.path.join(common.HERE, 'default_f30bf15.json')) as _f:
    STORED = json.load(_f)

CASES = sorted(STORED['cases'])
SIZES = STORED['sizes']
ATOL  = 1e-12


def inputs():
    n, t, v = 3, SIZES['max_length'], SIZES['vocab_size']
    x = [[(3 * i + 2 * j + 1) % v for j in range(t)] for i in range(n)]
    y = [[(4 * i + 3 * j + 2) % v for j in range(t)] for i in range(n)]
    return np.array(x, dtype = np.int64), np.array(y, dtype = np.int64)


def build(case, explicit_none = False):
    common.setup('numpy', 'manual', 'float64')
    kwargs = dict(SIZES, **STORED['cases'][case]['kwargs'])
    if explicit_none:
        kwargs.update(num_experts = None, expert_top_k = None)
    model = common.gpt_class()(**kwargs)
    model.compile(optimizer = common.optimizer())
    return model


def test_ac03_the_stored_data_is_that_of_f30bf15():
    """AC-03 (data): two stored configurations; each has the logits (3, 4, 5), a finite loss, one gradient per (unique) parameter name and a
    weight file, and no stored name is a gate or an expert parameter."""
    assert CASES == ['layer_learned', 'rms_sinusoidal']
    for case in CASES:
        rec = STORED['cases'][case]
        assert np.array(rec['logits']).shape == (3, 4, 5) and np.isfinite(rec['loss'])
        assert sorted(rec['grads']) == sorted(rec['names']) and len(rec['names']) == len(set(rec['names']))
        assert os.path.isfile(os.path.join(common.HERE, 'weights_{}_f30bf15.npz'.format(case)))
    assert not any('feed_forward/gate' in n or 'expert_' in n for c in CASES for n in STORED['cases'][c]['names'])


@pytest.mark.parametrize('explicit_none', [False, True], ids = ['no-arguments', 'explicit-none'])
@pytest.mark.parametrize('case', CASES)
def test_ac03_parameter_names_and_their_order_equal_the_stored_names(case, explicit_none):
    """AC-03: the parameter names of the default model, in the order of parameters(), equal the names stored at f30bf15 (also with
    num_experts = None and expert_top_k = None given explicitly)."""
    model = build(case, explicit_none)
    assert [p.name for p in model.parameters()] == STORED['cases'][case]['names']


@pytest.mark.parametrize('explicit_none', [False, True], ids = ['no-arguments', 'explicit-none'])
@pytest.mark.parametrize('case', CASES)
def test_ac03_logits_loss_and_every_gradient_equal_the_stored_values(case, explicit_none):
    """AC-03: from weights set by the formula, the logits, the loss of one batch and every parameter gradient (numpy, float64, manual) equal the
    values stored from f30bf15 within 1e-12 (also with num_experts = None and expert_top_k = None given explicitly)."""
    rec   = STORED['cases'][case]
    model = build(case, explicit_none)
    common.set_formula(model)
    x, y = inputs()
    common.assert_close(model.forward(x, training = False), np.array(rec['logits']), ATOL, 'logits')
    loss, grads = common.int_grads(model, x, y)
    assert abs(loss - rec['loss']) <= ATOL, (loss, rec['loss'])
    assert sorted(grads) == sorted(rec['grads'])
    for name, want in rec['grads'].items():
        common.assert_close(grads[name], np.array(want), ATOL, name)


@pytest.mark.parametrize('case', CASES)
def test_ac03_a_weight_file_written_at_f30bf15_loads_and_gives_the_stored_logits(case):
    """AC-03: the .npz file that save_weights wrote at f30bf15 loads into a default model of the same configuration (whose own weights are
    different) and the model then gives the stored logits within 1e-12; the parameters equal the formula values."""
    rec   = STORED['cases'][case]
    model = build(case)
    common.seed_random(model, 5)
    model.load_weights(os.path.join(common.HERE, 'weights_{}_f30bf15.npz'.format(case)))
    x, _ = inputs()
    common.assert_close(model.forward(x, training = False), np.array(rec['logits']), ATOL, 'logits')
    for p in model.parameters():
        common.assert_close(p.value, common.formula_values(p.name, tuple(p.value.shape)), ATOL, p.name)


@pytest.mark.parametrize('case', CASES)
def test_ac03_a_weight_file_written_now_has_the_keys_of_the_file_of_f30bf15(case):
    """AC-03 / FR-02: save_weights of the default model writes a file with exactly the array names of the file stored from f30bf15."""
    import tempfile
    model = build(case)
    common.set_formula(model)
    with tempfile.TemporaryDirectory() as tmp:
        path = model.save_weights(os.path.join(tmp, 'w'))
        with np.load(path, allow_pickle = False) as now, np.load(os.path.join(common.HERE, 'weights_{}_f30bf15.npz'.format(case)), allow_pickle = False) as then:
            assert sorted(now.files) == sorted(then.files)
            for k in then.files:
                assert np.array_equal(now[k], then[k]), k
