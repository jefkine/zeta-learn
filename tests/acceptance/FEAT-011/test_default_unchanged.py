# -*- coding: utf-8 -*-
"""FEAT-011 AC-07: the default model (tie_weights = False, given or not) is unchanged. Stored at commit c42e7ff (gen_stored.py): for three
configurations of a small GPT (layer norm with learned positions, RMS norm with sinusoidal positions, and two experts) with every parameter set
from the closed formula f11common.formula_values, the parameter names, the logits, the loss and every parameter gradient (numpy, float64,
manual) and a weight file written by save_weights at that commit."""

import json
import os

import numpy as np
import pytest

import f11common as common

with open(os.path.join(common.HERE, 'default_c42e7ff.json')) as _f:
    STORED = json.load(_f)

CASES = sorted(STORED['cases'])
SIZES = STORED['sizes']
ATOL  = 1e-12
GIVEN = [dict(), dict(tie_weights = False)]
GIVEN_IDS = ['not-given', 'explicit-false']


def inputs():
    n, t, v = 3, SIZES['max_length'], SIZES['vocab_size']
    x = [[(3 * i + 2 * j + 1) % v for j in range(t)] for i in range(n)]
    y = [[(4 * i + 3 * j + 2) % v for j in range(t)] for i in range(n)]
    return np.array(x, dtype = np.int64), np.array(y, dtype = np.int64)


def build(case, extra):
    common.setup('numpy', 'manual', 'float64')
    kwargs = dict(SIZES, **STORED['cases'][case]['kwargs'])
    kwargs.update(extra)
    model = common.gpt_class()(**kwargs)
    model.compile(optimizer = common.optimizer())
    return model


def weight_file(case):
    return os.path.join(common.HERE, 'weights_{}_c42e7ff.npz'.format(case))


def test_ac07_the_stored_data_is_that_of_c42e7ff():
    """AC-07 (data): three stored configurations; each has the logits (3, 4, 5), a finite loss, one gradient per (unique) parameter name and a
    weight file; every stored name list has dense_1/weights and dense_1/bias and no tieddense name."""
    assert CASES == ['experts_layer', 'layer_learned', 'rms_sinusoidal']
    for case in CASES:
        rec = STORED['cases'][case]
        assert np.array(rec['logits']).shape == (3, 4, 5) and np.isfinite(rec['loss'])
        assert sorted(rec['grads']) == sorted(rec['names']) and len(rec['names']) == len(set(rec['names']))
        assert os.path.isfile(weight_file(case))
        assert 'dense_1/weights' in rec['names'] and 'dense_1/bias' in rec['names'] and not any('tied' in n for n in rec['names'])


@pytest.mark.parametrize('extra', GIVEN, ids = GIVEN_IDS)
@pytest.mark.parametrize('case', CASES)
def test_ac07_parameter_names_and_their_order_equal_the_stored_names(case, extra):
    """AC-07: the parameter names of the default model, in the order of parameters(), equal the names stored at c42e7ff (tie_weights not given
    and given as False)."""
    model = build(case, extra)
    assert [p.name for p in model.parameters()] == STORED['cases'][case]['names']
    assert model.tie_weights is False if extra else True


@pytest.mark.parametrize('extra', GIVEN, ids = GIVEN_IDS)
@pytest.mark.parametrize('case', CASES)
def test_ac07_the_layers_are_those_of_c42e7ff_and_the_last_is_a_dense(case, extra):
    """AC-07 / FR-04: the last layer of the default model is a Dense named dense_1 with the output shape (4, 5), there is no TiedDense in the
    model, and the first layer is an Embedding."""
    from ztlearn.dl import layers as L
    model = build(case, extra)
    assert type(model.layers[-1]) is L.Dense and model.layers[-1].name == 'dense_1' and tuple(model.layers[-1].output_shape) == (4, 5)
    assert type(model.layers[0]) is L.Embedding
    assert not any(type(l).__name__ == 'TiedDense' for l in model.all_layers())


@pytest.mark.parametrize('extra', GIVEN, ids = GIVEN_IDS)
@pytest.mark.parametrize('case', CASES)
def test_ac07_logits_loss_and_every_gradient_equal_the_stored_values(case, extra):
    """AC-07: from weights set by the formula, the logits, the loss of one batch and every parameter gradient (numpy, float64, manual) equal the
    values stored from c42e7ff within 1e-12 (tie_weights not given and given as False)."""
    rec   = STORED['cases'][case]
    model = build(case, extra)
    common.set_formula(model)
    x, y = inputs()
    common.assert_close(model.forward(x, training = False), np.array(rec['logits']), ATOL, 'logits')
    loss, grads = common.int_grads(model, x, y)
    assert abs(loss - rec['loss']) <= ATOL, (loss, rec['loss'])
    assert sorted(grads) == sorted(rec['grads'])
    for name, want in rec['grads'].items():
        common.assert_close(grads[name], np.array(want), ATOL, name)


@pytest.mark.parametrize('case', CASES)
def test_ac07_auto_mode_gives_the_stored_gradients_too(case):
    """AC-07: in auto mode the default model's loss and gradients equal the values stored from the manual run at c42e7ff within 1e-10."""
    rec   = STORED['cases'][case]
    model = build(case, dict(tie_weights = False))
    common.setup('numpy', 'auto', 'float64')
    common.set_formula(model)
    x, y = inputs()
    loss, grads = common.int_grads(model, x, y)
    assert abs(loss - rec['loss']) <= 1e-10
    for name, want in rec['grads'].items():
        common.assert_close(grads[name], np.array(want), 1e-10, name)


@pytest.mark.parametrize('extra', GIVEN, ids = GIVEN_IDS)
@pytest.mark.parametrize('case', CASES)
def test_ac07_a_weight_file_written_at_c42e7ff_loads_and_gives_the_stored_logits(case, extra):
    """AC-07: the .npz file that save_weights wrote at c42e7ff loads into a default model of the same configuration (whose own weights are
    different) and the model then gives the stored logits within 1e-12; the parameters equal the formula values."""
    rec   = STORED['cases'][case]
    model = build(case, extra)
    common.seed_random(model, 5)
    model.load_weights(weight_file(case))
    x, _ = inputs()
    common.assert_close(model.forward(x, training = False), np.array(rec['logits']), ATOL, 'logits')
    for p in model.parameters():
        common.assert_close(p.value, common.formula_values(p.name, tuple(p.value.shape)), ATOL, p.name)


@pytest.mark.parametrize('case', CASES)
def test_ac07_a_weight_file_written_now_has_the_keys_and_arrays_of_the_file_of_c42e7ff(case, tmp_path):
    """AC-07: save_weights of the default model writes a file with exactly the array names of the file stored from c42e7ff, with equal arrays."""
    model = build(case, dict(tie_weights = False))
    common.set_formula(model)
    path = model.save_weights(str(tmp_path / 'w'))
    with np.load(path, allow_pickle = False) as now, np.load(weight_file(case), allow_pickle = False) as then:
        assert sorted(now.files) == sorted(then.files)
        for k in then.files:
            assert np.array_equal(now[k], then[k]), k


def test_ac07_the_default_model_has_no_tied_dense_even_with_experts_and_the_count_is_the_formula():
    """AC-07: the parameter count of the default model (tie_weights not given) equals the closed formula for untied models, and so does the
    count read from the stored names' shapes in the weight file."""
    common.setup('numpy', 'manual', 'float64')
    model = common.make_gpt(num_experts = 2)
    assert common.parameter_count(model) == common.expected_count(10, 8, 16, 2, 4, None, 2, tie = False)
    with np.load(weight_file('layer_learned'), allow_pickle = False) as then:
        stored_count = sum(int(then[k].size) for k in then.files if not k.startswith('__'))
    assert stored_count == common.expected_count(5, 4, 4, 2, 2, 8, None, 'learned', 'layer', tie = False)
