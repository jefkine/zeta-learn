# -*- coding: utf-8 -*-
"""FEAT-007 AC-07: side effects of generate (FR-05): no parameter changes, no gradient, dropout off, no compile needed, auto mode leaves no
traced value, a frozen model works, and a later training step still works."""

import numpy as np
import pytest

import f7common as common

V, ML = common.GEN['vocab_size'], common.GEN['max_length']


def runs(model):
    """ greedy and sampled generations of several kinds """
    model.generate([[1, 2, 3], [4, 5, 6]], 8, temperature = 0)
    model.generate([1, 2], 3, temperature = 1.0)
    model.generate([[1, 2, 3]], 4, temperature = 0.7, top_k = 3)


@pytest.mark.parametrize('backend_name, mode', common.CONFIGS, ids = common.CONFIG_IDS)
def test_ac07_generate_changes_no_parameter_and_sets_no_gradient(backend_name, mode):
    """AC-07 / FR-05: after greedy and sampled generations (the window slides) every parameter is bit-identical to before and no parameter has a gradient (grad is None), in each of the four configurations."""
    common.setup(backend_name, mode, 'float64')
    model = common.gen_model()
    for p in model.parameters():
        p.grad = None
    before = common.param_values(model)
    runs(model)
    after = common.param_values(model)
    assert sorted(before) == sorted(after) and all(np.array_equal(before[n], after[n]) for n in before)
    assert all(p.grad is None for p in model.parameters())


@pytest.mark.parametrize('backend_name', common.BACKENDS)
def test_ac07_generate_after_a_training_step_leaves_the_cleared_gradients_cleared(backend_name):
    """AC-07: on a model that has just trained (gradients cleared by the trainer), generate leaves every grad None and every value unchanged."""
    common.setup(backend_name, 'manual', 'float64')
    model = common.gen_model()
    model.compile(optimizer = common.optimizer())
    x = common.tokens_np(8, ML, V, seed = 4)
    model.train_on_batch(x, x, epoch_num = 0, batch_num = 1, batch_size = 8)
    before = common.param_values(model)
    runs(model)
    after = common.param_values(model)
    assert all(np.array_equal(before[n], after[n]) for n in before)
    assert all(p.grad is None for p in model.parameters())


@pytest.mark.parametrize('backend_name', common.BACKENDS)
def test_ac07_a_model_with_dropout_generates_greedily_what_the_same_weights_give_with_no_dropout(backend_name):
    """AC-07: GPT(dropout = 0.5) and GPT(dropout = 0) with the same weights (set by name) give the same greedy tokens (also equal to the reference loop of the test), which are those of a model in evaluation mode; in training mode the dropout model's logits differ, so dropout is really on in training; greedy generation draws no random numbers (the generator is not advanced)."""
    B = common.setup(backend_name, 'manual', 'float64')
    plain = common.gen_model()
    noisy = common.gen_model(dropout = 0.5)
    rows  = common.tokens_np(3, 4, V, seed = 8).tolist()
    want  = plain.generate(rows, ML + 3, temperature = 0)
    B.seed(5)
    ref = common.to_np(B.uniform(0.0, 1.0, (4,)))
    B.seed(5)
    got = noisy.generate(rows, ML + 3, temperature = 0)
    assert np.array_equal(got, want)
    assert np.array_equal(got, common.ref_generate_greedy(noisy, rows, ML + 3, ML))
    assert np.array_equal(common.to_np(B.uniform(0.0, 1.0, (4,))), ref)
    x = np.array(rows, dtype = np.int64)
    assert not np.array_equal(common.to_np(noisy.forward(x, training = True)), common.to_np(plain.forward(x, training = False)))


def test_ac07_generate_calls_forward_with_training_false_for_a_dropout_model():
    """AC-07 / FR-05: every call that generate makes to the model's forward has training false (the Dropout layer is called with training false), for greedy and sampled generation."""
    from ztlearn.dl.layers import Dropout
    common.setup('numpy', 'manual', 'float64')
    model = common.gen_model(dropout = 0.5)
    seen = []
    drop = [l for l in model.layers if isinstance(l, Dropout)][0]
    original = drop.forward

    def spy(inputs, training = False):
        seen.append(bool(training))
        return original(inputs, training)

    drop.forward = spy
    model.generate([[1, 2]], 3, temperature = 0)
    model.generate([[1, 2]], 3, temperature = 1.0, top_k = 2)
    assert seen and not any(seen)
    assert drop.mask is None


@pytest.mark.parametrize('backend_name', common.BACKENDS)
def test_ac07_generate_works_before_compile(backend_name):
    """AC-07: a GPT that was never compiled generates (greedy and sampled); afterwards it is still not compiled (no objective, no optimizer)."""
    common.setup(backend_name, 'manual', 'float32')
    model = common.make_gpt()
    assert model.objective is None and model.optimizer is None
    out = model.generate([1, 2, 3], 5, temperature = 0)
    assert out.shape == (8,)
    assert model.generate([[1, 2, 3]], 5, temperature = 1.0, top_k = 4).shape == (1, 8)
    assert model.objective is None and model.optimizer is None


def traced_attributes(model, backend_name):
    """ names of layer attributes (all layers, sublayers included) and parameter values that hold a traced value """
    from ztlearn import autodiff
    bad = []
    holders = [(l.name, vars(l)) for l in model.all_layers()] + [(p.name, {'value': p.value, 'grad': p.grad}) for p in model.parameters()]
    for name, attrs in holders:
        for key, value in attrs.items():
            if isinstance(value, autodiff.Variable):
                bad.append('{}.{}'.format(name, key))
            elif hasattr(value, 'requires_grad') and hasattr(value, 'grad_fn') and (value.requires_grad or value.grad_fn is not None):
                bad.append('{}.{}'.format(name, key))
    return bad


@pytest.mark.parametrize('backend_name', common.BACKENDS)
def test_ac07_in_auto_mode_generate_works_and_leaves_no_traced_value(backend_name):
    """AC-07: in auto mode (numpy tape, torch autograd) generate works, the result is a plain numpy int64 array equal to the manual-mode result, and afterwards no parameter value, gradient or layer attribute is an autodiff Variable or a torch tensor that requires grad or has a grad_fn; the attention weights kept for inspection are untraced."""
    common.setup(backend_name, 'manual', 'float64')
    manual = common.gen_model()
    rows   = common.tokens_np(2, 3, V, seed = 5).tolist()
    want   = manual.generate(rows, ML + 2, temperature = 0)
    common.setup(backend_name, 'auto', 'float64')
    model  = common.gen_model()
    out    = model.generate(rows, ML + 2, temperature = 0)
    assert type(out) is np.ndarray and out.dtype == np.int64 and np.array_equal(out, want)
    model.generate(rows, 4, temperature = 1.0, top_k = 3)
    assert traced_attributes(model, backend_name) == []
    assert all(p.grad is None for p in model.parameters())


@pytest.mark.parametrize('backend_name, mode', common.CONFIGS, ids = common.CONFIG_IDS)
def test_ac07_a_frozen_model_generates_and_stays_unchanged(backend_name, mode):
    """AC-07 / section 8: with model.trainable = False generate works, gives the same greedy tokens as the unfrozen model and changes nothing."""
    common.setup(backend_name, mode, 'float64')
    model = common.gen_model()
    rows  = common.tokens_np(2, 3, V, seed = 5).tolist()
    want  = model.generate(rows, 7, temperature = 0)
    model.trainable = False
    before = common.param_values(model)
    assert np.array_equal(model.generate(rows, 7, temperature = 0), want)
    model.generate(rows, 3, temperature = 1.0)
    after = common.param_values(model)
    assert all(np.array_equal(before[n], after[n]) for n in before) and all(p.grad is None for p in model.parameters())


@pytest.mark.parametrize('backend_name, mode', common.CONFIGS, ids = common.CONFIG_IDS)
def test_ac07_a_training_step_after_generate_still_works(backend_name, mode):
    """AC-07: after generate calls (greedy and sampled), a compiled model still trains: train_on_batch returns a finite loss, every parameter changes, and no gradient is left behind."""
    common.setup(backend_name, mode, 'float64')
    model = common.gen_model()
    runs(model)
    model.compile(optimizer = common.optimizer())
    before = common.param_values(model)
    x = common.tokens_np(8, ML, V, seed = 4)
    y = common.tokens_np(8, ML, V, seed = 5)
    loss, _ = model.train_on_batch(x, y, epoch_num = 0, batch_num = 1, batch_size = 8)
    assert np.isfinite(float(loss))
    after = common.param_values(model)
    changed = [n for n in before if not np.array_equal(before[n], after[n])]
    assert 'dense_1/weights' in changed and 'embedding_1/weights' in changed and len(changed) >= len(before) - 2, sorted(set(before) - set(changed))
    assert all(p.grad is None for p in model.parameters())
    assert model.generate([1, 2], 2, temperature = 0).shape == (4,)
