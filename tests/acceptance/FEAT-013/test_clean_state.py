# -*- coding: utf-8 -*-
"""FEAT-013 AC-08: clean state. After generate with the cache (also with max_new_tokens = 0, and when a layer raises inside a step) every layer
that has the mode reports cached_length None; fit, evaluate, predict and a second generate then behave as on a model that never used the cache
(two models with the same weights, one of which used the cache, give the same parameters after the same training and the same results); the
model's parameters and gradients are not changed by generate. A layer 'raises inside a step' here: the test wraps the forward of one layer of the
model (an instance attribute; also an attention layer nested in a block, the positional layer, the first layer and the last one) so that its
n-th call raises RuntimeError."""

import numpy as np
import pytest

import f13common as common

ML = common.GEN['max_length']
V  = common.GEN['vocab_size']
CASES = ['learned', 'rotary_experts_tied']


def prompt_rows(n, t, seed = 3):
    return common.tokens_np(n, t, V, seed).tolist()


def fail_on_call(layer, n):
    """ make the n-th call (1-based) of layer.forward raise RuntimeError('boom'); returns the list that counts the calls """
    original = layer.forward
    count = []

    def forward(inputs, training = False):
        count.append(1)
        if len(count) == n:
            raise RuntimeError('boom')
        return original(inputs, training)

    layer.forward = forward
    return count


def unwrap(layer):
    layer.__dict__.pop('forward', None)


@pytest.mark.parametrize('case', CASES)
@pytest.mark.parametrize('config', common.CONFIGS, ids = common.CONFIG_IDS)
def test_ac08_every_layer_is_out_of_the_mode_after_generate(config, case):
    """AC-08: after generate with use_cache = True, with 0, 1, 4 and 9 new tokens and prompts of 3, max_length and more than max_length
    tokens (greedy and sampled), on both backends and in both modes, every layer has cached_length None and the model has the layers
    that the configuration says (so the check is not empty)."""
    backend_name, mode = config
    B = common.setup(backend_name, mode, 'float64')
    model = common.make_gpt(case, seed = 5)
    assert len(common.cache_layers(model)) == common.expected_cache_layers(case)
    for t0 in (3, ML, ML + 2):
        for new in (0, 1, 4, 9):
            model.generate(prompt_rows(2, t0), new, temperature = 0, use_cache = True)
            assert common.all_off(model), (t0, new)
            model.generate(prompt_rows(2, t0), new, temperature = 1.0, top_k = 3, use_cache = True)
            assert common.all_off(model), (t0, new)


@pytest.mark.parametrize('backend_name', common.BACKENDS)
@pytest.mark.parametrize('where', ['embedding', 'positional', 'block_attention', 'last_attention', 'final_norm', 'output'],
                         ids = ['embedding', 'positional', 'block_attention', 'last_attention', 'final_norm', 'output'])
@pytest.mark.parametrize('call', [1, 3, 8], ids = ['prompt', 'cached_step', 'window_step'])
def test_ac08_when_a_layer_raises_inside_a_step_every_layer_is_out_of_the_mode(backend_name, where, call):
    """AC-08 / FR-04: a layer of the model (the embedding, the positional layer, the first block's attention, the last block's attention, the
    final norm, the output layer) is wrapped so that its n-th call raises RuntimeError('boom'), n being 1 (the prompt), 3 (a step that uses
    the cache) or 8 (a step after the window has started to slide: prompt of 3, max_length 6, 9 new tokens); generate with the cache
    raises that error, and afterwards every layer has cached_length None; a later generate works and equals one on a fresh model."""
    common.setup(backend_name, 'manual', 'float64')
    model = common.make_gpt('learned', seed = 5)
    fresh = common.make_gpt('learned', seed = 5)
    layers = {'embedding': model.layers[0], 'positional': model.layers[1], 'final_norm': model.layers[-2], 'output': model.layers[-1],
              'block_attention': common.attention_of(model)[0], 'last_attention': common.attention_of(model)[-1]}
    target = layers[where]
    count = fail_on_call(target, call)
    with pytest.raises(RuntimeError, match = 'boom'):
        model.generate(prompt_rows(2, 3), 9, temperature = 0, use_cache = True)
    assert len(count) == call, 'the layer was not reached as many times as the test expects'
    assert common.all_off(model), common.lengths(model)
    unwrap(target)
    rows = prompt_rows(2, 3)
    assert np.array_equal(model.generate(rows, 9, temperature = 0, use_cache = True), fresh.generate(rows, 9, temperature = 0))
    assert common.all_off(model)


@pytest.mark.parametrize('backend_name', common.BACKENDS)
def test_ac08_a_layer_that_raises_in_the_window_phase_leaves_a_prompt_longer_than_max_length_clean(backend_name):
    """AC-08: with a prompt longer than max_length (no cache is used) a failing layer leaves every layer with cached_length None."""
    common.setup(backend_name, 'manual', 'float64')
    model = common.make_gpt('rotary', seed = 5)
    target = common.attention_of(model)[0]
    fail_on_call(target, 2)
    with pytest.raises(RuntimeError, match = 'boom'):
        model.generate(prompt_rows(2, ML + 2), 4, temperature = 0, use_cache = True)
    assert common.all_off(model)


@pytest.mark.parametrize('config', common.CONFIGS, ids = common.CONFIG_IDS)
@pytest.mark.parametrize('case', CASES)
def test_ac08_generate_changes_neither_parameters_nor_gradients(config, case):
    """AC-08: generate with the cache (greedy, sampled, crossing max_length, and one that raised) leaves every parameter value equal to
    what it was (exactly) and every gradient as it was (None before any training)."""
    backend_name, mode = config
    common.setup(backend_name, mode, 'float64')
    model = common.make_gpt(case, seed = 5)
    before = common.param_values(model)
    grads  = [p.grad for p in model.parameters()]
    model.generate(prompt_rows(2, 3), 9, temperature = 0, use_cache = True)
    model.generate(prompt_rows(2, 2), 9, temperature = 1.0, top_k = 2, use_cache = True)
    target = common.attention_of(model)[-1]
    fail_on_call(target, 2)
    with pytest.raises(RuntimeError):
        model.generate(prompt_rows(2, 3), 5, temperature = 0, use_cache = True)
    unwrap(target)
    assert common.same_values(common.param_values(model), before)
    assert [p.grad for p in model.parameters()] == grads
    assert all(p.grad is None for p in model.parameters())


@pytest.mark.parametrize('config', common.CONFIGS, ids = common.CONFIG_IDS)
@pytest.mark.parametrize('case', CASES)
def test_ac08_fit_evaluate_predict_and_generate_afterwards_are_those_of_a_model_that_never_used_the_cache(config, case):
    """AC-08: two models with the same weights; model A runs generate with the cache (also one that raised and one with 0 new tokens), model
    B never does; then both run the same fit (one epoch, no shuffling, same seed), evaluate, predict and a generate (without the cache): the
    parameters after training are equal within 1e-12, the losses and predictions agree within 1e-12, and the generated arrays are equal; a
    second generate with the cache on A equals the one on B."""
    backend_name, mode = config
    B = common.setup(backend_name, mode, 'float64')
    a = common.make_gpt(case, seed = 5)
    b = common.make_gpt(case, seed = 5)
    rows = prompt_rows(2, 3)
    a.generate(rows, 7, temperature = 0, use_cache = True)
    a.generate(rows, 0, temperature = 0, use_cache = True)
    target = common.attention_of(a)[0]
    fail_on_call(target, 3)
    with pytest.raises(RuntimeError):
        a.generate(rows, 7, temperature = 0, use_cache = True)
    unwrap(target)
    assert common.all_off(a)

    x = common.tokens_np(8, ML, V, seed = 40)
    y = common.tokens_np(8, ML, V, seed = 41)
    results = []
    for model in (a, b):
        B.seed(9)
        model.fit(x, y, batch_size = 4, epochs = 1, shuffle_data = False)
        stats = model.evaluate(x, y, batch_size = 4, shuffle_data = False)
        pred = common.to_np(model.predict(x))
        results.append((common.param_values(model), stats, pred, model.generate(rows, 8, temperature = 0)))
    (pa, sa, ya, ga), (pb, sb, yb, gb) = results
    assert sorted(pa) == sorted(pb)
    for name in pa:
        common.assert_close(pa[name], pb[name], 1e-12, name)
    common.assert_close(ya, yb, 1e-12, 'predict')
    assert np.allclose(np.array(sa['valid_loss'], dtype = float), np.array(sb['valid_loss'], dtype = float), rtol = 0, atol = 1e-12)
    assert np.array_equal(ga, gb)
    assert np.array_equal(a.generate(rows, 8, temperature = 0, use_cache = True), b.generate(rows, 8, temperature = 0))
    assert common.all_off(a) and common.all_off(b)


@pytest.mark.parametrize('backend_name', common.BACKENDS)
def test_ac08_a_second_generate_equals_the_first_and_a_fresh_model(backend_name):
    """AC-08: two generate calls with the cache in a row (greedy, then sampled with the same seed) give the same arrays as the same calls on
    a fresh model with the same weights."""
    B = common.setup(backend_name, 'manual', 'float64')
    used  = common.make_gpt('rotary', seed = 5)
    fresh = common.make_gpt('rotary', seed = 5)
    rows = prompt_rows(2, 4)
    first = used.generate(rows, 8, temperature = 0, use_cache = True)
    second = used.generate(rows, 8, temperature = 0, use_cache = True)
    assert np.array_equal(first, second)
    assert np.array_equal(first, fresh.generate(rows, 8, temperature = 0, use_cache = True))
    B.seed(4)
    s1 = used.generate(rows, 8, temperature = 1.0, use_cache = True)
    B.seed(4)
    s2 = fresh.generate(rows, 8, temperature = 1.0, use_cache = True)
    assert np.array_equal(s1, s2)
