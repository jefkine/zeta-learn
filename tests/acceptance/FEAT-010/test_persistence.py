# -*- coding: utf-8 -*-
"""FEAT-010 AC-08: save_weights / load_weights of a GPT with experts (the format of any Sequential), across backends, and the load failures
between configurations with and without experts. The existing error of load_weights is ValueError (names, shapes and types are checked before
anything is changed: FEAT-007 test_persistence asserts it for other sizes); here it is asserted for the cross-configuration cases."""

import numpy as np
import pytest

import f10common as common

V, ML = 7, 5
SIZES = dict(vocab_size = V, max_length = ML, embedding_dim = 8, num_layers = 2, num_heads = 2)


def model_of(experts = 3, top_k = 2, seed = 7, **extra):
    model = common.gpt_class()(**dict(SIZES, num_experts = experts, expert_top_k = top_k, **extra))
    common.seed_random(model, seed, 0.8)
    return model


def trained(backend_name, experts = 3, top_k = 2, steps = 2, seed = 7, **extra):
    common.setup(backend_name, 'manual', 'float64')
    model = model_of(experts, top_k, seed, **extra)
    model.compile(optimizer = common.optimizer())
    x, y = common.tokens_np(8, ML, V, seed = 4), common.tokens_np(8, ML, V, seed = 5)
    for i in range(steps):
        model.train_on_batch(x, y, epoch_num = i + 1, batch_num = i, batch_size = 8)
    return model


def read_file(path):
    with np.load(path, allow_pickle = False) as f:
        return {k: np.array(f[k]) for k in f.files}


@pytest.mark.parametrize('positional, normalization', [('learned', 'layer'), ('sinusoidal', 'rms')])
def test_ac08_the_file_has_the_format_of_any_sequential_and_the_parameter_names(tmp_path, positional, normalization):
    """AC-08: save_weights of a model with experts writes one .npz that holds every parameter by name (gates and experts included) and the format
    key of Sequential and nothing else: no gate_weights, no attention weights."""
    model = trained('numpy', positional = positional, normalization = normalization)
    model.forward(common.tokens_np(2, ML, V))
    path = model.save_weights(str(tmp_path / 'w'))
    assert path.endswith('.npz')
    arrays = read_file(path)
    assert sorted(k for k in arrays if not k.startswith('__')) == common.expected_names(2, 3, positional, normalization)
    assert [k for k in arrays if k.startswith('__')] == ['__ztlearn__/format']


@pytest.mark.parametrize('top_k', [None, 2], ids = ['topNone', 'top2'])
@pytest.mark.parametrize('with_optimizer', [False, True], ids = ['weights-only', 'with-optimizer'])
@pytest.mark.parametrize('backend_name', common.BACKENDS)
def test_ac08_load_into_a_fresh_model_gives_identical_logits_and_generation(tmp_path, backend_name, with_optimizer, top_k):
    """AC-08: a model with experts saved with save_weights (without and with the optimizer state) and loaded into a fresh model of the same
    configuration (other weights) has bit-identical parameters, logits and greedy generation on the same backend (the window slides); for the
    file with optimizer state, one more identical training step then gives the same parameters within 1e-12 (the optimizer state was restored)."""
    saved = trained(backend_name, top_k = top_k)
    path  = saved.save_weights(str(tmp_path / 'w'), optimizer = with_optimizer)
    x     = common.tokens_np(4, ML, V, seed = 9)
    want  = common.to_np(saved.predict(x))
    gen_want = saved.generate(x[:, :2], ML + 3, temperature = 0)
    common.setup(backend_name, 'manual', 'float64')
    fresh = model_of(3, top_k, seed = 99)
    fresh.compile(optimizer = common.optimizer())
    assert not np.array_equal(common.param_values(fresh)['dense_1/weights'], common.param_values(saved)['dense_1/weights'])
    fresh.load_weights(path, optimizer = with_optimizer)
    a, b = common.param_values(saved), common.param_values(fresh)
    assert sorted(a) == sorted(b) and all(np.array_equal(a[n], b[n]) for n in a)
    assert np.array_equal(common.to_np(fresh.predict(x)), want)
    assert np.array_equal(fresh.generate(x[:, :2], ML + 3, temperature = 0), gen_want)
    if with_optimizer:
        xs, ys = common.tokens_np(8, ML, V, seed = 4), common.tokens_np(8, ML, V, seed = 5)
        for model in (saved, fresh):
            model.train_on_batch(xs, ys, epoch_num = 3, batch_num = 2, batch_size = 8)
        a, b = common.param_values(saved), common.param_values(fresh)
        for n in a:
            common.assert_close(b[n], a[n], 1e-12, n)


@pytest.mark.parametrize('writer, reader', [('numpy', 'torch'), ('torch', 'numpy')])
def test_ac08_a_file_written_on_one_backend_loads_on_the_other(tmp_path, writer, reader):
    """AC-08: the file of a model with experts written on numpy loads on torch and the reverse; the logits agree within 1e-9 (float64), the
    parameters within 1e-12, and greedy generation gives the same tokens."""
    common.need('torch')
    saved = trained(writer)
    path  = saved.save_weights(str(tmp_path / 'w'))
    x     = common.tokens_np(4, ML, V, seed = 9)
    want  = common.to_np(saved.predict(x))
    gen_want = saved.generate(x[:, :2], ML + 3, temperature = 0)
    ref   = common.param_values(saved)
    common.setup(reader, 'manual', 'float64')
    fresh = model_of(3, 2, seed = 99)
    fresh.load_weights(path)
    common.assert_close(fresh.predict(x), want, 1e-9, 'logits')
    for n, v in common.param_values(fresh).items():
        common.assert_close(v, ref[n], 1e-12, n)
    assert np.array_equal(fresh.generate(x[:, :2], ML + 3, temperature = 0), gen_want)


def test_ac08_a_file_of_a_hand_assembled_sequential_loads_into_a_gpt_with_experts_and_the_reverse(tmp_path):
    """AC-08 / section 4: the weight file of a Sequential assembled by hand from the layers of section 4 loads into a GPT with experts of the
    same sizes (identical logits), and a GPT's file loads into the hand-assembled Sequential."""
    common.setup('numpy', 'manual', 'float64')
    args  = dict(SIZES)
    ref   = common.by_hand(num_experts = 3, expert_top_k = 2, **args)
    common.seed_random(ref, 3, 0.8)
    x     = common.tokens_np(3, ML, V, seed = 2)
    model = common.gpt_class()(num_experts = 3, expert_top_k = 2, **args)
    model.load_weights(ref.save_weights(str(tmp_path / 'ref')))
    assert np.array_equal(common.to_np(model.forward(x)), common.to_np(ref.forward(x)))
    common.seed_random(model, 4, 0.8)
    other = common.by_hand(num_experts = 3, expert_top_k = 2, **args)
    other.load_weights(model.save_weights(str(tmp_path / 'gpt')))
    assert np.array_equal(common.to_np(other.forward(x)), common.to_np(model.forward(x)))


# ------------------------------------------------------------------ files of other configurations

def assert_refused_and_unchanged(target, path, optimizer = False):
    before = common.param_values(target)
    with pytest.raises(ValueError):
        target.load_weights(path)
    after = common.param_values(target)
    assert sorted(before) == sorted(after) and all(np.array_equal(before[n], after[n]) for n in before)


@pytest.mark.parametrize('backend_name', common.BACKENDS)
def test_ac08_a_file_without_experts_does_not_load_into_a_model_with_experts(tmp_path, backend_name):
    """AC-08 / section 8: the weight file of a plain GPT (same sizes) does not load into a GPT with experts: load_weights raises ValueError
    (the existing error: the file has no value for the gate and expert parameters) and every parameter of the target is unchanged."""
    common.setup(backend_name, 'manual', 'float64')
    plain = common.gpt_class()(**SIZES)
    common.seed_random(plain, 3, 0.8)
    path  = plain.save_weights(str(tmp_path / 'plain'))
    for experts, top_k in ((3, 2), (1, None)):
        target = model_of(experts, top_k, seed = 5)
        assert_refused_and_unchanged(target, path)


@pytest.mark.parametrize('backend_name', common.BACKENDS)
def test_ac08_a_file_with_experts_does_not_load_into_a_model_without_experts(tmp_path, backend_name):
    """AC-08 / section 8: the weight file of a GPT with experts does not load into a plain GPT of the same sizes: ValueError (the file has
    parameters that the model does not have), and every parameter of the target is unchanged."""
    common.setup(backend_name, 'manual', 'float64')
    path   = model_of(3, 2, seed = 3).save_weights(str(tmp_path / 'experts'))
    target = common.gpt_class()(**SIZES)
    common.seed_random(target, 5, 0.8)
    assert_refused_and_unchanged(target, path)


@pytest.mark.parametrize('saved_experts, target_experts', [(3, 4), (4, 3), (2, 1), (1, 2)])
def test_ac08_a_file_with_another_number_of_experts_does_not_load(tmp_path, saved_experts, target_experts):
    """AC-08 / section 8: a file written with num_experts = E does not load into a model with another number of experts: ValueError and the
    target is unchanged."""
    common.setup('numpy', 'manual', 'float64')
    path   = model_of(saved_experts, None, seed = 3).save_weights(str(tmp_path / 'e'))
    target = model_of(target_experts, None, seed = 5)
    assert_refused_and_unchanged(target, path)


def test_ac08_a_refused_load_with_the_optimizer_state_also_leaves_the_target_alone(tmp_path):
    """AC-08: the same refusal with optimizer = True (a compiled target, a file with optimizer state): ValueError, parameters unchanged."""
    saved  = trained('numpy', experts = 3)
    path   = saved.save_weights(str(tmp_path / 'e'), optimizer = True)
    common.setup('numpy', 'manual', 'float64')
    target = common.gpt_class()(**SIZES)
    target.compile(optimizer = common.optimizer())
    common.seed_random(target, 5, 0.8)
    before = common.param_values(target)
    with pytest.raises(ValueError):
        target.load_weights(path, optimizer = True)
    after = common.param_values(target)
    assert all(np.array_equal(before[n], after[n]) for n in before)


def test_ac08_a_file_of_another_expert_size_does_not_load(tmp_path):
    """AC-08: a file written with units = 8 does not load into a model of the same experts with units = 16 (the shapes of the experts
    differ): ValueError and the target is unchanged."""
    common.setup('numpy', 'manual', 'float64')
    path   = model_of(3, 2, seed = 3, units = 8).save_weights(str(tmp_path / 'u'))
    target = model_of(3, 2, seed = 5, units = 16)
    assert_refused_and_unchanged(target, path)
