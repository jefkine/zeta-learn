# -*- coding: utf-8 -*-
"""FEAT-012 AC-10: save_weights / load_weights of a rotary GPT (the format of any Sequential), across backends, the continuation of training
from a file with the optimizer state, and the load failures between rotary and 'learned' models (the existing load_weights error: ValueError,
raised before anything is changed). A 'sinusoidal' file has the same names and shapes as a rotary model's, so it loads (as any file with matching
names and shapes does)."""

import numpy as np
import pytest

import f12common as common

V, ML = 7, 5
SIZES = dict(vocab_size = V, max_length = ML, embedding_dim = 8, num_layers = 2, num_heads = 2)


def model_of(positional = 'rotary', seed = 7, **extra):
    model = common.gpt_class()(**dict(SIZES, positional = positional, **extra))
    common.seed_random(model, seed, 0.8)
    return model


def trained(backend_name, positional = 'rotary', steps = 2, seed = 7, **extra):
    common.setup(backend_name, 'manual', 'float64')
    model = model_of(positional, seed, **extra)
    model.compile(optimizer = common.optimizer())
    x, y = common.tokens_np(8, ML, V, seed = 4), common.tokens_np(8, ML, V, seed = 5)
    for i in range(steps):
        model.train_on_batch(x, y, epoch_num = i + 1, batch_num = i, batch_size = 8)
    return model


def read_file(path):
    with np.load(path, allow_pickle = False) as f:
        return {k: np.array(f[k]) for k in f.files}


@pytest.mark.parametrize('normalization, experts, tie', [('layer', None, False), ('rms', 2, True)])
def test_ac10_the_file_holds_every_parameter_by_name_and_no_positional_array(tmp_path, normalization, experts, tie):
    """AC-10: save_weights of a rotary model writes one .npz that holds every parameter by name and the format key of Sequential and nothing
    else: the names are those of f12common.expected_names for 'rotary' (no positionalembedding)."""
    model = trained('numpy', normalization = normalization, num_experts = experts, tie_weights = tie)
    path  = model.save_weights(str(tmp_path / 'w'))
    assert path.endswith('.npz')
    arrays = read_file(path)
    assert sorted(k for k in arrays if not k.startswith('__')) == common.expected_names(2, experts, 'rotary', normalization, tie = tie)
    assert [k for k in arrays if k.startswith('__')] == ['__ztlearn__/format']
    assert not any('positional' in k for k in arrays)


def test_ac10_saving_with_the_optimizer_state_holds_state_for_the_parameters_only(tmp_path):
    """AC-10: with optimizer = True the file also holds the optimizer's state by parameter name; no key mentions a positional layer."""
    model  = trained('numpy')
    arrays = read_file(model.save_weights(str(tmp_path / 'w'), optimizer = True))
    state  = [k for k in arrays if k.startswith('__optimizer__/')]
    assert state and not any('positional' in k for k in arrays)
    assert any(k.startswith('__optimizer__/transformerblock_1/attention/query/weights/') for k in state)


@pytest.mark.parametrize('experts', [None, 2], ids = ['plain', 'experts'])
@pytest.mark.parametrize('with_optimizer', [False, True], ids = ['weights-only', 'with-optimizer'])
@pytest.mark.parametrize('backend_name', common.BACKENDS)
def test_ac10_load_into_a_fresh_model_gives_identical_logits_and_continues_training_identically(tmp_path, backend_name, with_optimizer, experts):
    """AC-10: a rotary model saved (without and with the optimizer state) and loaded into a fresh rotary model of the same configuration
    (other weights) has bit-identical parameters, logits and greedy generation on the same backend (the window slides); for the file with
    optimizer state one more identical training step then gives the same parameters within 1e-12."""
    saved = trained(backend_name, num_experts = experts)
    path  = saved.save_weights(str(tmp_path / 'w'), optimizer = with_optimizer)
    x     = common.tokens_np(4, ML, V, seed = 9)
    want  = common.to_np(saved.predict(x))
    gen_want = saved.generate(x[:, :2], ML + 3, temperature = 0)
    common.setup(backend_name, 'manual', 'float64')
    fresh = model_of(seed = 99, num_experts = experts)
    fresh.compile(optimizer = common.optimizer())
    assert not np.array_equal(common.param_values(fresh)['embedding_1/weights'], common.param_values(saved)['embedding_1/weights'])
    fresh.load_weights(path, optimizer = with_optimizer)
    assert common.same_values(common.param_values(saved), common.param_values(fresh))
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
def test_ac10_a_file_written_on_one_backend_loads_on_the_other(tmp_path, writer, reader):
    """AC-10: the file of a rotary model written on numpy loads on torch and the reverse; the logits agree within 1e-9 (float64), the
    parameters within 1e-12, and greedy generation gives the same tokens."""
    common.need('torch')
    saved = trained(writer)
    path  = saved.save_weights(str(tmp_path / 'w'))
    x     = common.tokens_np(4, ML, V, seed = 9)
    want  = common.to_np(saved.predict(x))
    gen_want = saved.generate(x[:, :2], ML + 3, temperature = 0)
    ref   = common.param_values(saved)
    common.setup(reader, 'manual', 'float64')
    fresh = model_of(seed = 99)
    fresh.load_weights(path)
    common.assert_close(fresh.predict(x), want, 1e-9, 'logits')
    for n, v in common.param_values(fresh).items():
        common.assert_close(v, ref[n], 1e-12, n)
    assert np.array_equal(fresh.generate(x[:, :2], ML + 3, temperature = 0), gen_want)


def test_ac10_a_file_of_a_hand_assembled_sequential_loads_into_a_rotary_gpt_and_the_reverse(tmp_path):
    """AC-10: the weight file of a Sequential assembled by hand from the layers of section 4 (rotary blocks, no positional layer) loads into
    a rotary GPT of the same sizes (identical logits), and a rotary GPT's file loads into the hand-assembled Sequential."""
    common.setup('numpy', 'manual', 'float64')
    ref = common.by_hand(positional = 'rotary', **SIZES)
    common.seed_random(ref, 3, 0.8)
    x     = common.tokens_np(3, ML, V, seed = 2)
    model = common.gpt_class()(positional = 'rotary', **SIZES)
    model.load_weights(ref.save_weights(str(tmp_path / 'ref')))
    assert np.array_equal(common.to_np(model.forward(x)), common.to_np(ref.forward(x)))
    common.seed_random(model, 4, 0.8)
    other = common.by_hand(positional = 'rotary', **SIZES)
    other.load_weights(model.save_weights(str(tmp_path / 'gpt')))
    assert np.array_equal(common.to_np(other.forward(x)), common.to_np(model.forward(x)))


def assert_refused_and_unchanged(target, path, **kwargs):
    before = common.param_values(target)
    with pytest.raises(ValueError):
        target.load_weights(path, **kwargs)
    assert common.same_values(before, common.param_values(target))


@pytest.mark.parametrize('experts', [None, 2], ids = ['plain', 'experts'])
@pytest.mark.parametrize('backend_name', common.BACKENDS)
def test_ac10_a_learned_file_does_not_load_into_a_rotary_model_and_the_reverse(tmp_path, backend_name, experts):
    """AC-10 / section 8: the weight file of a 'learned' GPT (same sizes) does not load into a rotary one (the file has a parameter that the
    model does not have: positionalembedding_1/weights) and the file of a rotary GPT does not load into a 'learned' one (the file has no
    value for it): ValueError both ways, and every parameter of the target is unchanged."""
    common.setup(backend_name, 'manual', 'float64')
    learned = model_of('learned', seed = 3, num_experts = experts)
    rotary  = model_of('rotary', seed = 4, num_experts = experts)
    learned_file = learned.save_weights(str(tmp_path / 'learned'))
    rotary_file  = rotary.save_weights(str(tmp_path / 'rotary'))
    assert_refused_and_unchanged(model_of('rotary', seed = 5, num_experts = experts), learned_file)
    assert_refused_and_unchanged(model_of('learned', seed = 5, num_experts = experts), rotary_file)


def test_ac10_a_refused_load_with_the_optimizer_state_also_leaves_the_target_alone(tmp_path):
    """AC-10: the same refusals with optimizer = True (a compiled target, a file with optimizer state), both ways: ValueError, parameters
    unchanged."""
    rotary_file  = trained('numpy', 'rotary').save_weights(str(tmp_path / 'r'), optimizer = True)
    learned_file = trained('numpy', 'learned').save_weights(str(tmp_path / 'l'), optimizer = True)
    common.setup('numpy', 'manual', 'float64')
    for positional, path in (('learned', rotary_file), ('rotary', learned_file)):
        target = model_of(positional, seed = 5)
        target.compile(optimizer = common.optimizer())
        assert_refused_and_unchanged(target, path, optimizer = True)


@pytest.mark.parametrize('backend_name', common.BACKENDS)
def test_ac10_a_sinusoidal_file_loads_into_a_rotary_model_and_the_reverse(tmp_path, backend_name):
    """AC-10 / section 8: 'sinusoidal' and 'rotary' models have the same parameter names and shapes, so the file of one loads into the
    other: the parameters become equal and the rotary model then gives the logits of a rotary model that holds those values (the
    hand-assembled one), and not those of the sinusoidal model that wrote the file."""
    common.setup(backend_name, 'manual', 'float64')
    sinus = model_of('sinusoidal', seed = 3)
    rot   = model_of('rotary', seed = 5)
    x     = common.tokens_np(3, ML, V, seed = 2)
    rot.load_weights(sinus.save_weights(str(tmp_path / 's')))
    assert common.same_values(common.param_values(rot), common.param_values(sinus))
    ref = common.by_hand(positional = 'rotary', **SIZES)
    common.seed_random(ref, 3, 0.8)
    assert np.array_equal(common.to_np(rot.forward(x)), common.to_np(ref.forward(x)))
    assert np.abs(common.to_np(rot.forward(x)) - common.to_np(sinus.forward(x))).max() > 1e-3
    back = model_of('sinusoidal', seed = 9)
    back.load_weights(rot.save_weights(str(tmp_path / 'r')))
    assert common.same_values(common.param_values(back), common.param_values(sinus))


def test_ac10_the_checks_do_not_depend_on_the_order_of_the_files(tmp_path):
    """AC-10: the rotary model loads a rotary file, then refuses a learned file, then loads the rotary file again (the failed load leaves no
    state behind)."""
    common.setup('numpy', 'manual', 'float64')
    rotary_file  = model_of('rotary', seed = 3).save_weights(str(tmp_path / 'r'))
    learned_file = model_of('learned', seed = 4).save_weights(str(tmp_path / 'l'))
    target = model_of('rotary', seed = 5)
    target.load_weights(rotary_file)
    assert_refused_and_unchanged(target, learned_file)
    target.load_weights(rotary_file)
    x = common.tokens_np(3, ML, V, seed = 2)
    assert np.array_equal(common.to_np(target.forward(x)), common.to_np(model_of('rotary', seed = 3).forward(x)))
