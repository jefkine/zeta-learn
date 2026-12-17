# -*- coding: utf-8 -*-
"""FEAT-011 AC-11: save_weights / load_weights of a tied GPT (the format of any Sequential), across backends, the continuation of training
from a file with the optimizer state, the absence of any array for the TiedDense layer, and the load failures between tied and untied models
(the existing load_weights error: ValueError, raised before anything is changed)."""

import numpy as np
import pytest

import f11common as common

V, ML = 7, 5
SIZES = dict(vocab_size = V, max_length = ML, embedding_dim = 8, num_layers = 2, num_heads = 2)


def model_of(tie = True, seed = 7, **extra):
    model = common.gpt_class()(**dict(SIZES, tie_weights = tie, **extra))
    common.seed_random(model, seed, 0.8)
    return model


def trained(backend_name, tie = True, steps = 2, seed = 7, **extra):
    common.setup(backend_name, 'manual', 'float64')
    model = model_of(tie, seed, **extra)
    model.compile(optimizer = common.optimizer())
    x, y = common.tokens_np(8, ML, V, seed = 4), common.tokens_np(8, ML, V, seed = 5)
    for i in range(steps):
        model.train_on_batch(x, y, epoch_num = i + 1, batch_num = i, batch_size = 8)
    return model


def read_file(path):
    with np.load(path, allow_pickle = False) as f:
        return {k: np.array(f[k]) for k in f.files}


@pytest.mark.parametrize('positional, normalization, experts', [('learned', 'layer', None), ('sinusoidal', 'rms', 2)])
def test_ac11_the_file_holds_every_parameter_by_name_and_no_array_for_the_tied_layer(tmp_path, positional, normalization, experts):
    """AC-11: save_weights of a tied model writes one .npz that holds every parameter by name and the format key of Sequential and nothing
    else: the names are those of a tied GPT (no dense_1), no key starts with the name of the TiedDense layer or mentions it, and the array of
    the shared matrix is the embedding's (shape (7, 8))."""
    model = trained('numpy', positional = positional, normalization = normalization, num_experts = experts)
    path  = model.save_weights(str(tmp_path / 'w'))
    assert path.endswith('.npz')
    arrays = read_file(path)
    assert sorted(k for k in arrays if not k.startswith('__')) == common.expected_names(2, experts, positional, normalization, tie = True)
    assert [k for k in arrays if k.startswith('__')] == ['__ztlearn__/format']
    assert not any('tieddense' in k.lower() for k in arrays)
    assert arrays['embedding_1/weights'].shape == (V, 8)
    assert np.array_equal(arrays['embedding_1/weights'], common.param_values(model)['embedding_1/weights'])


def test_ac11_saving_with_the_optimizer_state_adds_no_array_for_the_tied_layer(tmp_path):
    """AC-11: with optimizer = True the file also holds the optimizer's state, only for the parameters of the model (by name): no key of the
    state mentions the TiedDense layer or a dense_1 parameter."""
    model  = trained('numpy')
    arrays = read_file(model.save_weights(str(tmp_path / 'w'), optimizer = True))
    state  = [k for k in arrays if k.startswith('__optimizer__/')]
    assert state and not any('tieddense' in k.lower() or 'dense_1' in k for k in arrays)
    assert any(k.startswith('__optimizer__/embedding_1/weights/') for k in state)


@pytest.mark.parametrize('experts', [None, 2], ids = ['plain', 'experts'])
@pytest.mark.parametrize('with_optimizer', [False, True], ids = ['weights-only', 'with-optimizer'])
@pytest.mark.parametrize('backend_name', common.BACKENDS)
def test_ac11_load_into_a_fresh_model_gives_identical_logits_and_continues_training_identically(tmp_path, backend_name, with_optimizer, experts):
    """AC-11: a tied model saved with save_weights (without and with the optimizer state) and loaded into a fresh tied model of the same
    configuration (other weights) has bit-identical parameters, logits and greedy generation on the same backend (the window slides); for the
    file with optimizer state, one more identical training step then gives the same parameters within 1e-12 (the optimizer state was restored)."""
    saved = trained(backend_name, num_experts = experts)
    path  = saved.save_weights(str(tmp_path / 'w'), optimizer = with_optimizer)
    x     = common.tokens_np(4, ML, V, seed = 9)
    want  = common.to_np(saved.predict(x))
    gen_want = saved.generate(x[:, :2], ML + 3, temperature = 0)
    common.setup(backend_name, 'manual', 'float64')
    fresh = model_of(True, seed = 99, num_experts = experts)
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


@pytest.mark.parametrize('backend_name', common.BACKENDS)
def test_ac11_loading_after_a_forward_pass_uses_the_loaded_matrix_in_the_output_too(tmp_path, backend_name):
    """AC-11 / section 4: a tied model that already ran a forward pass and then loads a file gives the logits of the file's model: the output
    side reads the loaded embedding matrix, not a copy taken earlier."""
    saved = trained(backend_name)
    path  = saved.save_weights(str(tmp_path / 'w'))
    x     = common.tokens_np(4, ML, V, seed = 9)
    want  = common.to_np(saved.predict(x))
    common.setup(backend_name, 'manual', 'float64')
    other = model_of(True, seed = 50)
    before = common.to_np(other.forward(x))
    other.load_weights(path)
    after  = common.to_np(other.forward(x))
    assert not np.allclose(before, want, atol = 1e-6)
    assert np.array_equal(after, want)


@pytest.mark.parametrize('writer, reader', [('numpy', 'torch'), ('torch', 'numpy')])
def test_ac11_a_file_written_on_one_backend_loads_on_the_other(tmp_path, writer, reader):
    """AC-11: the file of a tied model written on numpy loads on torch and the reverse; the logits agree within 1e-9 (float64), the
    parameters within 1e-12, and greedy generation gives the same tokens."""
    common.need('torch')
    saved = trained(writer)
    path  = saved.save_weights(str(tmp_path / 'w'))
    x     = common.tokens_np(4, ML, V, seed = 9)
    want  = common.to_np(saved.predict(x))
    gen_want = saved.generate(x[:, :2], ML + 3, temperature = 0)
    ref   = common.param_values(saved)
    common.setup(reader, 'manual', 'float64')
    fresh = model_of(True, seed = 99)
    fresh.load_weights(path)
    common.assert_close(fresh.predict(x), want, 1e-9, 'logits')
    for n, v in common.param_values(fresh).items():
        common.assert_close(v, ref[n], 1e-12, n)
    assert np.array_equal(fresh.generate(x[:, :2], ML + 3, temperature = 0), gen_want)


def test_ac11_a_file_of_a_hand_assembled_sequential_loads_into_a_tied_gpt_and_the_reverse(tmp_path):
    """AC-11 / section 4: the weight file of a Sequential assembled by hand from the layers of section 4 with TiedDense on the Embedding loads
    into a tied GPT of the same sizes (identical logits), and a tied GPT's file loads into the hand-assembled Sequential."""
    common.setup('numpy', 'manual', 'float64')
    args  = dict(SIZES)
    ref   = common.by_hand(**args)
    common.seed_random(ref, 3, 0.8)
    x     = common.tokens_np(3, ML, V, seed = 2)
    model = common.gpt_class()(tie_weights = True, **args)
    model.load_weights(ref.save_weights(str(tmp_path / 'ref')))
    assert np.array_equal(common.to_np(model.forward(x)), common.to_np(ref.forward(x)))
    common.seed_random(model, 4, 0.8)
    other = common.by_hand(**args)
    other.load_weights(model.save_weights(str(tmp_path / 'gpt')))
    assert np.array_equal(common.to_np(other.forward(x)), common.to_np(model.forward(x)))


# ------------------------------------------------------------------ tied against untied files

def assert_refused_and_unchanged(target, path):
    before = common.param_values(target)
    with pytest.raises(ValueError):
        target.load_weights(path)
    assert common.same_values(before, common.param_values(target))


@pytest.mark.parametrize('experts', [None, 2], ids = ['plain', 'experts'])
@pytest.mark.parametrize('backend_name', common.BACKENDS)
def test_ac11_an_untied_file_does_not_load_into_a_tied_model_and_the_reverse(tmp_path, backend_name, experts):
    """AC-11 / section 4: the weight file of an untied GPT (same sizes) does not load into a tied GPT (the file has parameters that the
    model does not have: dense_1/weights, dense_1/bias) and the file of a tied GPT does not load into an untied one (the file has no value for
    dense_1/weights): ValueError both ways, and every parameter of the target is unchanged."""
    common.setup(backend_name, 'manual', 'float64')
    untied = model_of(False, seed = 3, num_experts = experts)
    tied   = model_of(True, seed = 4, num_experts = experts)
    untied_file = untied.save_weights(str(tmp_path / 'untied'))
    tied_file   = tied.save_weights(str(tmp_path / 'tied'))
    assert_refused_and_unchanged(model_of(True, seed = 5, num_experts = experts), untied_file)
    assert_refused_and_unchanged(model_of(False, seed = 5, num_experts = experts), tied_file)


def test_ac11_a_refused_load_with_the_optimizer_state_also_leaves_the_target_alone(tmp_path):
    """AC-11: the same refusals with optimizer = True (a compiled target, a file with optimizer state), tied into untied and untied into tied:
    ValueError, parameters unchanged."""
    tied   = trained('numpy', tie = True)
    tied_file = tied.save_weights(str(tmp_path / 't'), optimizer = True)
    untied = trained('numpy', tie = False)
    untied_file = untied.save_weights(str(tmp_path / 'u'), optimizer = True)
    common.setup('numpy', 'manual', 'float64')
    for tie, path in ((False, tied_file), (True, untied_file)):
        target = model_of(tie, seed = 5)
        target.compile(optimizer = common.optimizer())
        before = common.param_values(target)
        with pytest.raises(ValueError):
            target.load_weights(path, optimizer = True)
        assert common.same_values(before, common.param_values(target))


def test_ac11_the_checks_do_not_depend_on_the_order_of_the_files(tmp_path):
    """AC-11: both refusals hold again after a successful load of each kind into its own kind (the failed loads leave no state behind): the
    tied model loads a tied file, then refuses an untied file, then loads the tied file again."""
    common.setup('numpy', 'manual', 'float64')
    tied_file   = model_of(True, seed = 3).save_weights(str(tmp_path / 't'))
    untied_file = model_of(False, seed = 4).save_weights(str(tmp_path / 'u'))
    target = model_of(True, seed = 5)
    target.load_weights(tied_file)
    assert_refused_and_unchanged(target, untied_file)
    target.load_weights(tied_file)
    x = common.tokens_np(3, ML, V, seed = 2)
    ref = model_of(True, seed = 3)
    assert np.array_equal(common.to_np(target.forward(x)), common.to_np(ref.forward(x)))
