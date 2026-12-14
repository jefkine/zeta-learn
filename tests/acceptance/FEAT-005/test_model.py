# -*- coding: utf-8 -*-
"""FEAT-005 AC-12 (the layers in a model, trained on a task that needs attention) and AC-13 (save, load, freezing, modes in that model).

The model (f5common.lm_layers): Embedding(6, 16, input_length = 8), Residual(LayerNormalization, MultiHeadAttention(2, causal = True)),
Residual(LayerNormalization, Dense(32, activation = 'gelu'), Dense(16)), Dense(2); loss 'scce'; adam, learning rate 0.01; float64; every
parameter from a seeded numpy generator keyed by its name. The task: 6 tokens, token 5 is the marked one, sequences of 8, the label at
position t is 1 when the marked token occurred at any position up to t. 256 training sequences (seed 71), 128 evaluation sequences (seed
72), 20 epochs of batches of 32 shuffled with fixed seeds. The accuracy is measured on the evaluation sequences."""

import numpy as np
import pytest

import f5common as common

VARIANTS    = ['mha', 'attn']
LAYER_NAME  = {'mha': 'residual_1/multiheadattention_1', 'attn': 'residual_1/attention_1'}
SUBS        = {'mha': ['query', 'key', 'value', 'output'], 'attn': ['query', 'key', 'value']}


def expected_names(variant):
    att = ['{}/{}/{}'.format(LAYER_NAME[variant], s, w) for s in SUBS[variant] for w in ('weights', 'bias')]
    return sorted(['embedding_1/weights',
                   'residual_1/layernormalization_1/gamma', 'residual_1/layernormalization_1/beta'] + att +
                  ['residual_2/layernormalization_1/gamma', 'residual_2/layernormalization_1/beta',
                   'residual_2/dense_1/weights', 'residual_2/dense_1/bias', 'residual_2/dense_2/weights', 'residual_2/dense_2/bias',
                   'dense_1/weights', 'dense_1/bias'])


# ------------------------------------------------------------------ AC-12

@pytest.mark.parametrize('variant', VARIANTS)
def test_ac12_the_model_compiles_with_unique_parameter_names_of_the_expected_form(variant):
    """AC-12: the model compiles with scce; its parameter names are unique and are exactly embedding_1/weights, the two LayerNormalization gamma / beta pairs, residual_1/<attention class>_1/<query|key|value|output>/<weights|bias>, residual_2/dense_1 and dense_2, dense_1."""
    common.setup('numpy', 'manual', 'float64')
    model = common.lm_model(variant)
    names = [p.name for p in model.parameters()]
    assert len(names) == len(set(names))
    assert sorted(names) == expected_names(variant)
    layer = common.find(model, LAYER_NAME[variant])
    assert type(layer).__name__ == ('MultiHeadAttention' if variant == 'mha' else 'Attention')
    assert model.loss == 'scce'
    assert tuple(model.layers[-1].output_shape) == (common.SEQ, 2)


@pytest.mark.parametrize('variant', VARIANTS)
def test_ac12_the_model_gives_logits_of_shape_n_t_2_and_attention_weights_of_the_batch(variant):
    """AC-12: predict on 5 sequences gives finite logits of shape (5, 8, 2) and the attention layer keeps its weights (5, 8, 8) or (5, 2, 8, 8) with the upper triangle exactly 0."""
    common.setup('numpy', 'manual', 'float64')
    model = common.lm_model(variant)
    x, _ = common.task_data(5, 3)
    out = common.to_np(model.predict(x))
    assert out.shape == (5, common.SEQ, 2) and np.all(np.isfinite(out))
    w = common.to_np(common.find(model, LAYER_NAME[variant]).attention_weights)
    assert w.shape == ((5, 8, 8) if variant == 'attn' else (5, 2, 8, 8))
    assert np.all(w[..., np.triu(np.ones((8, 8), dtype = bool), 1)] == 0.0)


def test_ac12_the_task_is_not_solved_by_any_rule_that_looks_at_one_position():
    """AC-12: the best accuracy of a rule that looks at one position, computed on the evaluation data by the test, is below 0.8 (so a model that reaches 0.9 uses several positions)."""
    x, y = common.task_data(common.EVAL_N, 72)
    assert common.one_position_best(x, y) < 0.8


@pytest.mark.parametrize('variant', VARIANTS)
@pytest.mark.parametrize('backend_name, mode', common.CONFIGS, ids = common.CONFIG_IDS)
def test_ac12_training_lowers_the_loss_and_beats_every_one_position_rule(backend_name, mode, variant):
    """AC-12: in each of the four configurations, after 20 epochs the mean loss of the last epoch is below that of the first, and the accuracy on the evaluation sequences is at least 0.9 and above the best accuracy a one-position rule reaches on the same data (computed by the test); the same holds with Attention in place of MultiHeadAttention."""
    common.need(backend_name)
    common.setup(backend_name, mode, 'float64')
    model = common.lm_model(variant)
    xe, ye = common.task_data(common.EVAL_N, 72)
    before = common.lm_accuracy(model, xe, ye)
    losses = common.train_lm(model)
    assert len(losses) == common.EPOCHS and np.all(np.isfinite(losses))
    assert losses[-1] < losses[0], (losses[0], losses[-1])
    acc  = common.lm_accuracy(model, xe, ye)
    best = common.one_position_best(xe, ye)
    assert acc >= 0.9, (acc, before, losses[0], losses[-1])
    assert acc > best, (acc, best)


# ------------------------------------------------------------------ AC-13: save and load

def read_file(path):
    with np.load(path, allow_pickle = False) as f:
        return {k: np.array(f[k]) for k in f.files}


def trained(backend_name, variant = 'mha', steps = 2, seed = 41):
    common.setup(backend_name, 'manual', 'float64')
    model = common.lm_model(variant, seed = seed)
    x, y  = common.task_data(32, 71)
    for i in range(steps):
        model.train_on_batch(x, y, epoch_num = i + 1, batch_num = i, batch_size = 32)
    return model


@pytest.mark.parametrize('variant', VARIANTS)
def test_ac13_the_file_holds_the_nested_attention_parameters_and_no_attention_weights(tmp_path, variant):
    """AC-13: save_weights writes every parameter by name (the nested <layer>/<sub>/weights and /bias keys included) and nothing that is the attention weights (they are not a buffer)."""
    model  = trained('numpy', variant)
    arrays = read_file(model.save_weights(str(tmp_path / 'w')))
    for name in expected_names(variant):
        assert name in arrays, name
    assert not [k for k in arrays if 'attention_weights' in k]
    assert sorted(k for k in arrays if not k.startswith('__')) == expected_names(variant)


@pytest.mark.parametrize('variant', VARIANTS)
@pytest.mark.parametrize('backend_name', common.BACKENDS)
def test_ac13_load_into_a_fresh_model_gives_identical_predictions(tmp_path, backend_name, variant):
    """AC-13: a fresh model with other weights, after load_weights, gives bit-identical predictions and parameters (same backend); with the optimizer state one more identical training step gives the same parameters within 1e-12."""
    common.need(backend_name)
    saved = trained(backend_name, variant)
    path  = saved.save_weights(str(tmp_path / 'w'), optimizer = True)
    x, y  = common.task_data(16, 5)
    want  = common.to_np(saved.predict(x))
    common.setup(backend_name, 'manual', 'float64')
    fresh = common.lm_model(variant, seed = 99)
    assert not np.array_equal(common.param_values(fresh)['dense_1/weights'], common.param_values(saved)['dense_1/weights'])
    fresh.load_weights(path, optimizer = True)
    assert np.array_equal(common.to_np(fresh.predict(x)), want)
    a, b = common.param_values(saved), common.param_values(fresh)
    assert all(np.array_equal(a[n], b[n]) for n in a)
    for model in (saved, fresh):
        model.train_on_batch(x, y, epoch_num = 3, batch_num = 2, batch_size = 16)
    a, b = common.param_values(saved), common.param_values(fresh)
    for n in a:
        common.assert_close(b[n], a[n], 1e-12, n)


@pytest.mark.parametrize('writer, reader', [('numpy', 'torch'), ('torch', 'numpy')])
def test_ac13_a_file_written_on_one_backend_loads_on_the_other(tmp_path, writer, reader):
    """AC-13: the weights file written on numpy loads on torch and the reverse; predictions agree within 1e-9 (float64), parameters within 1e-12."""
    common.need('torch')
    saved = trained(writer)
    path  = saved.save_weights(str(tmp_path / 'w'))
    x, _  = common.task_data(16, 5)
    want  = common.to_np(saved.predict(x))
    ref   = common.param_values(saved)
    common.setup(reader, 'manual', 'float64')
    fresh = common.lm_model('mha', seed = 99)
    fresh.load_weights(path)
    common.assert_close(fresh.predict(x), want, 1e-9, 'predictions')
    for n, v in common.param_values(fresh).items():
        common.assert_close(v, ref[n], 1e-12, n)


def test_ac13_a_file_with_an_attention_parameter_removed_or_reshaped_raises_and_changes_nothing(tmp_path):
    """AC-13: a file without residual_1/multiheadattention_1/key/weights, or with it of another shape, makes load_weights raise ValueError and leaves every parameter of the target unchanged."""
    saved  = trained('numpy')
    arrays = read_file(saved.save_weights(str(tmp_path / 'w')))
    key    = 'residual_1/multiheadattention_1/key/weights'
    missing = {k: v for k, v in arrays.items() if k != key}
    reshaped = dict(arrays)
    reshaped[key] = np.concatenate([arrays[key], arrays[key][:1]])
    for label, content in (('missing', missing), ('reshaped', reshaped)):
        bad = str(tmp_path / (label + '.npz'))
        np.savez(bad, **content)
        target = trained('numpy', steps = 1, seed = 321)
        before = common.param_values(target)
        with pytest.raises(ValueError):
            target.load_weights(bad)
        after = common.param_values(target)
        assert all(np.array_equal(before[n], after[n]) for n in before), label


# ------------------------------------------------------------------ AC-13: freezing

@pytest.mark.parametrize('variant', VARIANTS)
@pytest.mark.parametrize('backend_name, mode', common.CONFIGS, ids = common.CONFIG_IDS)
def test_ac13_a_frozen_attention_layer_keeps_every_parameter_while_the_rest_trains(backend_name, mode, variant):
    """AC-13: after trainable = False on the attention layer, two training batches leave every parameter of the layer (all its sublayers) bit-identical, and change every other parameter of the model; in each configuration."""
    common.need(backend_name)
    common.setup(backend_name, mode, 'float64')
    model = common.lm_model(variant)
    layer = common.find(model, LAYER_NAME[variant])
    layer.trainable = False
    assert all(not s.trainable for s in layer.iter_layers()) and all(not p.trainable for p in layer.parameters())
    inside = {p.name for p in layer.parameters()}
    assert len(inside) == 2 * len(SUBS[variant])
    before = common.param_values(model)
    x, y = common.task_data(32, 71)
    for i in range(2):
        model.train_on_batch(x, y, epoch_num = i + 1, batch_num = i, batch_size = 32)
    after = common.param_values(model)
    for n in before:
        if n in inside:
            assert np.array_equal(before[n], after[n]), n + ' changed'
        else:
            assert not np.array_equal(before[n], after[n]), n + ' did not change'


# ------------------------------------------------------------------ AC-13: modes

@pytest.mark.parametrize('variant', VARIANTS)
def test_ac13_manual_and_auto_gradients_of_one_batch_agree(variant):
    """AC-13: for one batch of the model, the tape engine's gradients equal the manual engine's within 1e-8 (numpy float64), parameter by parameter, and so does the loss."""
    x, y = common.task_data(32, 71)
    got = {}
    for mode in ('manual', 'auto'):
        common.setup('numpy', mode, 'float64')
        model = common.lm_model(variant)
        got[mode] = common.engine_grads(model, x, y, label_dtype = model.objective.label_dtype)
    assert abs(got['auto'][0] - got['manual'][0]) <= 1e-8
    assert sorted(got['auto'][1]) == sorted(got['manual'][1]) == expected_names(variant)
    for n in got['manual'][1]:
        common.assert_close(got['auto'][1][n], got['manual'][1][n], 1e-8, n)


@pytest.mark.parametrize('mode', ['manual', 'auto'])
@pytest.mark.parametrize('variant', VARIANTS)
def test_ac13_torch_gradients_of_one_batch_equal_numpy(variant, mode):
    """AC-13: for one batch of the model the gradients of torch (manual and auto) equal numpy manual's within 1e-8 (float64)."""
    common.need('torch')
    x, y = common.task_data(32, 71)
    common.setup('numpy', 'manual', 'float64')
    model = common.lm_model(variant)
    want  = common.engine_grads(model, x, y, label_dtype = model.objective.label_dtype)
    common.setup('torch', mode, 'float64')
    model = common.lm_model(variant)
    got   = common.engine_grads(model, x, y, label_dtype = model.objective.label_dtype)
    assert abs(float(got[0]) - float(want[0])) <= 1e-8
    for n in want[1]:
        common.assert_close(got[1][n], want[1][n], 1e-8, n)
