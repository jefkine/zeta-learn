# -*- coding: utf-8 -*-
"""FEAT-006 AC-12 (the layers in a model, trained on a task that needs positions) and AC-13 (save, load, freezing, modes in that model).

The model (f6common.lm_layers): Embedding(VOCAB, EMB, input_length = SEQ), a positional layer (PositionalEmbedding or PositionalEncoding),
BLOCKS x TransformerBlock(HEADS), Dense(VOCAB); loss 'scce'; adam; float64; every parameter from a seeded numpy generator keyed by its name.
The task: output the input sequence reversed (label at position t is the token at position SEQ - 1 - t); the blocks are not causal. The
settings (sizes, learning rate, epochs, seeds, thresholds) are the named constants at the top of f6common.py."""

import numpy as np
import pytest

import f6common as common

POSITIONS = ['pemb', 'penc']
POS_NAME  = {'pemb': 'positionalembedding_1', 'penc': 'positionalencoding_1'}
BLOCK_PARTS = ['norm_1/gamma', 'norm_1/beta', 'attention/query/weights', 'attention/query/bias', 'attention/key/weights',
               'attention/key/bias', 'attention/value/weights', 'attention/value/bias', 'attention/output/weights',
               'attention/output/bias', 'norm_2/gamma', 'norm_2/beta', 'feed_forward/hidden/weights', 'feed_forward/hidden/bias',
               'feed_forward/output/weights', 'feed_forward/output/bias']


def expected_names(position, blocks = common.BLOCKS):
    names = ['embedding_1/weights']
    if position == 'pemb':
        names.append('positionalembedding_1/weights')
    for b in range(1, blocks + 1):
        names += ['transformerblock_{}/{}'.format(b, part) for part in BLOCK_PARTS]
    return sorted(names + ['dense_1/weights', 'dense_1/bias'])


# ------------------------------------------------------------------ AC-12

@pytest.mark.parametrize('position', POSITIONS)
def test_ac12_the_model_compiles_with_unique_parameter_names_of_the_expected_form(position):
    """AC-12: Embedding, a positional layer, two TransformerBlock(2) and Dense(classes) compile with scce; the parameter names are unique and are exactly embedding_1/weights, positionalembedding_1/weights (none for the sinusoidal layer), transformerblock_<1|2>/<the 16 sublayer parameters>, dense_1/weights and dense_1/bias."""
    common.setup('numpy', 'manual', 'float64')
    model = common.lm_model(position)
    names = [p.name for p in model.parameters()]
    assert len(names) == len(set(names))
    assert sorted(names) == expected_names(position)
    assert model.loss == 'scce'
    assert tuple(model.layers[-1].output_shape) == (common.SEQ, common.VOCAB)
    assert [l.name for l in model.layers] == ['embedding_1', POS_NAME[position], 'transformerblock_1', 'transformerblock_2', 'dense_1']


@pytest.mark.parametrize('position', POSITIONS)
def test_ac12_the_model_gives_logits_of_the_shape_n_t_classes_and_the_blocks_keep_attention_weights(position):
    """AC-12: predict on 5 sequences gives finite logits of shape (5, SEQ, VOCAB) and each block keeps attention_weights of shape (5, 2, SEQ, SEQ)."""
    common.setup('numpy', 'manual', 'float64')
    model = common.lm_model(position)
    x, _ = common.reverse_data(5, 3)
    out = common.to_np(model.predict(x))
    assert out.shape == (5, common.SEQ, common.VOCAB) and np.all(np.isfinite(out))
    for name in ('transformerblock_1', 'transformerblock_2'):
        assert common.to_np(common.find(model, name).attention_weights).shape == (5, common.HEADS, common.SEQ, common.SEQ)


def test_ac12_the_task_needs_positions_a_model_without_them_does_not_reach_the_threshold():
    """AC-12 (control, numpy manual): the same model with no positional layer, trained with the same data, epochs and seeds, stays below CONTROL_ACCURACY_MAX on the held-out sequences (a block without positions is permutation-equivariant, so it cannot tell the position of a token), and its accuracy is below ACCURACY_MIN."""
    common.setup('numpy', 'manual', 'float64')
    model = common.lm_model(None)
    xe, ye = common.reverse_data(common.EVAL_N, common.EVAL_SEED)
    common.train_lm(model)
    acc = common.lm_accuracy(model, xe, ye)
    assert acc < common.CONTROL_ACCURACY_MAX and acc < common.ACCURACY_MIN, acc


@pytest.mark.parametrize('position', POSITIONS)
@pytest.mark.parametrize('backend_name, mode', common.CONFIGS, ids = common.CONFIG_IDS)
def test_ac12_training_lowers_the_loss_and_reaches_the_held_out_accuracy(backend_name, mode, position):
    """AC-12: in each of the four configurations, after EPOCHS epochs of reversing sequences the mean loss of the last epoch is below that of the first, and the accuracy on held-out sequences (drawn with another seed than the training sequences) is at least ACCURACY_MIN (0.9), with PositionalEmbedding and with PositionalEncoding."""
    common.need(backend_name)
    common.setup(backend_name, mode, 'float64')
    model = common.lm_model(position)
    xe, ye = common.reverse_data(common.EVAL_N, common.EVAL_SEED)
    before = common.lm_accuracy(model, xe, ye)
    losses = common.train_lm(model)
    assert len(losses) == common.EPOCHS and np.all(np.isfinite(losses))
    assert losses[-1] < losses[0], (losses[0], losses[-1])
    acc = common.lm_accuracy(model, xe, ye)
    assert acc >= common.ACCURACY_MIN, (acc, before, losses[0], losses[-1])


# ------------------------------------------------------------------ AC-13: save and load

def read_file(path):
    with np.load(path, allow_pickle = False) as f:
        return {k: np.array(f[k]) for k in f.files}


def trained(backend_name, position = 'pemb', steps = 2, seed = common.MODEL_SEED, dropout = 0.0):
    common.setup(backend_name, 'manual', 'float64')
    model = common.lm_model(position, seed = seed, dropout = dropout)
    x, y  = common.reverse_data(32, 71)
    for i in range(steps):
        model.train_on_batch(x, y, epoch_num = i + 1, batch_num = i, batch_size = 32)
    return model


@pytest.mark.parametrize('position', POSITIONS)
def test_ac13_the_file_holds_the_nested_parameters_and_nothing_of_the_attention_weights(tmp_path, position):
    """AC-13: save_weights writes every parameter by name (nested <block>/<sublayer>/<parameter> keys; none for PositionalEncoding) and nothing that is the attention weights."""
    model  = trained('numpy', position)
    arrays = read_file(model.save_weights(str(tmp_path / 'w')))
    for name in expected_names(position):
        assert name in arrays, name
    assert not [k for k in arrays if 'attention_weights' in k or 'positionalencoding' in k]
    assert sorted(k for k in arrays if not k.startswith('__')) == expected_names(position)


@pytest.mark.parametrize('position', POSITIONS)
@pytest.mark.parametrize('backend_name', common.BACKENDS)
def test_ac13_load_into_a_fresh_model_gives_identical_predictions(tmp_path, backend_name, position):
    """AC-13: a fresh model with other weights, after load_weights, gives bit-identical predictions and parameters (same backend); with the optimizer state one more identical training step gives the same parameters within 1e-12."""
    common.need(backend_name)
    saved = trained(backend_name, position)
    path  = saved.save_weights(str(tmp_path / 'w'), optimizer = True)
    x, y  = common.reverse_data(16, 5)
    want  = common.to_np(saved.predict(x))
    common.setup(backend_name, 'manual', 'float64')
    fresh = common.lm_model(position, seed = 99)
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


@pytest.mark.parametrize('position', POSITIONS)
@pytest.mark.parametrize('writer, reader', [('numpy', 'torch'), ('torch', 'numpy')])
def test_ac13_a_file_written_on_one_backend_loads_on_the_other(tmp_path, writer, reader, position):
    """AC-13: the weights file written on numpy loads on torch and the reverse; predictions agree within 1e-9 (float64), parameters within 1e-12."""
    common.need('torch')
    saved = trained(writer, position)
    path  = saved.save_weights(str(tmp_path / 'w'))
    x, _  = common.reverse_data(16, 5)
    want  = common.to_np(saved.predict(x))
    ref   = common.param_values(saved)
    common.setup(reader, 'manual', 'float64')
    fresh = common.lm_model(position, seed = 99)
    fresh.load_weights(path)
    common.assert_close(fresh.predict(x), want, 1e-9, 'predictions')
    for n, v in common.param_values(fresh).items():
        common.assert_close(v, ref[n], 1e-12, n)


def test_ac13_a_file_with_a_block_parameter_removed_or_reshaped_raises_and_changes_nothing(tmp_path):
    """AC-13: a file without transformerblock_1/feed_forward/hidden/weights, or with it of another shape, makes load_weights raise ValueError and leaves every parameter of the target unchanged."""
    saved  = trained('numpy')
    arrays = read_file(saved.save_weights(str(tmp_path / 'w')))
    key    = 'transformerblock_1/feed_forward/hidden/weights'
    missing  = {k: v for k, v in arrays.items() if k != key}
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

@pytest.mark.parametrize('frozen_layer', ['transformerblock_1', 'positionalembedding_1'])
@pytest.mark.parametrize('backend_name, mode', common.CONFIGS, ids = common.CONFIG_IDS)
def test_ac13_a_frozen_layer_keeps_every_parameter_while_the_rest_trains(backend_name, mode, frozen_layer):
    """AC-13: after trainable = False on a block (or on the positional table), two training batches leave every parameter of the layer (all its descendants) bit-identical and change every other parameter of the model; in each configuration."""
    common.need(backend_name)
    common.setup(backend_name, mode, 'float64')
    model = common.lm_model('pemb')
    layer = common.find(model, frozen_layer)
    layer.trainable = False
    assert all(not s.trainable for s in layer.iter_layers()) and all(not p.trainable for p in layer.parameters())
    inside = {p.name for p in layer.parameters()}
    assert len(inside) == (16 if frozen_layer.startswith('transformer') else 1)
    before = common.param_values(model)
    x, y = common.reverse_data(32, 71)
    for i in range(2):
        model.train_on_batch(x, y, epoch_num = i + 1, batch_num = i, batch_size = 32)
    after = common.param_values(model)
    for n in before:
        if n in inside:
            assert np.array_equal(before[n], after[n]), n + ' changed'
        else:
            assert not np.array_equal(before[n], after[n]), n + ' did not change'


# ------------------------------------------------------------------ AC-13: modes

@pytest.mark.parametrize('position', POSITIONS)
def test_ac13_manual_and_auto_gradients_of_one_batch_agree(position):
    """AC-13: for one batch of the model (dropout = 0.0), the tape engine's gradients equal the manual engine's within 1e-8 (numpy float64), parameter by parameter, and so does the loss."""
    x, y = common.reverse_data(32, 71)
    got = {}
    for mode in ('manual', 'auto'):
        common.setup('numpy', mode, 'float64')
        model = common.lm_model(position)
        got[mode] = common.engine_grads(model, x, y, label_dtype = model.objective.label_dtype)
    assert abs(got['auto'][0] - got['manual'][0]) <= 1e-8
    assert sorted(got['auto'][1]) == sorted(got['manual'][1]) == expected_names(position)
    for n in got['manual'][1]:
        common.assert_close(got['auto'][1][n], got['manual'][1][n], 1e-8, n)


@pytest.mark.parametrize('mode', ['manual', 'auto'])
@pytest.mark.parametrize('position', POSITIONS)
def test_ac13_torch_gradients_of_one_batch_equal_numpy(position, mode):
    """AC-13: for one batch of the model the gradients of torch (manual and auto) equal numpy manual's within 1e-8 (float64)."""
    common.need('torch')
    x, y = common.reverse_data(32, 71)
    common.setup('numpy', 'manual', 'float64')
    model = common.lm_model(position)
    want  = common.engine_grads(model, x, y, label_dtype = model.objective.label_dtype)
    common.setup('torch', mode, 'float64')
    model = common.lm_model(position)
    got   = common.engine_grads(model, x, y, label_dtype = model.objective.label_dtype)
    assert abs(float(got[0]) - float(want[0])) <= 1e-8
    assert sorted(got[1]) == sorted(want[1])
    for n in want[1]:
        common.assert_close(got[1][n], want[1][n], 1e-8, n)


def test_ac13_a_model_with_dropout_trains_and_predict_is_deterministic():
    """AC-13 / section 8: a model whose blocks have dropout = 0.2 trains (finite loss, every parameter changes in two batches) and predict (training = False) gives the same values twice."""
    common.setup('numpy', 'manual', 'float64')
    model = common.lm_model('pemb', dropout = 0.2)
    before = common.param_values(model)
    x, y = common.reverse_data(32, 71)
    for i in range(2):
        loss, _ = model.train_on_batch(x, y, epoch_num = i + 1, batch_num = i, batch_size = 32)
        assert np.isfinite(loss)
    after = common.param_values(model)
    assert all(not np.array_equal(before[n], after[n]) for n in before)
    xe, _ = common.reverse_data(8, 5)
    assert np.array_equal(common.to_np(model.predict(xe)), common.to_np(model.predict(xe)))
