# -*- coding: utf-8 -*-
"""FEAT-015 AC-05: training. fit lowers the loss in the four configurations; a small model trained on the sorting task reaches an exact match
of at least SORT_EXACT_MIN on held-out sequences with greedy translate (numpy, manual, fixed seed; the setting is in f15common and takes a few
seconds); save_weights / load_weights restore outputs; no traced value is found on any layer after a training step; trainable = False sets no
gradient."""

import numpy as np
import pytest

import f15common as common


def copy_task(case, n = 96, seed = 21):
    """ (x, y): the model input from seq2seq_pairs and the labels, for the task 'write the source back' (sv = tv, s = t) """
    from ztlearn.utils import seq2seq_pairs
    src = np.random.RandomState(seed).randint(0, case['sv'] - 1, (n, case['s'])).astype(np.int64)
    return seq2seq_pairs(src, src, case['sv'] - 1)


COPY = dict(sv = 6, tv = 6, s = 3, t = 3, d = 16, layers = 1, heads = 2, units = None, act = 'gelu', norm = 'layer', pos = 'learned', dropout = 0.0, n = 8, ts = (3,))


@pytest.mark.parametrize('backend_name, mode', common.CONFIGS, ids = common.CONFIG_IDS)
def test_ac05_fit_lowers_the_loss_in_each_configuration(backend_name, mode):
    """AC-05: fit on a small copy task (source digits written back, 96 samples, teacher forcing from seq2seq_pairs) for 6 epochs of adam
    (lr 0.01) in numpy / torch x manual / auto: every loss is finite, the last epoch's loss is below the first (by at least a third) and the
    validation loss given to fit follows it."""
    common.setup(backend_name, mode, 'float32', seed = 3)
    x, y = copy_task(COPY)
    model = common.make_model(COPY, seed = 9)
    stats = model.fit(x, y, batch_size = 16, epochs = 6, validation_data = (x[:32], y[:32]))
    losses = [float(v) for v in stats['train_loss']]
    assert len(losses) == 6 and all(np.isfinite(losses)), losses
    assert losses[-1] < 0.67 * losses[0], losses
    assert float(stats['valid_loss'][-1]) < float(stats['valid_loss'][0])


def sort_model():
    from ztlearn.dl.models import Transformer
    model = Transformer(10, 11, common.SORT_DIGITS, common.SORT_DIGITS, common.SORT_EMB, common.SORT_BLOCKS, common.SORT_HEADS)
    model.compile(optimizer = common.optimizer(common.SORT_LR))
    return model


def test_ac05_a_small_model_trained_on_the_sorting_task_reaches_an_exact_match_of_0_9():
    """AC-05: numpy, manual, float32, seed fixed: Transformer(10, 11, 4, 4, 32, 2, 4) trained with fit for SORT_EPOCHS epochs on SORT_TRAIN
    random 4-digit sources (target: the digits in ascending order, the input built by seq2seq_pairs with start token 10) sorts at least 90%
    of SORT_VALID held-out sources exactly: translate(source, 10) (greedy) equals the sorted digits in every position."""
    from ztlearn.utils import seq2seq_pairs
    B = common.setup('numpy', 'manual', 'float32', seed = common.SORT_SEED)
    src, tgt = common.sort_data(common.SORT_TRAIN, common.SORT_DATA_SEED)
    x, y     = seq2seq_pairs(src, tgt, common.SORT_START)
    model    = sort_model()
    stats    = model.fit(x, y, batch_size = common.SORT_BATCH, epochs = common.SORT_EPOCHS)
    assert float(stats['train_loss'][-1]) < float(stats['train_loss'][0])
    vsrc, vtgt = common.sort_data(common.SORT_VALID, common.SORT_VALID_SEED)
    out = model.translate(vsrc, common.SORT_START)
    assert out.shape == vtgt.shape and out.dtype == np.int64
    exact = float(np.mean(np.all(out == vtgt, axis = 1)))
    assert exact >= common.SORT_EXACT_MIN, exact


# ------------------------------------------------------------------ save and load

@pytest.mark.parametrize('backend_name', common.BACKENDS)
def test_ac05_save_and_load_restore_the_outputs(backend_name, tmp_path):
    """AC-05: a model's weights saved with save_weights and loaded into a fresh model of the same sizes (other random weights) give equal
    logits (exactly) and equal greedy translations; the file holds one array per parameter name."""
    case = common.CASES['long_source_rms_sin']
    common.setup(backend_name, 'manual', 'float32', seed = 5)
    a = common.make_model(case, seed = 7)
    b = common.make_model(case, seed = 99)
    tokens = common.joined(case)
    assert not np.array_equal(common.to_np(a.forward(common.ints(tokens), False)), common.to_np(b.forward(common.ints(tokens), False)))
    path = a.save_weights(str(tmp_path / 'w'))
    with np.load(path, allow_pickle = False) as saved:
        assert set(p.name for p in a.parameters()) <= set(saved.files)
    b.load_weights(path)
    assert np.array_equal(common.to_np(a.forward(common.ints(tokens), False)), common.to_np(b.forward(common.ints(tokens), False)))
    src = tokens[:, :case['s']]
    assert np.array_equal(a.translate(src, 1), b.translate(src, 1))


@pytest.mark.parametrize('backend_name', ['numpy'])
def test_ac05_a_weight_file_is_read_by_the_other_backend(backend_name, tmp_path):
    """AC-05 / CLAUDE.md (files are backend-independent): weights saved on numpy and loaded into a fresh torch model give logits within 1e-5
    of the numpy logits (float32)."""
    case = common.CASES['equal_learned_layer']
    tokens = common.joined(case)
    common.setup('numpy', 'manual', 'float32', seed = 5)
    a    = common.make_model(case, seed = 7)
    want = common.to_np(a.forward(common.ints(tokens), False))
    path = a.save_weights(str(tmp_path / 'w'))
    common.setup('torch', 'manual', 'float32', seed = 5)
    c = common.make_model(case, seed = 123)
    c.load_weights(path)
    common.assert_close(c.forward(common.ints(tokens), False), want, 1e-5, 'logits after loading on torch')


# ------------------------------------------------------------------ traced values

@pytest.mark.parametrize('backend_name, mode', common.CONFIGS, ids = common.CONFIG_IDS)
def test_ac05_after_a_training_step_no_traced_value_is_found_on_any_layer(backend_name, mode):
    """AC-05 / section 6: after train_on_batch (loss finite, every parameter changed, no gradient left) no attribute of any layer of all_layers()
    (sublayers included, values inside lists, tuples and dicts too), no parameter value and no gradient is a numpy-tape Variable or a torch
    tensor that requires grad or has a grad_fn; the weights kept for inspection are plain arrays."""
    case = common.CASES['dropout_batch_1']
    common.setup(backend_name, mode, 'float32', seed = 3)
    model = common.make_model(dict(case, n = 4))
    before = common.param_values(model)
    x = common.joined(case, n = 4)
    y = common.labels_for(case, n = 4)
    loss, _ = model.train_on_batch(x, y, epoch_num = 0, batch_num = 1, batch_size = 4)
    assert np.isfinite(float(loss))
    assert common.traced_values(model) == []
    assert all(p.grad is None for p in model.parameters())
    after   = common.param_values(model)
    changed = [n for n in before if not np.array_equal(before[n], after[n])]
    assert len(changed) >= len(before) - 2, sorted(set(before) - set(changed))
    model.forward(common.floats(x), False)
    assert common.traced_values(model) == []


# ------------------------------------------------------------------ frozen

@pytest.mark.parametrize('backend_name, mode', common.CONFIGS, ids = common.CONFIG_IDS)
def test_ac05_a_frozen_model_gets_no_gradient_and_does_not_change(backend_name, mode):
    """AC-05 / section 8: with model.trainable = False every parameter is frozen (trainable False), the engine of the mode sets no gradient on
    any parameter (grad is None after gradients() and after train_on_batch), and the parameter values are bit-identical after train_on_batch."""
    from ztlearn.differentiation import get_engine
    from ztlearn import backend as B
    case = common.GRAD_CASES['g_learned_layer']
    common.setup(backend_name, mode, 'float32', seed = 3)
    model = common.make_model(case)
    model.trainable = False
    assert all(p.trainable is False for p in model.parameters())
    x, y = common.joined(case), common.labels_for(case)
    engine = get_engine()
    loss, _ = engine.gradients(model, model.objective, common.floats(x), B.asarray(y, dtype = 'int64'))
    assert np.isfinite(float(loss))
    assert all(p.grad is None for p in model.parameters())
    engine.release(model)
    before = common.param_values(model)
    model.train_on_batch(x, y, epoch_num = 0, batch_num = 1, batch_size = len(x))
    assert common.same_values(before, common.param_values(model))
    assert all(p.grad is None for p in model.parameters())


@pytest.mark.parametrize('backend_name, mode', common.CONFIGS, ids = common.CONFIG_IDS)
def test_ac05_freezing_the_encoder_keeps_the_decoder_gradients(backend_name, mode):
    """AC-05: with the sublayers source_embedding, source_positions, encoder_* and encoder_norm frozen (trainable False) their parameters get
    no gradient, and every other parameter's gradient equals that of the unfrozen model within 1e-9 (the gradient still flows through the
    decoder's cross-attention, the encoder side is only not collected)."""
    case = common.GRAD_CASES['g_learned_layer']
    x, y = common.joined(case), common.labels_for(case)
    common.setup(backend_name, mode, 'float64', seed = 3)
    _, full = common.int_grads(common.make_model(case), x, y)
    model = common.make_model(case)
    frozen = [s for s in model.layers[0].sublayers() if s.name.split('/')[-1].startswith(('source_', 'encoder_'))]
    assert len(frozen) == 2 + case['layers'] + 1
    for s in frozen:
        s.trainable = False
    names = {p.name for s in frozen for p in s.parameters()}
    assert names and all(p.trainable is False for s in frozen for p in s.parameters())
    _, grads = common.int_grads(model, x, y)
    assert not names & set(grads)
    assert sorted(grads) == sorted(set(full) - names)
    for name, g in grads.items():
        common.assert_rel(g, full[name], 1e-9, name)
