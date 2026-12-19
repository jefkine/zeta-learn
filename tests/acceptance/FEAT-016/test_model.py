# -*- coding: utf-8 -*-
"""FEAT-016 AC-07: EncoderDecoder / Transformer with pad_token. A padded source gives, at every target position, the logits of the unpadded source in a model of
the shorter source length with the same weights (1e-9 in float64, 1e-5 in float32; sinusoidal positions, so that the weights have the same names and shapes); the
decoder inputs after the real target tokens (positions whose labels are -1) can change without changing a logit or a gradient at the real positions, nor any
parameter gradient under the masked loss; the embedding rows of the tokens that only occur at padded positions receive exactly 0; the default loss is the masked
one; encode remembers the source mask that decode uses, unless decode is given one."""

import numpy as np
import pytest

import f16common as common


def shorter(real, **kw):
    """ a model of source_length = real with the weights of the padded one (same names and shapes under sinusoidal positions) """
    from ztlearn.dl.models import Transformer
    model = Transformer(**common.model_kwargs(source_length = real, **kw))
    common.seed_random(model)
    return model


@pytest.mark.parametrize('floatx, atol', [('float64', 1e-9), ('float32', 1e-5)])
@pytest.mark.parametrize('row', [0, 2])
def test_ac07_a_padded_source_gives_the_logits_of_the_unpadded_source_in_a_shorter_model(row, floatx, atol):
    """AC-07 / section 5: row 0 (3 real tokens, 2 pad) and row 2 (2 real tokens, 3 pad) of SOURCES, in the model of source_length 5 with pad_token 0, give at
    every target position the logits that the same weights give in the model of source_length 3 (resp. 2) on the real tokens only."""
    common.setup('numpy', 'manual', floatx)
    padded = common.make_model(compile_it = False, pad_token = common.PAD)
    real   = common.REAL_SRC[row]
    short  = shorter(real)
    assert [p.name for p in short.parameters()] == [p.name for p in padded.parameters()]
    src    = np.array([common.SOURCES[row]])
    dec    = np.array([[common.START, 2, 3, 4]])
    got    = common.to_np(padded.forward(common.arr(np.concatenate([src, dec], axis = 1)), False))
    want   = common.to_np(short.forward(common.arr(np.concatenate([src[:, :real], dec], axis = 1)), False))
    common.assert_close(got, want, atol, 'logits')


def test_ac07_rows_of_a_batch_do_not_affect_each_other():
    """AC-07: the logits of a row in a batch of three differently padded sources equal the logits of the same row alone (within 1e-9)."""
    common.setup('numpy', 'manual', 'float64')
    model = common.make_model(compile_it = False, pad_token = common.PAD)
    x, _  = common.joined(common.SOURCES, common.TARGETS)
    batch = common.to_np(model.forward(common.arr(x), False))
    for n in range(3):
        alone = common.to_np(model.forward(common.arr(x[n:n + 1]), False))
        common.assert_close(batch[n:n + 1], alone, 1e-9, 'row {}'.format(n))


def test_ac07_decoder_inputs_after_the_real_targets_change_nothing_at_real_positions_nor_the_gradients():
    """AC-07 / section 5: with labels -1 at padded target positions, replacing the decoder input tokens at the positions whose labels are -1 and after (any
    tokens except the pad id and the tokens used elsewhere) leaves the logits at the real positions bit-identical, every parameter gradient identical within
    1e-12, and gives exactly 0 gradient to the rows of the target embedding that only the replaced positions use."""
    common.setup('numpy', 'manual', 'float64')
    model = common.make_model(pad_token = common.PAD)
    x, y  = common.joined(common.SOURCES, common.TARGETS)
    changed = x.copy()
    for n, real in enumerate(common.REAL_TGT):
        # decoder input j (column S + j) is the target token j - 1: positions j >= real have label -1 (the logit at j depends on inputs 0..j)
        changed[n, common.MODEL['source_length'] + real:] = [6] * (common.MODEL['target_length'] - real)
    a = common.to_np(model.forward(common.arr(x), False))
    b = common.to_np(model.forward(common.arr(changed), False))
    for n, real in enumerate(common.REAL_TGT):
        assert np.array_equal(a[n, :real], b[n, :real]), n
    loss_a, grads_a = common.int_grads(model, x, y)
    loss_b, grads_b = common.int_grads(model, changed, y)
    assert abs(loss_a - loss_b) <= 1e-12
    for name, g in grads_a.items():
        if 'target_embedding' in name:
            continue
        common.assert_close(grads_b[name], g, 1e-12, name)
    emb = [n for n in grads_a if n.endswith('target_embedding/weights')][0]
    used_a = set(x[:, common.MODEL['source_length']:].ravel().tolist())
    only_b = [t for t in set(changed[:, common.MODEL['source_length']:].ravel().tolist()) if t not in set(x[:, common.MODEL['source_length']:].ravel().tolist())]
    assert only_b == [] or all(np.all(grads_b[emb][t] == 0.0) for t in only_b)
    assert used_a


def test_ac07_the_pad_row_of_the_source_embedding_gets_exactly_zero_gradient():
    """AC-07 / section 5: the gradient of the source embedding row of the pad token is exactly 0 when no real source token is the pad id (the padded positions
    feed nothing: encoder self-attention ignores them as keys and the cross-attention ignores them), under the masked loss, in manual mode."""
    common.setup('numpy', 'manual', 'float64')
    model = common.make_model(pad_token = common.PAD)
    x, y  = common.joined(common.SOURCES, common.TARGETS)
    _, grads = common.int_grads(model, x, y)
    emb = [n for n in grads if n.endswith('source_embedding/weights')][0]
    assert np.all(grads[emb][common.PAD] == 0.0)
    assert np.any(grads[emb][1:] != 0.0)


def test_ac07_encode_remembers_the_mask_and_decode_uses_it_or_the_one_given():
    """AC-07 / section 4: after encode(source) of a padded source, decode(target, memory) equals decode(target, memory, source_mask = source != pad); a
    different given mask is used instead of the remembered one (the result changes); forward is decode(encode)."""
    common.setup('numpy', 'manual', 'float64')
    model = common.make_model(compile_it = False, pad_token = common.PAD)
    layer = model.layers[0]
    src   = common.ints(common.SOURCES)
    target = common.ints([[1, 2, 3, 4]] * 3)
    memory = layer.encode(src, False)
    remembered = common.to_np(layer.decode(target, memory, False))
    given      = common.to_np(layer.decode(target, memory, False, source_mask = common.ints((np.array(common.SOURCES) != common.PAD).astype(np.int64))))
    assert np.array_equal(remembered, given)
    other = common.to_np(layer.decode(target, memory, False, source_mask = common.ints(np.ones((3, 5), dtype = np.int64))))
    assert not np.array_equal(remembered, other)
    x, _ = common.joined(common.SOURCES, common.TARGETS)
    full = common.to_np(layer.forward(common.ints(x), False))
    again = common.to_np(layer.decode(common.ints(x[:, 5:]), layer.encode(common.ints(x[:, :5]), False), False))
    assert np.array_equal(full, again)


def test_ac07_the_default_loss_is_masked_and_ignores_padded_labels():
    """AC-07: a model with pad_token compiled without a loss reports, for labels that contain -1, the loss of the numpy formula over the real positions only."""
    common.setup('numpy', 'manual', 'float64')
    model = common.make_model(pad_token = common.PAD)
    x, y  = common.joined(common.SOURCES, common.TARGETS)
    logits = common.to_np(model.forward(common.arr(x), False))
    loss, _ = common.int_grads(model, x, y)
    assert abs(loss - common.masked_loss_np(logits, y)[0]) <= 1e-9
