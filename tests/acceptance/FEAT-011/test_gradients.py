# -*- coding: utf-8 -*-
"""FEAT-011 AC-03 (the gradient of the shared matrix) and AC-04 (the state tied_gradient). Expected values: the closed formulas of spec
section 4, computed here with numpy in float64 for the three small models of f11common.build_model:

  plain   : Embedding, TiedDense
  between : Embedding, Dense(D, tanh) (a Dense and an Activation layer), TiedDense
  two     : Embedding, TiedDense, Dense(D), TiedDense   (two TiedDense layers use one Embedding)

For the incoming gradient G on the logits and the tokens x, every use of the matrix E contributes: the lookup E[x] gives the scatter-add of the
gradient of the embedded rows; each TiedDense with input X gives transpose(G) @ X over the rows. The test sums them. Tolerances of the spec:
manual against the test's own sum 1e-12 (float64), auto and torch against manual 1e-10, finite differences relative 1e-5."""

import numpy as np
import pytest

import f11common as common

KINDS = ['plain', 'between', 'two']
V, D, T, N = common.V, common.D, common.T, common.N


def reference(kind, model, x, g):
    """ {parameter name: expected gradient} of the model for the incoming gradient g (N, T, V), from the closed formulas """
    p = common.param_values(model)
    E = p['embedding_1/weights']
    e = E[x]
    gf = g.reshape(-1, V)
    if kind == 'plain':
        return {'embedding_1/weights': common.scatter_rows(x, g @ E, V) + gf.T @ e.reshape(-1, D)}
    W, b = p['dense_1/weights'], p['dense_1/bias']
    if kind == 'between':
        h  = np.tanh(e @ W + b)
        dz = (g @ E) * (1.0 - h * h)
        dzf = dz.reshape(-1, D)
        return {'embedding_1/weights': common.scatter_rows(x, dz @ W.T, V) + gf.T @ h.reshape(-1, D),
                'dense_1/weights': e.reshape(-1, D).T @ dzf, 'dense_1/bias': dzf.sum(axis = 0, keepdims = True)}
    y1  = e @ E.T
    h   = y1 @ W + b
    dh  = g @ E
    dy1 = dh @ W.T
    return {'embedding_1/weights': common.scatter_rows(x, dy1 @ E, V) + gf.T @ h.reshape(-1, D) + dy1.reshape(-1, V).T @ e.reshape(-1, D),
            'dense_1/weights': y1.reshape(-1, V).T @ dh.reshape(-1, D), 'dense_1/bias': dh.reshape(-1, D).sum(axis = 0, keepdims = True)}


def grads_after_manual(model):
    return {p.name: common.to_np(p.grad) for p in model.parameters() if p.grad is not None}


# ------------------------------------------------------------------ AC-03: the manual gradient is the sum of the two uses

@pytest.mark.parametrize('kind', KINDS)
@pytest.mark.parametrize('backend_name', common.BACKENDS)
def test_ac03_manual_gradient_of_the_embedding_weights_is_the_sum_of_the_parts(backend_name, kind):
    """AC-03 / FR-02: after the hand-written backward of every layer (manual mode) the gradient of embedding_1/weights equals, within 1e-12
    (float64), the sum computed here: the scatter-add of the gradient of the embedded rows plus transpose(G) @ X for each TiedDense; the
    other parameters (the Dense of 'between' and 'two') have their usual gradients. Tokens repeat and tokens 5 and 6 never occur."""
    common.setup(backend_name, 'manual', 'float64')
    model, emb = common.build_model(kind)
    x, g = common.small_tokens(), common.small_gradient()
    want = reference(kind, model, x, g)
    common.manual_pass(model, x, g)
    got = grads_after_manual(model)
    assert sorted(got) == sorted(want), (sorted(got), sorted(want))
    for name in want:
        common.assert_close(got[name], want[name], 1e-12, name)
    assert emb.tied_gradient is None


@pytest.mark.parametrize('kind', KINDS)
@pytest.mark.parametrize('backend_name', common.BACKENDS)
def test_ac03_a_token_that_does_not_occur_still_gets_the_gradient_of_the_output_side(backend_name, kind):
    """AC-03 / section 8: the rows of the tokens 5 and 6, which do not occur in the batch, get no lookup gradient but do get the output-side
    part: the gradient rows are not zero and equal the reference rows; the rows of a token used several times are the sum of its uses."""
    common.setup(backend_name, 'manual', 'float64')
    model, emb = common.build_model(kind)
    x, g = common.small_tokens(), common.small_gradient()
    assert set(range(5, V)).isdisjoint(set(x.reshape(-1).tolist())) and len(set(x.reshape(-1).tolist())) < x.size
    want = reference(kind, model, x, g)['embedding_1/weights']
    common.manual_pass(model, x, g)
    got = common.to_np(emb.weights.grad)
    assert np.all(np.abs(got[5:]).sum(axis = 1) > 1e-6), got[5:]
    common.assert_close(got[5:], want[5:], 1e-12, 'unused rows')
    common.assert_close(got, want, 1e-12, 'all rows')


def lookup_part(model, x, g):
    """ only the lookup side of the plain model: the scatter-add of g @ E """
    E = common.param_values(model)['embedding_1/weights']
    return common.scatter_rows(x, g @ E, V)


@pytest.mark.parametrize('backend_name', common.BACKENDS)
def test_ac03_the_gradient_is_the_lookup_part_plus_the_output_part_and_neither_alone(backend_name):
    """AC-03 (control): for the plain model the gradient is not the lookup part alone and not the output part alone: it differs from each by
    more than 1e-3 and equals their sum (1e-12), so a layer that forgot one of the two uses is caught."""
    common.setup(backend_name, 'manual', 'float64')
    model, emb = common.build_model('plain')
    x, g = common.small_tokens(), common.small_gradient()
    E  = common.param_values(model)['embedding_1/weights']
    lookup = lookup_part(model, x, g)
    output = g.reshape(-1, V).T @ E[x].reshape(-1, D)
    common.manual_pass(model, x, g)
    got = common.to_np(emb.weights.grad)
    assert np.abs(got - lookup).max() > 1e-3 and np.abs(got - output).max() > 1e-3
    common.assert_close(got, lookup + output, 1e-12, 'sum')


@pytest.mark.parametrize('rank, shape', [(2, (4,)), (3, (5, 4)), (4, (2, 5, 4))], ids = ['rank2', 'rank3', 'rank4'])
@pytest.mark.parametrize('backend_name', common.BACKENDS)
def test_ac03_the_returned_input_gradient_is_g_times_e_and_the_hand_over_is_g_transposed_times_x(backend_name, rank, shape):
    """AC-03 / section 4: for inputs of rank 2, 3 and 4, TiedDense.backward(G) returns G @ E (1e-12) of the input's shape, and what it hands
    to the source (source.tied_gradient) is transpose(G) @ X over the rows, of shape (V, D) = (10, 4)."""
    common.setup(backend_name, 'manual', 'float64')
    _, emb = common.build_embedding(10, 4, 5)
    layer  = common.tied_class()(emb)
    layer.build(shape)
    x = np.sin(np.arange(3 * int(np.prod(shape)), dtype = np.float64) * 0.3 + 0.2).reshape((3,) + shape)
    g = np.cos(np.arange(3 * int(np.prod(shape[:-1])) * 10, dtype = np.float64) * 0.17).reshape((3,) + shape[:-1] + (10,))
    E = common.to_np(emb.weights.value)
    layer.forward(common.arr(x), True)
    dx = layer.backward(common.arr(g))
    common.assert_close(dx, g @ E, 1e-12, 'input gradient')
    assert common.to_np(dx).shape == x.shape
    assert emb.tied_gradient is not None
    common.assert_close(emb.tied_gradient, g.reshape(-1, 10).T @ x.reshape(-1, 4), 1e-12, 'tied_gradient')
    assert layer.parameters() == [] and emb.weights.grad is None


@pytest.mark.parametrize('backend_name', common.BACKENDS)
def test_ac03_the_input_gradient_of_the_model_with_layers_between_flows_through_both_uses(backend_name):
    """AC-03: in the 'between' model the gradient that reaches the Dense layer is G @ E through TiedDense (so the Dense weights' gradient
    is the one worked out here from that), which is checked with the reference of the whole model: dense_1/weights and dense_1/bias."""
    common.setup(backend_name, 'manual', 'float64')
    model, emb = common.build_model('between')
    x, g = common.small_tokens(), common.small_gradient()
    want = reference('between', model, x, g)
    common.manual_pass(model, x, g)
    dense = [l for l in model.layers if l.name == 'dense_1'][0]
    common.assert_close(dense.weights.grad, want['dense_1/weights'], 1e-12, 'dense weights')
    common.assert_close(dense.bias.grad, want['dense_1/bias'], 1e-12, 'dense bias')


# ------------------------------------------------------------------ AC-03: auto, torch and finite differences

def build_compiled(kind, backend_name, mode):
    common.setup(backend_name, mode, 'float64')
    model, emb = common.build_model(kind)
    model.compile(loss = 'sparse_categorical_crossentropy', optimizer = common.optimizer())
    return model, emb


def engine_result(kind, backend_name, mode):
    model, _ = build_compiled(kind, backend_name, mode)
    return common.int_grads(model, common.small_tokens(), common.small_labels())


@pytest.mark.parametrize('kind', KINDS)
@pytest.mark.parametrize('backend_name', common.BACKENDS)
def test_ac03_auto_gradients_equal_manual_gradients(backend_name, kind):
    """AC-03 / FR-02: with the same weights and batch (sparse categorical cross-entropy on the logits), the gradient of every parameter in auto
    mode equals the manual one within 1e-10 on numpy and on torch, and so does the loss; the gradient of the embedding has the shape (7, 4)."""
    manual = engine_result(kind, backend_name, 'manual')
    auto   = engine_result(kind, backend_name, 'auto')
    assert abs(manual[0] - auto[0]) <= 1e-10
    assert sorted(manual[1]) == sorted(auto[1]) and manual[1]['embedding_1/weights'].shape == (V, D)
    for name in manual[1]:
        common.assert_close(auto[1][name], manual[1][name], 1e-10, name)
    assert np.abs(manual[1]['embedding_1/weights'][5:]).sum() > 1e-8


@pytest.mark.parametrize('mode', ['manual', 'auto'])
@pytest.mark.parametrize('kind', KINDS)
def test_ac03_torch_gradients_equal_numpy_gradients(kind, mode):
    """AC-03: the gradients and the loss on torch (manual and auto) equal those on numpy (manual) within 1e-10 (float64)."""
    common.need('torch')
    want = engine_result(kind, 'numpy', 'manual')
    got  = engine_result(kind, 'torch', mode)
    assert abs(got[0] - want[0]) <= 1e-10
    assert sorted(got[1]) == sorted(want[1])
    for name in want[1]:
        common.assert_close(got[1][name], want[1][name], 1e-10, name)


@pytest.mark.parametrize('kind', KINDS)
@pytest.mark.parametrize('backend_name, mode', common.CONFIGS, ids = common.CONFIG_IDS)
def test_ac03_gradient_entries_of_the_embedding_agree_with_central_finite_differences(backend_name, mode, kind):
    """AC-03: for three entries of the embedding weights (the entry with the largest gradient, an entry of the row of a token that is used
    several times, an entry of the row of the unused token 5) the gradient equals the central difference of the loss (step 1e-6, float64) to
    a relative error below 1e-5, in every configuration and for the three models."""
    from ztlearn import backend as B
    model, emb = build_compiled(kind, backend_name, mode)
    x, y = common.small_tokens(), common.small_labels()
    loss, grads = common.int_grads(model, x, y)
    g     = grads['embedding_1/weights']
    count = np.bincount(x.reshape(-1), minlength = V)
    entries = [tuple(int(i) for i in np.unravel_index(int(np.argmax(np.abs(g))), g.shape)), (int(np.argmax(count)), 1), (5, 2)]
    base = common.to_np(emb.weights.value)
    for idx in entries:
        assert abs(g[idx]) > 1e-6, (idx, g[idx])

        def loss_at(delta):
            moved = base.copy()
            moved[idx] += delta
            emb.weights.value[...] = B.asarray(moved, dtype = B.dtype(emb.weights.value))
            return common.int_grads(model, x, y)[0]

        fd = (loss_at(common.FD_STEP) - loss_at(-common.FD_STEP)) / (2 * common.FD_STEP)
        loss_at(0.0)
        rel = abs(fd - g[idx]) / max(abs(fd), abs(g[idx]))
        assert rel < 1e-5, 'entry {}: finite difference {:.8g}, gradient {:.8g}, relative error {:.3g}'.format(idx, fd, g[idx], rel)


# ------------------------------------------------------------------ AC-04: the state tied_gradient

@pytest.mark.parametrize('kind', KINDS)
def test_ac04_tied_gradient_is_none_before_any_pass_and_after_a_forward_pass(kind):
    """AC-04: a new Embedding has the attribute tied_gradient and it is None; so it is for the Embedding of a built model before any pass and
    after a forward pass (training and inference, repeated)."""
    from ztlearn.dl.layers import Embedding
    common.setup('numpy', 'manual', 'float64')
    assert hasattr(Embedding(5, 3), 'tied_gradient') and Embedding(5, 3).tied_gradient is None
    model, emb = common.build_model(kind)
    assert emb.tied_gradient is None
    x = common.small_tokens()
    model.forward(x, training = True)
    assert emb.tied_gradient is None
    model.forward(x, training = False)
    assert emb.tied_gradient is None


@pytest.mark.parametrize('kind', KINDS)
@pytest.mark.parametrize('backend_name', common.BACKENDS)
def test_ac04_tied_gradient_is_none_after_a_complete_backward_pass(backend_name, kind):
    """AC-04: after the backward pass of the whole model (down to the Embedding) tied_gradient is None again and the weights' gradient is
    set."""
    common.setup(backend_name, 'manual', 'float64')
    model, emb = common.build_model(kind)
    common.manual_pass(model, common.small_tokens(), common.small_gradient())
    assert emb.tied_gradient is None
    assert emb.weights.grad is not None


@pytest.mark.parametrize('backend_name', common.BACKENDS)
def test_ac04_between_the_two_backward_calls_the_hand_over_is_held_and_the_embedding_clears_it(backend_name):
    """AC-04 / section 4: after TiedDense.backward alone tied_gradient holds transpose(G) @ X (X: its input), nothing is set on the weights
    yet; after Embedding.backward the weights' gradient is the sum and tied_gradient is None."""
    common.setup(backend_name, 'manual', 'float64')
    model, emb = common.build_model('plain')
    x, g = common.small_tokens(), common.small_gradient()
    E    = common.param_values(model)['embedding_1/weights']
    want = reference('plain', model, x, g)['embedding_1/weights']
    out  = model.forward(x, True)
    dx   = model.layers[1].backward(common.arr(g))
    common.assert_close(emb.tied_gradient, g.reshape(-1, V).T @ E[x].reshape(-1, D), 1e-12, 'held gradient')
    common.assert_close(dx, g @ E, 1e-12, 'input gradient')
    assert emb.weights.grad is None
    emb.backward(dx)
    assert emb.tied_gradient is None
    common.assert_close(emb.weights.grad, want, 1e-12, 'sum')


@pytest.mark.parametrize('backend_name', common.BACKENDS)
def test_ac04_several_tied_layers_add_their_hand_overs(backend_name):
    """AC-04 / section 4 / section 8: with two TiedDense layers on one Embedding, tied_gradient after the later layer's backward (the last
    layer, the first to run) is that layer's own part, and after the earlier layer's backward it is the sum of the two parts; the total
    gradient is the one of the reference."""
    common.setup(backend_name, 'manual', 'float64')
    model, emb = common.build_model('two')
    x, g = common.small_tokens(), common.small_gradient()
    p    = common.param_values(model)
    E, W, b = p['embedding_1/weights'], p['dense_1/weights'], p['dense_1/bias']
    e    = E[x]
    y1   = e @ E.T
    h    = y1 @ W + b
    own2 = g.reshape(-1, V).T @ h.reshape(-1, D)
    dh   = g @ E
    dy1  = dh @ W.T
    own1 = dy1.reshape(-1, V).T @ e.reshape(-1, D)
    signal = x
    for layer in model.layers:
        signal = layer.forward(signal, True)
    grad = model.layers[3].backward(common.arr(g))
    common.assert_close(emb.tied_gradient, own2, 1e-12, 'after the later layer')
    grad = model.layers[2].backward(grad)
    common.assert_close(emb.tied_gradient, own2, 1e-12, 'unchanged by the Dense layer')
    grad = model.layers[1].backward(grad)
    common.assert_close(emb.tied_gradient, own2 + own1, 1e-12, 'after the earlier layer')
    model.layers[0].backward(grad)
    assert emb.tied_gradient is None
    common.assert_close(emb.weights.grad, reference('two', model, x, g)['embedding_1/weights'], 1e-12, 'total')


@pytest.mark.parametrize('backend_name', common.BACKENDS)
def test_ac04_two_passes_in_a_row_give_the_gradient_of_the_second_pass_only(backend_name):
    """AC-04: a second complete pass with other tokens and another incoming gradient gives the gradient computed here for the second pass
    alone (1e-12), not the sum of the two; the same when the first pass was complete and the gradient was not cleared."""
    common.setup(backend_name, 'manual', 'float64')
    model, emb = common.build_model('plain')
    x1, g1 = common.small_tokens(), common.small_gradient()
    x2, g2 = common.small_tokens()[::-1].copy(), common.small_gradient(offset = 2.5)
    assert not np.array_equal(x1, x2)
    common.manual_pass(model, x1, g1)
    first = common.to_np(emb.weights.grad)
    want  = reference('plain', model, x2, g2)['embedding_1/weights']
    common.manual_pass(model, x2, g2)
    second = common.to_np(emb.weights.grad)
    common.assert_close(second, want, 1e-12, 'second pass')
    assert np.abs(second - first).max() > 1e-3 and np.abs(second - (first + want)).max() > 1e-3
    assert emb.tied_gradient is None


@pytest.mark.parametrize('backend_name', common.BACKENDS)
def test_ac04_a_hand_over_that_was_not_taken_is_not_carried_to_the_next_pass(backend_name):
    """AC-04 / section 4 ('Embedding.forward also clears it'): after TiedDense.backward alone (so tied_gradient is held) a new forward pass
    of the model sets tied_gradient to None, and the next complete backward gives the gradient of that pass only."""
    common.setup(backend_name, 'manual', 'float64')
    model, emb = common.build_model('plain')
    x1, g1 = common.small_tokens(), common.small_gradient()
    x2, g2 = common.small_tokens()[::-1].copy(), common.small_gradient(offset = 1.5)
    model.forward(x1, True)
    model.layers[1].backward(common.arr(g1))
    assert emb.tied_gradient is not None
    want = reference('plain', model, x2, g2)['embedding_1/weights']
    model.forward(x2, True)
    assert emb.tied_gradient is None
    grad = model.layers[1].backward(common.arr(g2))
    model.layers[0].backward(grad)
    assert emb.tied_gradient is None
    common.assert_close(emb.weights.grad, want, 1e-12, 'gradient of the second pass')


@pytest.mark.parametrize('backend_name', common.BACKENDS)
def test_ac04_a_frozen_embedding_gets_no_gradient_and_no_hand_over_but_the_input_gradient_is_returned(backend_name):
    """AC-04 / section 8: with Embedding.trainable = False, a complete pass sets no gradient on the weights (grad stays None) and
    tied_gradient is None after TiedDense.backward as well as after the pass; TiedDense still returns G @ E."""
    common.setup(backend_name, 'manual', 'float64')
    model, emb = common.build_model('plain')
    emb.trainable = False
    x, g = common.small_tokens(), common.small_gradient()
    E    = common.param_values(model)['embedding_1/weights']
    model.forward(x, True)
    dx = model.layers[1].backward(common.arr(g))
    assert emb.tied_gradient is None
    common.assert_close(dx, g @ E, 1e-12, 'input gradient of the frozen model')
    model.layers[0].backward(dx)
    assert emb.tied_gradient is None and emb.weights.grad is None


@pytest.mark.parametrize('backend_name', common.BACKENDS)
def test_ac04_a_layer_between_that_trains_still_gets_its_gradient_when_the_embedding_is_frozen(backend_name):
    """AC-04 / section 8: with a frozen Embedding in the 'between' model the Dense layer's gradients are those of the reference (the
    input gradient flows through TiedDense), the embedding has none."""
    common.setup(backend_name, 'manual', 'float64')
    model, emb = common.build_model('between')
    emb.trainable = False
    x, g = common.small_tokens(), common.small_gradient()
    want = reference('between', model, x, g)
    common.manual_pass(model, x, g)
    assert emb.weights.grad is None and emb.tied_gradient is None
    dense = [l for l in model.layers if l.name == 'dense_1'][0]
    common.assert_close(dense.weights.grad, want['dense_1/weights'], 1e-12, 'dense weights')
    common.assert_close(dense.bias.grad, want['dense_1/bias'], 1e-12, 'dense bias')


@pytest.mark.parametrize('backend_name, mode', common.CONFIGS, ids = common.CONFIG_IDS)
def test_ac04_training_steps_and_predict_leave_tied_gradient_none(backend_name, mode):
    """AC-04: after train_on_batch (any configuration), test_on_batch and predict the Embedding's tied_gradient is None, and the training
    step changed the embedding weights (the gradient reached the optimizer)."""
    model, emb = build_compiled('plain', backend_name, mode)
    x, y = common.small_tokens(), common.small_labels()
    before = common.to_np(emb.weights.value)
    loss, _ = model.train_on_batch(x, y, epoch_num = 1, batch_num = 1, batch_size = N)
    assert np.isfinite(float(loss)) and emb.tied_gradient is None
    assert not np.array_equal(before, common.to_np(emb.weights.value))
    model.test_on_batch(x, y)
    assert emb.tied_gradient is None
    model.predict(x)
    assert emb.tied_gradient is None
