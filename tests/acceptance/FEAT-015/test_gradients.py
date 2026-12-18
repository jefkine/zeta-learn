# -*- coding: utf-8 -*-
"""FEAT-015 AC-04: gradients. In manual mode every parameter gradient of the model after objective.backward agrees with central finite
differences of the loss (float64, relative 1e-6: max abs difference below 1e-6 times max(1, largest |difference quotient|) of the parameter,
sampled entries of the large tensors, every entry of the small ones, every parameter); auto mode and torch give the same gradients as numpy
manual within 1e-9; with dropout above 0 manual and auto agree from the same seed. The models have two blocks on each side, so that the sum
of the context gradients of the decoder blocks matters."""

import numpy as np
import pytest

import f15common as common


def batch(case, seed = 3):
    tokens = common.joined(case, seed = seed)
    return tokens, common.labels_for(case, seed = seed + 1)


@pytest.mark.parametrize('case_id', common.GRAD_IDS)
def test_ac04_manual_gradients_agree_with_finite_differences_for_every_parameter(case_id):
    """AC-04: numpy, manual, float64: for every parameter of the model (embeddings, positions, encoder and decoder blocks including their
    cross-attention, the norms, the Dense) the gradient set by the hand-written backward agrees with central differences (h = 1e-6) of the
    loss at the sampled entries, relative 1e-6; the loss is the one the engine reports for the batch (mean over the batch of the loss summed
    over the target positions)."""
    case = common.GRAD_CASES[case_id]
    common.setup('numpy', 'manual', 'float64')
    model = common.make_model(case)
    x, y  = batch(case)
    loss, grads = common.int_grads(model, x, y)
    assert np.isfinite(loss) and abs(loss - common.loss_value(model, x, y)) <= 1e-12
    trainable = [p for p in model.parameters() if p.trainable]
    assert len(trainable) == len(model.parameters()) == len(grads), (len(trainable), len(grads))
    for p in model.parameters():
        indices = common.sample_indices(int(np.prod(p.value.shape)), p.name)
        num     = common.fd_entries(lambda: common.loss_value(model, x, y), p, indices)
        got     = grads[p.name].reshape(-1)[indices]
        common.assert_rel(got, num, 1e-6, p.name + ' versus finite differences')


@pytest.mark.parametrize('case_id', common.GRAD_IDS)
def test_ac04_the_gradients_reach_every_part_and_are_not_zero(case_id):
    """AC-04 (control of the check above): in manual mode the gradient of the decoder's own embedding, the encoder's embedding, the first
    encoder block and the first decoder block (the farthest from the loss, through the context path) are not all zero, and every parameter has
    a gradient array of its own shape."""
    case = common.GRAD_CASES[case_id]
    common.setup('numpy', 'manual', 'float64')
    model = common.make_model(case)
    x, y  = batch(case)
    _, grads = common.int_grads(model, x, y)
    for p in model.parameters():
        assert grads[p.name].shape == tuple(p.value.shape), p.name
    for part in ('source_embedding/weights', 'target_embedding/weights', 'encoder_1/attention/query/weights', 'encoder_1/feed_forward/hidden/weights',
                 'decoder_1/cross_attention/key/weights', 'decoder_1/attention/value/weights'):
        name = [n for n in grads if n.endswith(part)]
        assert len(name) == 1, (part, name)
        assert np.max(np.abs(grads[name[0]])) > 1e-8, part


@pytest.mark.parametrize('case_id', common.GRAD_IDS)
@pytest.mark.parametrize('backend_name, mode', [('numpy', 'auto'), ('torch', 'manual'), ('torch', 'auto')], ids = ['numpy-auto', 'torch-manual', 'torch-auto'])
def test_ac04_auto_mode_and_torch_give_the_gradients_of_numpy_manual(backend_name, mode, case_id):
    """AC-04: from the same weights (set by name) and the same batch, the loss and every parameter gradient of numpy auto, torch manual and
    torch auto equal those of numpy manual within 1e-9 (float64)."""
    case = common.GRAD_CASES[case_id]
    x, y = batch(case)
    common.setup('numpy', 'manual', 'float64')
    want_loss, want = common.int_grads(common.make_model(case), x, y)
    common.setup(backend_name, mode, 'float64')
    model = common.make_model(case)
    loss, grads = common.int_grads(model, x, y)
    assert abs(loss - want_loss) <= 1e-9 * max(1.0, abs(want_loss))
    assert sorted(grads) == sorted(want)
    for name in want:
        common.assert_rel(grads[name], want[name], 1e-9, name)


@pytest.mark.parametrize('backend_name', common.BACKENDS)
def test_ac04_with_dropout_manual_and_auto_agree_from_the_same_seed(backend_name):
    """AC-04: with dropout 0.3 (training mode: every Dropout layer of both sides draws a mask from the backend generator) the loss and every
    gradient of manual and auto mode agree within 1e-9 when the generator is seeded the same, on each backend; and the dropout is really on:
    the gradients differ from those of the same model with dropout 0."""
    case = dict(common.GRAD_CASES['g_learned_layer'], dropout = 0.3)
    x, y = batch(case)
    from ztlearn import backend as B
    results = {}
    for mode in ('manual', 'auto'):
        common.setup(backend_name, mode, 'float64')
        model = common.make_model(case)
        B.seed(1234)
        results[mode] = common.int_grads(model, x, y)
    assert abs(results['manual'][0] - results['auto'][0]) <= 1e-9 * max(1.0, abs(results['manual'][0]))
    assert sorted(results['manual'][1]) == sorted(results['auto'][1])
    for name, g in results['manual'][1].items():
        common.assert_rel(results['auto'][1][name], g, 1e-9, name)
    common.setup(backend_name, 'manual', 'float64')
    plain = common.make_model(dict(case, dropout = 0.0))
    _, plain_grads = common.int_grads(plain, x, y)
    assert any(np.max(np.abs(plain_grads[n] - g)) > 1e-6 for n, g in results['manual'][1].items()), 'dropout had no effect on the gradients'


@pytest.mark.parametrize('backend_name', common.BACKENDS)
def test_ac04_the_layer_alone_manual_backward_equals_auto_for_the_same_upstream_gradient(backend_name):
    """AC-04: the EncoderDecoder layer on its own (not inside a model): the parameter gradients of backward(g) in manual mode equal the
    gradients of sum(forward(x) * g) in auto mode within 1e-9, float64, on the backend; the value returned by backward has the shape of the
    input (N, S + t)."""
    from ztlearn import backend as B
    case   = common.GRAD_CASES['g_sin_rms_units']
    tokens = common.joined(case)
    up     = common.formula_input((case['n'], case['t'], case['d']), 2.9)
    common.setup(backend_name, 'manual', 'float64')
    layer = common.make_layer(case)
    for p in layer.parameters():
        p.grad = None
    out = common.to_np(layer.forward(common.ints(tokens), True))
    returned = layer.backward(common.arr(up))
    assert tuple(common.to_np(returned).shape) == tokens.shape
    manual = {p.name: common.to_np(p.grad) for p in layer.parameters()}
    assert all(g is not None for g in manual.values())
    common.setup(backend_name, 'auto', 'float64')
    layer = common.make_layer(case)
    if backend_name == 'numpy':
        from ztlearn import autodiff
        params = layer.parameters()
        with autodiff.record(params):
            res = layer.forward(common.ints(tokens), True)
            s   = B.sum(res * np.array(up))
        autodiff.backward(s, list(params))
        auto = {p.name: common.to_np(p.grad) for p in params}
        common.assert_close(res.value, out, 1e-10, 'forward under a record')
    else:
        import torch
        params = layer.parameters()
        saved  = [p.value for p in params]
        try:
            for p in params:
                p.value = p.value.detach().clone().requires_grad_(True)
            res   = layer.forward(common.ints(tokens), True)
            s     = (res * torch.tensor(up, dtype = res.dtype)).sum()
            grads = torch.autograd.grad(s, [p.value for p in params], allow_unused = True)
            auto  = {p.name: common.to_np(g) for p, g in zip(params, grads)}
        finally:
            for p, v in zip(params, saved):
                p.value = v
    assert sorted(auto) == sorted(manual)
    for name in manual:
        common.assert_rel(auto[name], manual[name], 1e-9, name)
