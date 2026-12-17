# -*- coding: utf-8 -*-
"""FEAT-012 AC-04: gradients. For MultiHeadAttention(rotary = True) and TransformerBlock(rotary = True), float64: the manual input gradient
and parameter gradients agree with auto within 1e-8 on each backend, torch agrees with numpy within 1e-8 (manual and auto), and the manual
gradients agree with central finite differences (step 1e-6) with a relative error below 1e-5 (the largest absolute difference over an array
divided by the largest absolute entry of that array: no division by entries that are close to zero). The scalar is sum(forward(x) * r)."""

import numpy as np
import pytest

import f12common as common

N, T, DIM, HEADS = 2, 4, 8, 2
KINDS = [('mha', dict(causal = False)), ('mha', dict(causal = True)),
         ('block', dict(causal = True, normalization = 'layer')), ('block', dict(causal = False, normalization = 'rms'))]
KIND_IDS = ['mha-full', 'mha-causal', 'block-layer-causal', 'block-rms-full']
SEED = 17


def build(kind, kwargs, dim = DIM, length = T, rotary = True):
    make = common.make_mha if kind == 'mha' else common.make_block
    return make(HEADS, dim, length, rotary = rotary, seed = SEED, scale = 0.8, **kwargs)


def data(dim = DIM, length = T):
    return (np.random.RandomState(33).randn(N, length, dim) * 1.2, np.random.RandomState(34).randn(N, length, dim))


def passes(backend_name, mode, kind, kwargs, **extra):
    common.setup(backend_name, mode, 'float64')
    layer = build(kind, kwargs, **extra)
    x, r  = data(extra.get('dim', DIM), extra.get('length', T))
    return common.pass_for(mode, layer, x, r, backend_name)


def assert_passes_close(a, b, atol, label):
    common.assert_close(a[0], b[0], atol, label + ' output')
    common.assert_close(a[1], b[1], atol, label + ' dx')
    assert sorted(a[2]) == sorted(b[2]) and a[2], label
    for n in a[2]:
        common.assert_close(a[2][n], b[2][n], atol, '{} {}'.format(label, n))


@pytest.mark.parametrize('kind, kwargs', KINDS, ids = KIND_IDS)
@pytest.mark.parametrize('backend_name', common.BACKENDS)
def test_ac04_manual_and_auto_agree_on_each_backend(backend_name, kind, kwargs):
    """AC-04: on each backend the hand-written backward of a rotary layer and the automatic gradient give the same output, input gradient
    and every parameter gradient within 1e-8 (float64); the gradients are not all zero."""
    manual = passes(backend_name, 'manual', kind, kwargs)
    auto   = passes(backend_name, 'auto', kind, kwargs)
    assert_passes_close(auto, manual, 1e-8, 'auto vs manual')
    assert np.abs(manual[1]).max() > 1e-3 and all(g is not None for g in manual[2].values())


@pytest.mark.parametrize('mode', ['manual', 'auto'])
@pytest.mark.parametrize('kind, kwargs', KINDS, ids = KIND_IDS)
def test_ac04_torch_agrees_with_numpy(kind, kwargs, mode):
    """AC-04: the output, input gradient and parameter gradients of a rotary layer on torch (manual and auto) equal those on numpy
    (manual) within 1e-8 (float64), from the same weights."""
    common.need('torch')
    want = passes('numpy', 'manual', kind, kwargs)
    got  = passes('torch', mode, kind, kwargs)
    assert_passes_close(got, want, 1e-8, 'torch ' + mode)


@pytest.mark.parametrize('kind, kwargs', KINDS, ids = KIND_IDS)
@pytest.mark.parametrize('backend_name', common.BACKENDS)
def test_ac04_manual_gradients_agree_with_central_finite_differences(backend_name, kind, kwargs):
    """AC-04: for a small rotary layer (features 4, 2 heads of size 2, length 3, float64) the manual input gradient and every parameter
    gradient agree with the central difference of sum(forward(x) * r) (step 1e-6) with a relative error below 1e-5 (largest absolute
    difference over the largest entry of the array), on both backends."""
    from ztlearn import backend as B
    common.setup(backend_name, 'manual', 'float64')
    dim, length = 4, 3
    layer = build(kind, kwargs, dim, length)
    x, r  = data(dim, length)
    _, dx, grads = common.manual_pass(layer, x, r)
    params = {common.short(p): p for p in layer.parameters()}

    def scalar_of_input(a):
        return float(np.sum(common.to_np(layer.forward(common.arr(a), True)) * r))

    assert common.relative_error(common.fd_grad(scalar_of_input, x), dx) < 1e-5, 'input gradient'
    for name, p in params.items():
        base = common.to_np(p.value)

        def scalar_of_param(a, p = p):
            p.value[...] = B.asarray(a, dtype = B.dtype(p.value))
            return float(np.sum(common.to_np(layer.forward(common.arr(x), True)) * r))

        fd = common.fd_grad(scalar_of_param, base)
        p.value[...] = B.asarray(base, dtype = B.dtype(p.value))
        assert common.relative_error(fd, grads[name]) < 1e-5, name


@pytest.mark.parametrize('kind, kwargs', KINDS[:3:2], ids = [KIND_IDS[0], KIND_IDS[2]])
@pytest.mark.parametrize('backend_name', common.BACKENDS)
def test_ac04_the_rotation_changes_the_gradients(backend_name, kind, kwargs):
    """AC-04 (control): from the same weights the gradients of the query and key weights of the rotary layer differ from those without the
    rotation by more than 1e-4 (the backward handles the rotation, it does not ignore it)."""
    on  = passes(backend_name, 'manual', kind, kwargs)
    common.setup(backend_name, 'manual', 'float64')
    layer = build(kind, kwargs, rotary = False)
    x, r  = data()
    off = common.manual_pass(layer, x, r)
    keys = [n for n in on[2] if n.endswith('query/weights') or n.endswith('key/weights')]
    assert keys
    assert all(np.abs(on[2][n] - off[2][n]).max() > 1e-4 for n in keys)


@pytest.mark.parametrize('backend_name', common.BACKENDS)
def test_ac04_a_length_of_one_gives_the_unrotated_gradients(backend_name):
    """AC-04 (edge): for a sequence of one position (angle 0) the manual gradients of the rotary layer equal those of the unrotated layer
    within 1e-12."""
    common.setup(backend_name, 'manual', 'float64')
    x, r = data(DIM, 1)
    a = common.manual_pass(build('mha', dict(causal = True), DIM, 1, True), x, r)
    b = common.manual_pass(build('mha', dict(causal = True), DIM, 1, False), x, r)
    assert_passes_close(a, b, 1e-12, 'T=1')


class DotObjective:
    """ loss = mean over the batch of sum(prediction * label): the gradient with respect to the predictions is R / N """

    def forward(self, predictions, labels):
        from ztlearn import backend as B
        n = predictions.shape[0]
        return B.sum(B.reshape(predictions * labels, (n, -1)), axis = 1)

    def backward(self, predictions, labels):
        return labels * (1.0 / predictions.shape[0])

    def accuracy(self, predictions, labels):
        return 0.0


@pytest.mark.parametrize('kind, kwargs', [KINDS[1], KINDS[2]], ids = [KIND_IDS[1], KIND_IDS[2]])
@pytest.mark.parametrize('backend_name', common.BACKENDS)
def test_ac04_auto_mode_through_the_engine_calls_no_hand_written_backward(monkeypatch, backend_name, kind, kwargs):
    """AC-04 / FR-02: through the differentiation engine of auto mode a one-layer model of a rotary layer gives the parameter gradients of
    the manual engine within 1e-8 with the backward of every layer class (nested sublayers included) replaced by a function that raises."""
    from ztlearn.dl.models import Sequential

    def engine(mode, forbid):
        common.setup(backend_name, mode, 'float64')
        from ztlearn.dl.layers import MultiHeadAttention, TransformerBlock
        layer = MultiHeadAttention(HEADS, rotary = True, **kwargs) if kind == 'mha' else TransformerBlock(HEADS, units = 8, rotary = True, **kwargs)
        model = Sequential(init_method = 'he_uniform')
        layer.input_shape = (T, DIM)
        model.add(layer)
        common.seed_random(model, SEED, 0.8)
        x, r = data()
        if forbid:
            common.forbid_manual_backward(monkeypatch, model)
        from ztlearn import backend as B
        from ztlearn.differentiation import get_engine
        eng = get_engine()
        eng.gradients(model, DotObjective(), B.asarray(x, dtype = 'float64'), B.asarray(r, dtype = 'float64'))
        grads = {common.short(p): common.to_np(p.grad) for p in model.parameters()}
        for p in model.parameters():
            p.grad = None
        eng.release(model)
        return grads

    want = engine('manual', False)
    got  = engine('auto', True)
    assert sorted(got) == sorted(want) and want
    for n in want:
        common.assert_close(got[n], want[n], 1e-8, n)
