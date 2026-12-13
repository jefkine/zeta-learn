# -*- coding: utf-8 -*-
"""FEAT-001 AC-02 (forward, against the children computed by the test) and AC-03 (finite differences), numpy, float64, manual mode."""

import numpy as np
import pytest

import f1common as common


def cases():
    """ name -> (factory of the layer, per-sample input shape). Each call of a factory returns a fresh layer """
    from ztlearn.dl.layers import Stack, Residual, Dense, Dropout, Activation, Conv2D, BatchNormalization
    return {
        'stack2d'        : (lambda: Stack(Dense(7, activation = 'tanh'), Dense(4)), (5,)),
        'residual2d'     : (lambda: Residual(Dense(8, activation = 'relu'), Dense(8)), (8,)),
        'nested'         : (lambda: Residual(Stack(Residual(Dense(8, activation = 'tanh'), Dense(8)), Dense(8, activation = 'relu')), Dense(8)), (8,)),
        'residual_conv'  : (lambda: Residual(Conv2D(2, kernel_size = (3, 3), padding = 'same'), BatchNormalization(), Activation('relu')), (2, 6, 6)),
        'stack_conv'     : (lambda: Stack(Conv2D(3, kernel_size = (3, 3), padding = 'same'), BatchNormalization(), Activation('tanh')), (2, 6, 6)),
        'residual_free'  : (lambda: Residual(Activation('tanh'), Dropout(0.0)), (6,)),
    }


CASE_IDS = ['stack2d', 'residual2d', 'nested', 'residual_conv', 'stack_conv', 'residual_free']


def build_case(name, batch = 3):
    factory, shape = cases()[name]
    layer = factory()
    layer.build(shape)
    common.seed_params(layer.parameters(), 1234)
    rng = np.random.RandomState(4321)
    x   = 0.8 * rng.randn(batch, *shape)
    r   = rng.randn(batch, *tuple(layer.output_shape))
    return layer, x, r


# ------------------------------------------------------------------ AC-02

@pytest.mark.parametrize('backend_name', common.BACKENDS)
def test_ac02_stack_forward_is_the_chain_of_the_children(backend_name):
    """AC-02: Stack(f1, f2).forward(x) equals f2.forward(f1.forward(x)) computed by the test from the children, bit-for-bit."""
    from ztlearn.dl.layers import Stack, Dense
    common.need(backend_name)
    common.setup(backend_name)
    stack = Stack(Dense(6, activation = 'relu'), Dense(4))
    stack.build((5,))
    common.seed_params(stack.parameters(), 5)
    x = common.as_input(0.9 * np.random.RandomState(6).randn(3, 5))
    children = stack.sublayers()
    expected = x
    for child in children:
        expected = child.forward(expected, False)
    common.assert_equal(stack.forward(x), expected, 'stack')
    assert len(children) == 3


@pytest.mark.parametrize('backend_name', common.BACKENDS)
def test_ac02_residual_forward_is_input_plus_the_chain(backend_name):
    """AC-02: Residual(f1, f2).forward(x) equals x + f2.forward(f1.forward(x)), bit-for-bit."""
    from ztlearn.dl.layers import Residual, Dense
    common.need(backend_name)
    common.setup(backend_name)
    res = Residual(Dense(8, activation = 'tanh'), Dense(8))
    res.build((8,))
    common.seed_params(res.parameters(), 7)
    x = common.as_input(0.9 * np.random.RandomState(8).randn(3, 8))
    expected = x
    for child in res.sublayers():
        expected = child.forward(expected, False)
    common.assert_equal(res.forward(x), x + expected, 'residual')


def test_ac02_residual_forward_of_images_and_batch_of_one():
    """AC-02: the same formula holds for image inputs (N, C, H, W) with Conv2D children and for a batch of one."""
    common.setup()
    layer, x, _ = build_case('residual_conv', batch = 1)
    x = common.as_input(x)
    expected = x
    for child in layer.sublayers():
        expected = child.forward(expected, True)
    common.assert_equal(layer.forward(x, True), x + expected, 'residual_conv')


@pytest.mark.parametrize('kind', ['stack', 'residual'])
def test_ac02_training_reaches_a_dropout_child(kind):
    """AC-02: training reaches a Dropout(0.5) child: the output differs between training True and False and equals the formula with the child's stored mask."""
    from ztlearn.dl.layers import Stack, Residual, Dense, Dropout
    common.setup()
    cls   = Stack if kind == 'stack' else Residual
    layer = cls(Dense(10), Dropout(0.5))
    layer.build((10,))
    common.seed_params(layer.parameters(), 9)
    x    = common.as_input(np.random.RandomState(10).randn(6, 10))
    dense, dropout = layer.sublayers()
    off  = common.to_np(layer.forward(x, False))
    assert dropout.mask is None
    on   = common.to_np(layer.forward(x, True))
    mask = common.to_np(dropout.mask)
    assert mask is not None and 0 < np.count_nonzero(mask) < mask.size
    assert not np.array_equal(on, off)
    pre = common.to_np(dense.forward(x, False))
    chain_on  = pre * mask
    if kind == 'residual':
        assert np.array_equal(on,  common.to_np(x) + chain_on)
        assert np.array_equal(off, common.to_np(x) + pre)
    else:
        assert np.array_equal(on, chain_on)
        assert np.array_equal(off, pre)


def test_ac02_default_training_flag_is_false():
    """AC-02: forward(x) without a training argument does not train: a Dropout(0.5) child stays inactive."""
    from ztlearn.dl.layers import Residual, Dropout
    common.setup()
    layer = Residual(Dropout(0.5))
    layer.build((4,))
    x = common.as_input(np.ones((3, 4)))
    common.assert_equal(layer.forward(x), 2. * x, 'default training')


# ------------------------------------------------------------------ AC-03

@pytest.mark.parametrize('name', CASE_IDS)
def test_ac03_gradients_agree_with_central_differences(name):
    """AC-03: for each container, the input gradient and every parameter gradient of sum(forward(x) * R) agree with central differences within 1e-6; backward changes no parameter value."""
    common.setup()
    layer, x, r = build_case(name)
    params  = layer.parameters()
    before  = [common.to_np(p.value) for p in params]
    out     = layer.forward(common.as_input(x), True)
    assert common.to_np(out).shape == r.shape
    dx      = common.to_np(layer.backward(common.as_input(r)))
    grads   = [None if p.grad is None else common.to_np(p.grad) for p in params]
    for p, b in zip(params, before):
        assert np.array_equal(common.to_np(p.value), b), 'backward changed ' + p.name

    def loss():
        return float(np.sum(common.to_np(layer.forward(common.as_input(x), True)) * r))

    numeric_x = common.central_difference(loss, x)
    assert dx.shape == x.shape
    assert np.allclose(dx, numeric_x, rtol = 1e-6, atol = 1e-6), 'input gradient, max diff {:.3g}'.format(np.max(np.abs(dx - numeric_x)))
    for p, g in zip(params, grads):
        assert g is not None, p.name
        numeric = common.central_difference(loss, p.value)
        assert g.shape == numeric.shape
        assert np.allclose(g, numeric, rtol = 1e-6, atol = 1e-6), '{} max diff {:.3g}'.format(p.name, np.max(np.abs(g - numeric)))


def test_ac03_residual_input_gradient_is_grad_plus_the_chain_gradient():
    """AC-03 (4.2): Residual.backward(g) returns g + g_chain where g_chain is what the chain returns for g; Stack returns g_chain."""
    from ztlearn.dl.layers import Stack, Residual, Dense
    common.setup()
    rng = np.random.RandomState(31)
    x, g = rng.randn(4, 5), rng.randn(4, 5)
    res_layer, stack_layer = Residual(Dense(5, activation = 'tanh'), Dense(5)), Stack(Dense(5, activation = 'tanh'), Dense(5))
    for layer in (res_layer, stack_layer):
        layer.build((5,))
        common.seed_params(layer.parameters(), 32)
    stack_layer.forward(common.as_input(x), True)
    chain_grad = common.to_np(stack_layer.backward(common.as_input(g)))
    res_layer.forward(common.as_input(x), True)
    got = common.to_np(res_layer.backward(common.as_input(g)))
    assert np.allclose(got, g + chain_grad, rtol = 1e-12, atol = 1e-12)
    for a, b in zip(res_layer.parameters(), stack_layer.parameters()):
        assert np.allclose(common.to_np(a.grad), common.to_np(b.grad), rtol = 1e-12, atol = 1e-12)
