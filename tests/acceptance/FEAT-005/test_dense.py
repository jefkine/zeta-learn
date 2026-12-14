# -*- coding: utf-8 -*-
"""FEAT-005 AC-01 (Dense structure) and AC-02 (Dense on ranks 3 and 4: forward against a loop reference, backward against the closed form
and central differences, the gelu / softmax shorthand, tape against manual, torch against numpy)."""

import math

import numpy as np
import pytest

import f5common as common


def dense(units, shape, seed = 7, name = None):
    from ztlearn.dl.layers import Dense
    layer = Dense(units)
    layer.weight_initializer = 'he_uniform'
    if name:
        layer.name = name
    layer.build(tuple(shape))
    common.seed_layer(layer, seed)
    return layer


# ------------------------------------------------------------------ AC-01

@pytest.mark.parametrize('shape, kernel, output', [((3,), (3, 5), (5,)), ((7, 3), (3, 5), (7, 5)), ((2, 7, 3), (3, 5), (2, 7, 5))],
                         ids = ['length-1', 'length-2', 'length-3'])
def test_ac01_kernel_bias_and_output_shape_for_input_shapes_of_length_1_2_3(shape, kernel, output):
    """AC-01: Dense(5) built with an input_shape of length 1, 2, 3 has weights (D, 5), bias (1, 5) and output_shape input_shape[:-1] + (5,); names dense/weights and dense/bias."""
    from ztlearn.dl.layers import Dense
    common.setup('numpy', 'manual', 'float32')
    layer = Dense(5)
    layer.build(shape)
    params = layer.parameters()
    assert [p.name for p in params] == ['dense/weights', 'dense/bias']
    assert tuple(params[0].value.shape) == kernel
    assert tuple(params[1].value.shape) == (1, 5)
    assert tuple(layer.output_shape) == output
    assert tuple(layer.input_shape) == tuple(shape)


@pytest.mark.parametrize('backend_name', common.BACKENDS)
@pytest.mark.parametrize('dtype', common.DTYPES)
def test_ac01_parameters_follow_floatx_on_a_3d_shape(backend_name, dtype):
    """AC-01: parameters of a Dense built on a (T, D) shape are of dtype floatx on both backends."""
    common.setup(backend_name, 'manual', dtype)
    layer = dense(5, (7, 3))
    assert [common.dtype_name(p.value) for p in layer.parameters()] == [dtype, dtype]


def test_ac01_rebuild_with_another_shape_replaces_the_parameters():
    """AC-01: a second build with another shape gives new parameters of the new shapes (still two, same names) and the new output_shape, also when the rank changes."""
    from ztlearn.dl.layers import Dense
    common.setup('numpy', 'manual', 'float32')
    layer = Dense(5)
    layer.build((7, 3))
    layer.build((4, 6))
    assert [p.name for p in layer.parameters()] == ['dense/weights', 'dense/bias']
    assert tuple(layer.weights.value.shape) == (6, 5) and tuple(layer.bias.value.shape) == (1, 5)
    assert tuple(layer.output_shape) == (4, 5)
    layer.build((9,))
    assert tuple(layer.weights.value.shape) == (9, 5) and tuple(layer.output_shape) == (5,)
    layer.build((2, 3, 8))
    assert tuple(layer.weights.value.shape) == (8, 5) and tuple(layer.output_shape) == (2, 3, 5)
    assert len(layer.parameters()) == 2


def test_ac01_in_a_sequential_the_next_layer_is_built_from_the_3d_output_shape():
    """AC-01: Dense(5, input_shape = (7, 3)) then Dense(2) in a Sequential: parameter names dense_1/... and dense_2/..., second kernel (5, 2), output_shape (7, 2)."""
    from ztlearn.dl.layers import Dense
    from ztlearn.dl.models import Sequential
    common.setup('numpy', 'manual', 'float32')
    model = Sequential(init_method = 'he_uniform')
    model.add(Dense(5, input_shape = (7, 3)))
    model.add(Dense(2))
    assert [p.name for p in model.parameters()] == ['dense_1/weights', 'dense_1/bias', 'dense_2/weights', 'dense_2/bias']
    assert [tuple(p.value.shape) for p in model.parameters()] == [(3, 5), (1, 5), (5, 2), (1, 2)]
    assert tuple(model.layers[0].output_shape) == (7, 5) and tuple(model.layers[1].output_shape) == (7, 2)


def test_ac01_the_activation_shorthand_adds_an_activation_layer_with_the_3d_output_shape():
    """AC-01: Dense(5, activation = 'gelu', input_shape = (7, 3)) in a Sequential is followed by an Activation layer whose output_shape is (7, 5)."""
    from ztlearn.dl.layers import Dense, Activation
    from ztlearn.dl.models import Sequential
    common.setup('numpy', 'manual', 'float32')
    model = Sequential(init_method = 'he_uniform')
    model.add(Dense(5, activation = 'gelu', input_shape = (7, 3)))
    assert [type(l) for l in model.layers] == [Dense, Activation]
    assert tuple(model.layers[1].output_shape) == (7, 5)


# ------------------------------------------------------------------ AC-02: forward and backward on ranks 3 and 4

SHAPES = {'rank3': (2, 3, 4), 'rank4': (2, 3, 2, 4), 'batch1': (1, 3, 4), 'T1': (2, 1, 4), 'rank4-batch1-T1': (1, 1, 2, 4), 'rank2': (3, 4)}
UNITS  = 5


@pytest.mark.parametrize('case', sorted(SHAPES))
def test_ac02_forward_equals_the_loop_reference(case):
    """AC-02: float64 forward of Dense on inputs of rank 2, 3 and 4 (also batch 1, T = 1) equals the Python-loop reference x @ w + b within 1e-12."""
    shape = SHAPES[case]
    common.setup('numpy', 'manual', 'float64')
    layer = dense(UNITS, shape[1:])
    x     = common.gaussian(shape, 5)
    p     = common.param_arrays(layer)
    out   = common.forward_np(layer, x)
    assert out.shape == shape[:-1] + (UNITS,)
    common.assert_close(out, common.dense_forward_ref(x, p['dense/weights'], p['dense/bias']), 1e-12, case)


@pytest.mark.parametrize('case', sorted(SHAPES))
def test_ac02_backward_equals_the_closed_form(case):
    """AC-02: the input gradient, weights.grad and bias.grad of the hand-written backward equal the closed form of section 4 (X^T G, column sums of G, g @ w^T over the flattened rows) within 1e-10."""
    shape = SHAPES[case]
    common.setup('numpy', 'manual', 'float64')
    layer = dense(UNITS, shape[1:])
    x, r  = common.gaussian(shape, 5), common.gaussian(shape[:-1] + (UNITS,), 6)
    p     = common.param_arrays(layer)
    _, dx, pg = common.manual_pass(layer, x, r)
    rx, rw, rb = common.dense_backward_ref(x, r, p['dense/weights'])
    common.assert_close(dx, rx, 1e-10, 'dx')
    assert pg['dense/weights'].shape == (shape[-1], UNITS) and pg['dense/bias'].shape == (1, UNITS)
    common.assert_close(pg['dense/weights'], rw, 1e-10, 'weights.grad')
    common.assert_close(pg['dense/bias'], rb, 1e-10, 'bias.grad')


@pytest.mark.parametrize('case', ['rank3', 'rank4', 'T1'])
def test_ac02_backward_equals_central_differences(case):
    """AC-02: input, weights and bias gradients of Dense on rank 3 and 4 inputs agree with central differences of sum(forward(x) * r) within 1e-6."""
    shape = SHAPES[case]
    common.setup('numpy', 'manual', 'float64')
    layer = dense(UNITS, shape[1:])
    x, r  = common.gaussian(shape, 5), common.gaussian(shape[:-1] + (UNITS,), 6)
    _, dx, pg = common.manual_pass(layer, x, r)
    f = lambda v: float(np.sum(common.forward_np(layer, v) * r))
    common.assert_close(dx, common.fd_grad(f, x), 1e-6, 'dx vs fd')
    for p in layer.parameters():
        original = common.to_np(p.value)
        def probe(v, p = p):
            p.value[...] = v
            return f(x)
        num = common.fd_grad(probe, original)
        p.value[...] = original
        common.assert_close(pg[common.short(p)], num, 1e-6, p.name + ' vs fd')


@pytest.mark.parametrize('act', ['gelu', 'softmax'])
def test_ac02_the_activation_shorthand_on_3d_input_gives_the_reference_values(act):
    """AC-02: a Sequential with Dense(5, activation = 'gelu' / 'softmax') on (3, 4) sequences gives the reference values: gelu(x @ w + b) elementwise, softmax over the last axis with the maximum taken out (gelu: the gradient through the model also equals central differences within 1e-6)."""
    from ztlearn.dl.layers import Dense
    from ztlearn.dl.models import Sequential
    common.setup('numpy', 'manual', 'float64')
    model = Sequential(init_method = 'he_uniform')
    model.add(Dense(5, activation = act, input_shape = (3, 4)))
    common.seed_layer(model.layers[0], 9)
    x = common.gaussian((2, 3, 4), 8)
    p = common.param_arrays(model.layers[0])
    z = common.dense_forward_ref(x, p['dense_1/weights'], p['dense_1/bias'])
    if act == 'gelu':
        ref = np.array([v * 0.5 * (1.0 + math.erf(v / math.sqrt(2.0))) for v in z.ravel().tolist()]).reshape(z.shape)
    else:
        rows = z.reshape(-1, UNITS).tolist()
        out  = []
        for row in rows:
            m = max(row)
            e = [math.exp(v - m) for v in row]
            s = math.fsum(e)
            out.append([v / s for v in e])
        ref = np.array(out).reshape(z.shape)
    out = common.to_np(model.forward(common.as_input(x), True))
    common.assert_close(out, ref, 1e-12, act)
    if act == 'gelu':
        r  = common.gaussian(z.shape, 10)
        dx = common.to_np(model.backward(common.as_input(r)))
        common.assert_close(dx, common.fd_grad(lambda v: float(np.sum(common.to_np(model.forward(common.as_input(v), True)) * r)), x), 1e-6, 'dx')


def test_ac02_dense_works_inside_stack_and_residual_on_3d_input():
    """AC-02: Residual(Dense(4, activation = 'tanh'), Dense(4)) built for (3, 4) gives x + dense_2(tanh(dense_1(x))) within 1e-12, and its input gradient equals central differences within 1e-6."""
    from ztlearn.dl.layers import Residual, Stack, Dense
    common.setup('numpy', 'manual', 'float64')
    block = Residual(Dense(4, activation = 'tanh'), Dense(4))
    block.name = 'residual'
    block.build((3, 4))
    common.seed_layer(block, 3)
    x = common.gaussian((2, 3, 4), 12)
    p = common.param_arrays(block)
    h = common.dense_forward_ref(x, p['dense_1/weights'], p['dense_1/bias'])
    h = np.array([math.tanh(v) for v in h.ravel().tolist()]).reshape(h.shape)
    ref = x + common.dense_forward_ref(h, p['dense_2/weights'], p['dense_2/bias'])
    common.assert_close(common.forward_np(block, x), ref, 1e-12, 'residual')
    r = common.gaussian(x.shape, 13)
    _, dx, _ = common.manual_pass(block, x, r)
    common.assert_close(dx, common.fd_grad(lambda v: float(np.sum(common.forward_np(block, v) * r)), x), 1e-6, 'dx')
    stack = Stack(Dense(5, activation = 'tanh'), Dense(2))
    stack.build((3, 4))
    assert tuple(stack.output_shape) == (3, 2)
    assert common.forward_np(stack, x).shape == (2, 3, 2)


@pytest.mark.parametrize('backend_name', common.BACKENDS)
def test_ac02_frozen_dense_on_3d_input_returns_the_input_gradient_and_sets_no_parameter_gradient(backend_name):
    """AC-02: a frozen Dense on rank 3 input returns the same input gradient as a trainable one (within 1e-12) and leaves both parameter gradients as None."""
    common.setup(backend_name, 'manual', 'float64')
    live, frozen = dense(UNITS, (3, 4)), dense(UNITS, (3, 4))
    frozen.trainable = False
    x, r = common.gaussian((2, 3, 4), 5), common.gaussian((2, 3, UNITS), 6)
    _, dx_live, pg_live = common.manual_pass(live, x, r)
    _, dx_frozen, pg_frozen = common.manual_pass(frozen, x, r)
    common.assert_close(dx_frozen, dx_live, 1e-12, 'dx')
    assert all(g is None for g in pg_frozen.values())
    assert all(g is not None for g in pg_live.values())


def test_ac02_rebuilt_dense_runs_on_the_new_shape():
    """AC-02: after a rebuild with another shape the layer's forward and backward work on the new shape and equal the reference."""
    from ztlearn.dl.layers import Dense
    common.setup('numpy', 'manual', 'float64')
    layer = Dense(UNITS)
    layer.build((3, 4))
    layer.build((2, 6))
    common.seed_layer(layer, 4)
    x, r = common.gaussian((3, 2, 6), 5), common.gaussian((3, 2, UNITS), 6)
    p = common.param_arrays(layer)
    out, dx, pg = common.manual_pass(layer, x, r)
    common.assert_close(out, common.dense_forward_ref(x, p['dense/weights'], p['dense/bias']), 1e-12)
    common.assert_close(dx, common.dense_backward_ref(x, r, p['dense/weights'])[0], 1e-10)
    common.assert_close(pg['dense/weights'], common.dense_backward_ref(x, r, p['dense/weights'])[1], 1e-10)


# ------------------------------------------------------------------ AC-02: modes and backends

@pytest.mark.parametrize('case', ['rank3', 'rank4', 'batch1', 'T1'])
def test_ac02_tape_gradients_equal_manual_gradients(case):
    """AC-02: on numpy (float64) the tape gradients of Dense (input and both parameters) equal the hand-written backward's within 1e-8."""
    shape = SHAPES[case]
    common.setup('numpy', 'manual', 'float64')
    layer = dense(UNITS, shape[1:])
    x, r  = common.gaussian(shape, 5), common.gaussian(shape[:-1] + (UNITS,), 6)
    out_m, dx_m, pg_m = common.manual_pass(layer, x, r)
    common.setup('numpy', 'auto', 'float64')
    out_a, dx_a, pg_a = common.auto_pass(layer, x, r, 'numpy')
    common.assert_close(out_a, out_m, 1e-10, 'forward')
    common.assert_close(dx_a, dx_m, 1e-8, 'dx')
    for n in pg_m:
        common.assert_close(pg_a[n], pg_m[n], 1e-8, n)


@pytest.mark.parametrize('mode', ['manual', 'auto'])
@pytest.mark.parametrize('case', ['rank3', 'rank4'])
def test_ac02_torch_forward_and_gradients_equal_numpy(case, mode):
    """AC-02: on torch (float64) the forward output, input gradient and parameter gradients, in manual and in auto mode, equal numpy's (manual) from the same weights within 1e-8."""
    shape = SHAPES[case]
    common.setup('numpy', 'manual', 'float64')
    ref_layer = dense(UNITS, shape[1:])
    x, r = common.gaussian(shape, 5), common.gaussian(shape[:-1] + (UNITS,), 6)
    out_n, dx_n, pg_n = common.manual_pass(ref_layer, x, r)
    common.setup('torch', mode, 'float64')
    layer = dense(UNITS, shape[1:])
    out, dx, pg = common.pass_for(mode, layer, x, r, 'torch')
    common.assert_close(out, out_n, 1e-8, 'forward')
    common.assert_close(dx, dx_n, 1e-8, 'dx')
    for n in pg_n:
        common.assert_close(pg[n], pg_n[n], 1e-8, n)
