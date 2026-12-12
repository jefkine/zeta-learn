# -*- coding: utf-8 -*-
"""REFAC-006 AC-04, AC-05, AC-10: backend functions with traced values in auto mode."""

import numpy as np
import pytest

import a6common as common


@pytest.fixture
def auto(f64):
    common.set_mode('auto')
    from ztlearn import autodiff
    return autodiff


def U(shape, lo = -1., hi = 1., seed = 1):
    return np.random.RandomState(seed).uniform(lo, hi, shape)


def away_from(shape, points, gap = 0.1, seed = 3):
    """ values near the centres of the intervals between the points, never within gap of a point """
    rng  = np.random.RandomState(seed)
    base = rng.choice([p + 0.4 for p in points] + [points[0] - 0.4], size = shape)
    return base + rng.uniform(-0.05, 0.05, shape)


def distinct(shape, seed = 4):
    """ distinct values with gaps of at least 0.3 (no ties for max and min) """
    n = int(np.prod(shape))
    return (np.random.RandomState(seed).permutation(n) * 0.3 - 0.1 * n).reshape(shape)


def sign_split(shape, lo, hi, seed):
    rng = np.random.RandomState(seed)
    return rng.choice([-1., 1.], size = shape) * rng.uniform(lo, hi, shape)


def apart(shape, seed):
    """ pair (a, b) whose entries differ by at least 0.2 """
    rng = np.random.RandomState(seed)
    a   = rng.uniform(-1, 1, shape)
    return a, a + rng.choice([-1., 1.], size = shape) * rng.uniform(0.2, 1., shape)


# ------------------------------------------------------------------ AC-04: the table of cases

CASES = {}

def case(name, fn, *arrays):
    CASES[name] = (fn, arrays)

def b(name):
    """ the backend function of that name, looked up when the case runs """
    def call(*args, **kwargs):
        from ztlearn import backend as B
        return getattr(B, name)(*args, **kwargs)
    return call

A34, A4, A31, A14 = U((3, 4), seed = 1), U((4,), seed = 2), U((3, 1), seed = 3), U((1, 4), seed = 4)
P34, P4, P31, P14 = (U(s, 0.5, 2., seed = i) for i, s in enumerate([(3, 4), (4,), (3, 1), (1, 4)]))
N34, N4 = sign_split((3, 4), 0.5, 2., 5), sign_split((4,), 0.5, 2., 6)

for fname in ('add', 'subtract', 'multiply'):
    case(fname + '_same',       b(fname), A34, U((3, 4), seed = 9))
    case(fname + '_row',        b(fname), A34, A4)
    case(fname + '_col_row',    b(fname), A31, A14)
    case(fname + '_scalar_arr', b(fname), A34, np.array(1.5))
case('divide_same',     b('divide'), A34, N34)
case('divide_row',      b('divide'), A34, N4)
case('divide_col_row',  b('divide'), A31, P14)

case('exp',        b('exp'),        A34)
case('log',        b('log'),        P34)
case('sqrt',       b('sqrt'),       P34)
case('square',     b('square'),     A34)
case('abs',        b('abs'),        N34)
case('tanh',       b('tanh'),       A34)
case('reciprocal', b('reciprocal'), N34)
case('expm1',      b('expm1'),      A34)
case('logaddexp_same', b('logaddexp'), A34, U((3, 4), seed = 8))
case('logaddexp_row',  b('logaddexp'), A34, A4)

_ma, _mb = apart((3, 4), 11)
case('maximum_same', b('maximum'), _ma, _mb)
case('minimum_same', b('minimum'), _ma, _mb)
_row_y = np.array([0.2, -0.3, 0.5, 0.0])
_row_a = _row_y + np.random.RandomState(18).choice([-1., 1.], size = (3, 4)) * np.random.RandomState(19).uniform(0.15, 1., (3, 4))
case('maximum_row',  b('maximum'), _row_a, _row_y)
case('minimum_row',  b('minimum'), _row_a, _row_y)

_clip_x = np.random.RandomState(12).choice([-1.2, -0.8, -0.2, 0.2, 0.8, 1.2], size = (3, 4)) + np.random.RandomState(13).uniform(-0.05, 0.05, (3, 4))
case('clip_both', lambda x: b('clip')(x, -0.5, 0.5), _clip_x)
case('clip_min',  lambda x: b('clip')(x, min = -0.5), _clip_x)
case('clip_max',  lambda x: b('clip')(x, max = 0.5), _clip_x)

_cond = np.random.RandomState(14).rand(3, 4) > 0.5
case('where_both',   lambda x, y: b('where')(_cond, x, y), A34, U((3, 4), seed = 15))
case('where_row',    lambda x, y: b('where')(_cond, x, y), A34, A4)
case('where_scalar', lambda x: b('where')(_cond, x, 0.0), A34)

case('power_arrays',         b('power'), P34, U((3, 4), -1., 2., seed = 16))
case('power_row_exponent',   b('power'), P34, U((4,), -1., 2., seed = 17))
case('power_scalar_exp',     lambda x: b('power')(x, 2.5), P34)
case('power_integer_exp',    lambda x: b('power')(x, 3), A34)
case('power_scalar_base',    lambda e: b('power')(np.full((3, 4), 1.7), e), A34)

AXES = [None, 0, 1, -1, (0, 1)]
for fname in ('sum', 'mean', 'var', 'std', 'max', 'min'):
    x = distinct((3, 4)) if fname in ('max', 'min') else A34
    for axis in AXES:
        for keep in (False, True):
            case('{}_axis{}_keep{}'.format(fname, axis, keep), lambda v, f = fname, a = axis, k = keep: b(f)(v, axis = a, keepdims = k), x)
    x3 = distinct((3, 4, 2)) if fname in ('max', 'min') else U((3, 4, 2), seed = 20)
    case(fname + '_3d_axes02', lambda v, f = fname: b(f)(v, axis = (0, 2)), x3)
    case(fname + '_3d_axis1',  lambda v, f = fname: b(f)(v, axis = 1, keepdims = True), x3)
    case(fname + '_default',   lambda v, f = fname: b(f)(v), x)

case('matmul_2d_2d',  b('matmul'), A34, U((4, 2), seed = 21))
case('matmul_2d_1d',  b('matmul'), A34, A4)
case('matmul_1d_2d',  b('matmul'), A4, U((4, 2), seed = 22))
case('matmul_1d_1d',  b('matmul'), A4, U((4,), seed = 23))
case('matmul_3d_3d',  b('matmul'), U((2, 3, 4), seed = 24), U((2, 4, 2), seed = 25))
case('matmul_3d_2d',  b('matmul'), U((2, 3, 4), seed = 26), U((4, 2), seed = 27))

case('transpose_default', b('transpose'), A34)
case('transpose_axes',    lambda x: b('transpose')(x, (2, 0, 1)), U((2, 3, 4), seed = 28))
case('tensordot_2',       b('tensordot'), U((3, 4), seed = 29), U((3, 4), seed = 30))
case('tensordot_1',       lambda x, y: b('tensordot')(x, y, axes = 1), U((3, 4), seed = 31), U((4, 2), seed = 32))
case('tensordot_pairs',   lambda x, y: b('tensordot')(x, y, axes = ([1], [0])), U((3, 4), seed = 33), U((4, 5), seed = 34))
case('tensordot_pairs3',  lambda x, y: b('tensordot')(x, y, axes = ([0, 2], [1, 0])), U((3, 2, 4), seed = 35), U((4, 3, 2), seed = 36))

case('reshape',          lambda x: b('reshape')(x, (4, 3)), A34)
case('reshape_infer',    lambda x: b('reshape')(x, (-1, 2)), A34)
case('concatenate_0',    lambda x, y: b('concatenate')([x, y], axis = 0), A34, U((2, 4), seed = 37))
case('concatenate_1',    lambda x, y: b('concatenate')([x, y], axis = 1), A34, U((3, 2), seed = 38))
case('concatenate_mix',  lambda x: b('concatenate')([x, np.ones((1, 4))], axis = 0), A34)
case('stack_0',          lambda x, y: b('stack')([x, y], axis = 0), A34, U((3, 4), seed = 39))
case('stack_last',       lambda x, y: b('stack')([x, y], axis = -1), A34, U((3, 4), seed = 40))
case('repeat_none',      lambda x: b('repeat')(x, 2), A34)
case('repeat_axis0',     lambda x: b('repeat')(x, 3, axis = 0), A34)
case('repeat_axis1',     lambda x: b('repeat')(x, 2, axis = 1), A34)
case('repeat_array',     lambda x: b('repeat')(x, [1, 2, 3], axis = 0), A34)
case('pad_zero',         lambda x: b('pad')(x, ((1, 2), (0, 1))), A34)
case('pad_constant',     lambda x: b('pad')(x, ((1, 0), (2, 1)), constant_values = 3.0), A34)
case('pad_4d',           lambda x: b('pad')(x, ((0, 0), (0, 0), (1, 1), (2, 2))), U((2, 1, 3, 3), seed = 41))
case('expand_dims_0',    lambda x: b('expand_dims')(x, 0), A34)
case('expand_dims_last', lambda x: b('expand_dims')(x, -1), A34)
case('squeeze_all',      lambda x: b('squeeze')(x), U((3, 1, 4, 1), seed = 42))
case('squeeze_axis',     lambda x: b('squeeze')(x, axis = 1), U((3, 1, 4), seed = 43))

case('index_update_array',  lambda x: b('index_update')(x, (slice(None), 0), 1.5), A34)
case('index_update_values', lambda v: b('index_update')(np.zeros((3, 4)), (slice(None), 0), v), U((3,), seed = 44))
case('index_update_both',   lambda x, v: b('index_update')(x, (slice(None), 1), v), A34, U((3,), seed = 45))
case('index_update_rows',   lambda x, v: b('index_update')(x, np.array([0, 2]), v), A34, U((2, 4), seed = 46))
case('index_update_bcast',  lambda x, v: b('index_update')(x, (slice(0, 2), slice(None)), v), A34, U((4,), seed = 47))

case('astype_float64', lambda x: b('astype')(x, 'float64'), A34)
case('copy',           b('copy'), A34)
case('asarray',        b('asarray'), A34)


@pytest.mark.parametrize('name', sorted(CASES))
def test_ac04_function_gradient_matches_finite_differences(auto, name):
    """AC-04: the tape gradient of B.sum(f(...) * r) agrees with central finite differences within 1e-6 absolute."""
    fn, arrays = CASES[name]
    common.check_function(fn, arrays)


def test_ac04_table_covers_every_listed_function():
    """Guard: every differentiable function named in 4.3 (primitives excepted) appears in the table."""
    listed = ['add', 'subtract', 'multiply', 'divide', 'exp', 'log', 'sqrt', 'square', 'abs', 'maximum', 'minimum', 'clip',
              'where', 'tanh', 'power', 'reciprocal', 'expm1', 'logaddexp', 'sum', 'mean', 'var', 'std', 'max', 'min',
              'matmul', 'transpose', 'tensordot', 'reshape', 'concatenate', 'stack', 'repeat', 'pad', 'expand_dims',
              'squeeze', 'index_update', 'astype', 'copy', 'asarray']
    for name in listed:
        assert any(key.startswith(name) for key in CASES), name


def test_ac04_ties_use_a_valid_subgradient(auto):
    """4.3: max, min, maximum, minimum, abs and clip at ties or kinks give a valid subgradient: finite, shaped like
    the input, and for max the gradient is a distribution over the tied entries or one of them (sums to the
    upstream gradient)."""
    from ztlearn import backend as B
    x = np.array([[1., 1., 0.], [0., -2., 2.]])
    g = common.tape_grads(lambda v: B.sum(B.max(v, axis = 1)), [x])[0]
    assert np.allclose(g.sum(axis = 1), 1.0) and np.all(g >= 0)
    g = common.tape_grads(lambda v: B.sum(B.min(v, axis = 1)), [x])[0]
    assert np.allclose(g.sum(axis = 1), 1.0) and np.all(g >= 0)
    g = common.tape_grads(lambda v: B.sum(B.abs(v)), [x])[0]
    assert np.all(np.abs(g) <= 1.0) and np.allclose(g[x != 0], np.sign(x[x != 0]))
    g = common.tape_grads(lambda v: B.sum(B.maximum(v, 1.0)), [x])[0]
    assert np.all((g >= 0) & (g <= 1)) and g[0, 2] == 0 and g[1, 2] == 1
    g = common.tape_grads(lambda v: B.sum(B.clip(v, -2., 1.)), [x])[0]
    assert np.all((g >= 0) & (g <= 1)) and g[0, 2] == 1.0 and g[1, 0] == 1.0 and g[1, 2] == 0.0


# ------------------------------------------------------------------ AC-05: network primitives

def check_primitive(fwd, plain_inputs, make_call, backward_of, tape_idx, atol_fd = 1e-6, atol_prim = 1e-10):
    """ shared checker. make_call(*arrays) returns the (output, cache) of the forward primitive;
    backward_of(r, cache) returns the tuple of matching backward primitive results (one per array in order) """
    from ztlearn import backend as B
    from ztlearn import autodiff
    arrays        = [np.array(a, dtype = np.float64, copy = True) for a in plain_inputs]
    out, cache    = make_call(*arrays)
    assert common.is_plain(out)
    r             = np.random.RandomState(77).uniform(-1., 1., out.shape)
    primitive     = backward_of(r, cache)

    variables = [autodiff.Variable(a.copy()) if i in tape_idx else a for i, a in enumerate(arrays)]
    with autodiff.record():
        tout, _ = make_call(*variables)
        assert isinstance(tout, autodiff.Variable)
        s = B.sum(tout * r)
    targets = [v for i, v in enumerate(variables) if i in tape_idx]
    autodiff.backward(s, targets)

    for k, i in enumerate(sorted(tape_idx)):
        g = variables[i].grad
        assert common.is_plain(g) and g.shape == arrays[i].shape

        def scalar(value, i = i):
            args    = list(arrays)
            args[i] = value
            return float(np.sum(make_call(*args)[0] * r))

        assert np.allclose(g, common.fd_grad(scalar, arrays[i]), rtol = 0, atol = atol_fd), 'finite differences, argument {}'.format(i)
        assert np.allclose(g, primitive[i], rtol = 0, atol = atol_prim), 'backward primitive, argument {}'.format(i)


CONV_X = U((2, 2, 7, 6), seed = 51)
CONV_W = U((3, 2, 3, 3), seed = 52)
CONV_B = U((3, 1), seed = 53)


@pytest.mark.parametrize('strides', [(1, 1), (2, 1)])
@pytest.mark.parametrize('padding', ['same', 'valid'])
@pytest.mark.parametrize('traced', ['all', 'weights_only', 'inputs_only'])
def test_ac05_conv2d_forward(auto, strides, padding, traced):
    """AC-05: conv2d_forward gradients for inputs, weights and bias agree with finite differences within 1e-6
    and with conv2d_backward within 1e-10."""
    from ztlearn import backend as B
    idx = {'all': {0, 1, 2}, 'weights_only': {1}, 'inputs_only': {0}}[traced]
    check_primitive('conv2d_forward', [CONV_X, CONV_W, CONV_B],
                    lambda x, w, bias: B.conv2d_forward(x, w, bias, strides, padding),
                    lambda r, cache: B.conv2d_backward(r, cache), idx)


@pytest.mark.parametrize('pool, strides, padding', [((2, 2), (1, 1), 'valid'), ((2, 2), (2, 2), 'valid'),
                                                    ((2, 2), (1, 1), 'same'), ((3, 3), (1, 1), 'valid'),
                                                    ((2, 2), (2, 2), 'same')])
def test_ac05_max_pool2d_forward(auto, pool, strides, padding):
    """AC-05: max_pool2d_forward gradient agrees with finite differences and with max_pool2d_backward."""
    from ztlearn import backend as B
    x = distinct((2, 2, 6, 6), seed = 54) / 10.
    check_primitive('max_pool2d_forward', [x],
                    lambda v: B.max_pool2d_forward(v, pool, strides, padding),
                    lambda r, cache: (B.max_pool2d_backward(r, cache),), {0})


@pytest.mark.parametrize('pool, strides, padding', [((2, 2), (1, 1), 'valid'), ((2, 2), (2, 2), 'valid'),
                                                    ((2, 2), (1, 1), 'same'), ((3, 3), (1, 1), 'valid')])
def test_ac05_avg_pool2d_forward(auto, pool, strides, padding):
    """AC-05: avg_pool2d_forward gradient agrees with finite differences and with avg_pool2d_backward."""
    from ztlearn import backend as B
    x = U((2, 2, 6, 6), seed = 55)
    check_primitive('avg_pool2d_forward', [x],
                    lambda v: B.avg_pool2d_forward(v, pool, strides, padding),
                    lambda r, cache: (B.avg_pool2d_backward(r, cache),), {0})


def test_ac05_max_pool_ties_go_to_the_first_maximum(auto):
    """4.3: max pooling keeps the first-maximum rule of its backward primitive (a window of equal values)."""
    from ztlearn import backend as B
    from ztlearn import autodiff
    x = np.ones((1, 1, 2, 2))
    v = autodiff.Variable(x)
    with autodiff.record():
        out, cache = B.max_pool2d_forward(v, (2, 2), (1, 1), 'valid')
        s = B.sum(out * 3.0)
    autodiff.backward(s, [v])
    _, plain_cache = B.max_pool2d_forward(x, (2, 2), (1, 1), 'valid')
    assert np.array_equal(v.grad, B.max_pool2d_backward(np.full((1, 1, 1, 1), 3.0), plain_cache))
    assert np.array_equal(v.grad, np.array([[[[3., 0.], [0., 0.]]]]))


def test_ac05_embedding_lookup(auto):
    """AC-05: embedding_lookup gradient in the weights agrees with finite differences and with embedding_backward;
    a row used several times receives the sum."""
    from ztlearn import backend as B
    from ztlearn import autodiff
    weights = U((7, 3), seed = 56)
    indices = np.array([[1, 2, 2], [0, 6, 1]])
    out     = B.embedding_lookup(weights, indices)
    r       = np.random.RandomState(57).uniform(-1., 1., out.shape)
    v       = autodiff.Variable(weights.copy())
    with autodiff.record():
        tout = B.embedding_lookup(v, indices)
        assert isinstance(tout, autodiff.Variable)
        s = B.sum(tout * r)
    autodiff.backward(s, [v])
    assert common.is_plain(v.grad) and v.grad.shape == weights.shape
    assert np.allclose(v.grad, B.embedding_backward(r, indices, 7), rtol = 0, atol = 1e-10)
    num = common.fd_grad(lambda w: float(np.sum(B.embedding_lookup(w, indices) * r)), weights)
    assert np.allclose(v.grad, num, rtol = 0, atol = 1e-6)
    assert np.allclose(v.grad[2], r[0, 1] + r[0, 2])
    assert np.array_equal(v.grad[3], np.zeros(3))


# ------------------------------------------------------------------ AC-10

PLAIN_CALLS = {
    'add'          : lambda B, a: B.add(a, 2.0),
    'multiply'     : lambda B, a: B.multiply(a, a),
    'tanh'         : lambda B, a: B.tanh(a),
    'exp'          : lambda B, a: B.exp(a),
    'sum_axis'     : lambda B, a: B.sum(a, axis = 1, keepdims = True),
    'mean'         : lambda B, a: B.mean(a),
    'var'          : lambda B, a: B.var(a, axis = 0),
    'max'          : lambda B, a: B.max(a, axis = 1),
    'matmul'       : lambda B, a: B.matmul(a, B.transpose(a)),
    'transpose'    : lambda B, a: B.transpose(a),
    'reshape'      : lambda B, a: B.reshape(a, (4, 3)),
    'concatenate'  : lambda B, a: B.concatenate([a, a], axis = 0),
    'stack'        : lambda B, a: B.stack([a, a]),
    'where'        : lambda B, a: B.where(a > 0, a, 0.0),
    'clip'         : lambda B, a: B.clip(a, -0.5, 0.5),
    'pad'          : lambda B, a: B.pad(a, ((1, 1), (0, 0))),
    'index_update' : lambda B, a: B.index_update(a, (0, 0), 5.0),
    'astype'       : lambda B, a: B.astype(a, 'float32'),
    'copy'         : lambda B, a: B.copy(a),
    'asarray'      : lambda B, a: B.asarray(a),
    'power'        : lambda B, a: B.power(B.abs(a) + 0.5, 1.5),
    'conv2d'       : lambda B, a: B.conv2d_forward(B.reshape(a, (1, 1, 3, 4)), B.reshape(a[:2, :2], (1, 1, 2, 2)), B.zeros((1, 1)), (1, 1), 'valid')[0],
    'max_pool'     : lambda B, a: B.max_pool2d_forward(B.reshape(a, (1, 1, 3, 4)), (2, 2), (1, 1), 'valid')[0],
    'avg_pool'     : lambda B, a: B.avg_pool2d_forward(B.reshape(a, (1, 1, 3, 4)), (2, 2), (1, 1), 'valid')[0],
    'embedding'    : lambda B, a: B.embedding_lookup(a, np.array([0, 2, 2])),
    'shape'        : lambda B, a: B.shape(a),
    'argmax'       : lambda B, a: B.argmax(a, axis = 1),
    'zeros_like'   : lambda B, a: B.zeros_like(a),
}


@pytest.mark.parametrize('name', sorted(PLAIN_CALLS))
def test_ac10_plain_arguments_give_the_manual_result_and_no_variable(auto, name):
    """AC-10: plain arguments give a plain result of the same type, dtype and value as in manual mode, in or
    outside a record, and create no Variable."""
    from ztlearn import backend as B
    a = U((3, 4), seed = 60)
    common.set_mode('manual')
    expected = PLAIN_CALLS[name](B, a.copy())
    common.set_mode('auto')
    with common.VariableCounter() as counter:
        outside = PLAIN_CALLS[name](B, a.copy())
        with auto.record():
            inside = PLAIN_CALLS[name](B, a.copy())
    assert counter.count == 0
    for got in (outside, inside):
        assert type(got) is type(expected)
        if isinstance(expected, np.ndarray):
            assert common.same_exactly(got, expected)
        else:
            assert got == expected


INFO = {
    'shape'         : lambda B, v: B.shape(v),
    'dtype'         : lambda B, v: B.dtype(v),
    'ndim'          : lambda B, v: B.ndim(v),
    'size'          : lambda B, v: B.size(v),
    'argmax'        : lambda B, v: B.argmax(v, axis = 1),
    'argmax_flat'   : lambda B, v: B.argmax(v),
    'argmin'        : lambda B, v: B.argmin(v, axis = 0),
    'any'           : lambda B, v: B.any(v > 0.5),
    'all'           : lambda B, v: B.all(v > -5.0),
    'count_nonzero' : lambda B, v: B.count_nonzero(v > 0),
    'nonzero'       : lambda B, v: B.nonzero(v > 0),
    'sign'          : lambda B, v: B.sign(v),
    'zeros_like'    : lambda B, v: B.zeros_like(v),
    'ones_like'     : lambda B, v: B.ones_like(v),
    'to_numpy'      : lambda B, v: B.to_numpy(v),
    'tolist'        : lambda B, v: B.tolist(v),
}

# comparisons give plain boolean arrays, so these functions are given a Variable directly in the next table
INFO_DIRECT = {
    'any_direct'           : lambda B, v: B.any(v),
    'all_direct'           : lambda B, v: B.all(v),
    'count_nonzero_direct' : lambda B, v: B.count_nonzero(v),
    'nonzero_direct'       : lambda B, v: B.nonzero(v),
}


def _same_info(got, expected):
    from ztlearn import autodiff
    assert not isinstance(got, autodiff.Variable)
    if isinstance(expected, tuple):
        assert isinstance(got, tuple) and len(got) == len(expected)
        for g, e in zip(got, expected):
            _same_info(g, e)
    elif isinstance(expected, np.ndarray):
        assert isinstance(got, np.ndarray) and common.same_exactly(got, expected)
    else:
        assert got == expected and type(got) is type(expected)


@pytest.mark.parametrize('inside', [False, True])
@pytest.mark.parametrize('name', sorted(INFO))
def test_ac10_information_functions_return_plain_results(auto, name, inside):
    """AC-10: each information function given a Variable returns what it returns for its value, as a plain result."""
    from ztlearn import backend as B
    a        = U((3, 4), seed = 61)
    expected = INFO[name](B, a)
    v        = auto.Variable(a.copy())
    if inside:
        with auto.record():
            got = INFO[name](B, v)
    else:
        got = INFO[name](B, v)
    _same_info(got, expected)


@pytest.mark.parametrize('name', sorted(INFO_DIRECT))
def test_ac10_information_functions_given_a_variable_directly(auto, name):
    """AC-10: any, all, count_nonzero and nonzero given a (float) Variable directly give plain results."""
    from ztlearn import backend as B
    a        = U((3, 4), seed = 62)
    expected = INFO_DIRECT[name](B, a)
    v        = auto.Variable(a.copy())
    with auto.record():
        got = INFO_DIRECT[name](B, v)
    _same_info(got, expected)


def test_ac10_information_functions_create_no_variable(auto):
    """AC-10: information functions on a Variable create no new Variable."""
    from ztlearn import backend as B
    v = auto.Variable(U((3, 4), seed = 63))
    with common.VariableCounter() as counter:
        with auto.record():
            for name in INFO:
                INFO[name](B, v)
    assert counter.count == 0


@pytest.mark.parametrize('name, call', [('round',      lambda B, v: B.round(v)),
                                        ('round',      lambda B, v: B.round(v, 2)),
                                        ('linalg_inv', lambda B, v: B.linalg_inv(v))])
def test_ac10_functions_without_a_rule_raise_not_implemented(auto, name, call):
    """AC-10: B.round and B.linalg_inv given a Variable in a record raise NotImplementedError naming the function."""
    from ztlearn import backend as B
    v = auto.Variable(np.array([[2., 0.5], [0.3, 1.5]]))
    with auto.record():
        with pytest.raises(NotImplementedError) as info:
            call(B, v)
    assert name in str(info.value)


def common_inplace():
    import re
    from ztlearn.backend import numpy_backend
    with open(numpy_backend.__file__, encoding = 'utf-8') as f:
        text = f.read()
    names = {'iadd', 'isub', 'imul'}
    m = re.search(r'#\s*in-place-or-return[^\n]*\n(.*?)\n\s*\n', text, re.S)
    if m:
        names |= set(re.findall(r"'(\w+)'", m.group(1)))
    return sorted(names)


def test_ac10_inplace_group_is_found():
    """Guard: the in-place-or-return group has the 13 names of the backend plus iadd, isub, imul among them."""
    names = common_inplace()
    assert len(names) >= 13 and 'iadd' in names and 'maximum_into' in names and 'iaddscaled' in names


def _inplace_params():
    import inspect
    from ztlearn.backend import numpy_backend
    out = []
    for name in common_inplace():
        for position in range(len(inspect.signature(getattr(numpy_backend, name)).parameters)):
            out.append((name, position))
    return out


@pytest.mark.parametrize('name, position', _inplace_params())
def test_ac10_inplace_functions_given_a_variable_raise_type_error(auto, name, position):
    """AC-10: the in-place-or-return functions given a Variable raise TypeError (in whatever position it is given)."""
    import inspect
    from ztlearn import backend as B
    from ztlearn.backend import numpy_backend
    n_args = len(inspect.signature(getattr(numpy_backend, name)).parameters)
    args = [np.ones(3) * (k + 2.0) for k in range(n_args)]
    if name == 'iaddscaled':
        args[2] = 0.5
    args[position] = auto.Variable(np.ones(3) * 2.0) if not (name == 'iaddscaled' and position == 2) else auto.Variable(np.array(0.5))
    with auto.record():
        with pytest.raises(TypeError):
            getattr(B, name)(*args)


def test_ac10_iadd_given_a_variable_raises_type_error_outside_a_record(auto):
    """AC-10: B.iadd given a Variable raises TypeError (the example named in the criterion)."""
    from ztlearn import backend as B
    v = auto.Variable(np.ones(3))
    with auto.record():
        with pytest.raises(TypeError):
            B.iadd(v, 1.0)


def test_ac10_inplace_functions_work_on_plain_arrays_in_auto_mode(auto):
    """AC-10: with plain arguments the in-place functions keep working in auto mode (the optimizer step needs them)."""
    from ztlearn import backend as B
    x = np.ones(3)
    r = B.iadd(x, 2.0)
    assert np.array_equal(r, np.full(3, 3.0)) and np.array_equal(x, np.full(3, 3.0))
