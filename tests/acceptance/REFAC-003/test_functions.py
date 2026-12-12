# -*- coding: utf-8 -*-
"""REFAC-003 AC-04 to AC-08: values, float type, dtype preservation, in-place-or-return, random.
Expected values come from numpy called directly in the test."""

import numpy as np
import pytest

RNG = np.random.RandomState(0)
A   = RNG.randn(3, 4)
Bm  = RNG.randn(3, 4)
P   = np.abs(A) + 0.5
C   = RNG.randn(4, 2)
V   = RNG.randn(4)
X3  = RNG.randn(2, 3, 4)


_COUNTER = [0]


def case(name, np_func, args, kwnames):
    _COUNTER[0] += 1
    return pytest.param(name, np_func, args, kwnames, id = '{}-{}'.format(name, _COUNTER[0]))


CASES = [
    # creation
    case('zeros',      lambda s: np.zeros(s),             ((2, 3),), ['shape']),
    case('ones',       lambda s: np.ones(s),              ((2, 3),), ['shape']),
    case('zeros_like', lambda x: np.zeros_like(x),        (A,), ['x']),
    case('eye',        lambda n: np.eye(n),               (3,), ['n_rows']),
    case('eye',        lambda n, m: np.eye(n, m),         (2, 4), ['n_rows', 'n_cols']),
    case('arange',     lambda a: np.arange(a),            (5,), ['start']),
    case('arange',     lambda a, b: np.arange(a, b),      (2, 9), ['start', 'stop']),
    case('arange',     lambda a, b, c: np.arange(a, b, c), (1, 10, 3), ['start', 'stop', 'step']),
    case('arange',     lambda a, b, c: np.arange(a, b, c), (0.0, 1.0, 0.25), ['start', 'stop', 'step']),
    case('asarray',    lambda o: np.asarray(o),           ([[1, 2], [3, 4]],), ['obj']),
    case('asarray',    lambda o: np.asarray(o),           (A,), ['obj']),
    # elementwise
    case('add',        np.add,       (A, Bm), ['x1', 'x2']),
    case('add',        np.add,       (A, V), ['x1', 'x2']),
    case('subtract',   np.subtract,  (A, Bm), ['x1', 'x2']),
    case('multiply',   np.multiply,  (A, V), ['x1', 'x2']),
    case('divide',     np.divide,    (A, P), ['x1', 'x2']),
    case('exp',        np.exp,       (A,), ['x']),
    case('log',        np.log,       (P,), ['x']),
    case('sqrt',       np.sqrt,      (P,), ['x']),
    case('square',     np.square,    (A,), ['x']),
    case('abs',        np.abs,       (A,), ['x']),
    case('maximum',    np.maximum,   (A, Bm), ['x1', 'x2']),
    case('clip',       lambda x, lo, hi: np.clip(x, lo, hi), (A, -0.5, 0.5), ['x', 'min', 'max']),
    case('clip',       lambda x, lo, hi: np.clip(x, lo, None), (A, -0.5, None), ['x', 'min', 'max']),
    case('clip',       lambda x, lo, hi: np.clip(x, None, hi), (A, None, 0.5), ['x', 'min', 'max']),
    case('clip',       lambda x, lo, hi: np.minimum(x, hi), (A, None, 0.5), ['x', 'min', 'max']),
    case('where',      np.where,     (A > 0, A, Bm), ['condition', 'x1', 'x2']),
    case('tanh',       np.tanh,      (A,), ['x']),
    case('sign',       np.sign,      (A,), ['x']),
    # linear algebra
    case('matmul',     np.matmul,    (A, C), ['x1', 'x2']),
    case('transpose',  lambda x: np.transpose(x),            (A,), ['x']),
    case('transpose',  lambda x: np.transpose(x),            (X3,), ['x']),
    case('transpose',  lambda x, ax: np.transpose(x, ax),    (X3, (2, 0, 1)), ['x', 'axes']),
    case('tensordot',  lambda a, b, ax: np.tensordot(a, b, axes = ax), (A, C, 1), ['x1', 'x2', 'axes']),
    case('tensordot',  lambda a, b: np.tensordot(a, b),      (A, Bm), ['x1', 'x2']),
    # shape
    case('reshape',     np.reshape,  (A, (4, 3)), ['x', 'shape']),
    case('reshape',     np.reshape,  (A, (-1,)), ['x', 'shape']),
    case('concatenate', lambda l: np.concatenate(l),          ([A, Bm],), ['arrays']),
    case('concatenate', lambda l, ax: np.concatenate(l, ax),  ([A, Bm], 1), ['arrays', 'axis']),
    case('stack',       lambda l: np.stack(l),                ([A, Bm],), ['arrays']),
    case('stack',       lambda l, ax: np.stack(l, ax),        ([A, Bm], 2), ['arrays', 'axis']),
    case('repeat',      lambda x, r: np.repeat(x, r),         (A, 2), ['x', 'repeats']),
    case('repeat',      lambda x, r, ax: np.repeat(x, r, ax), (A, 2, 1), ['x', 'repeats', 'axis']),
    case('repeat',      lambda x, r, ax: np.repeat(x, r, ax), (A, [1, 2, 3], 0), ['x', 'repeats', 'axis']),
    case('pad',         lambda x, w: np.pad(x, w),            (A, ((1, 2), (0, 1))), ['x', 'pad_width']),
    case('pad',         lambda x, w: np.pad(x, w),            (A, 1), ['x', 'pad_width']),
    case('pad',         lambda x, w, m, c: np.pad(x, w, mode = m, constant_values = c),
                        (A, ((1, 1), (2, 0)), 'constant', 2.5), ['x', 'pad_width', 'mode', 'constant_values']),
]

for _name, _np in [('sum', np.sum), ('mean', np.mean), ('var', np.var), ('max', np.max), ('prod', np.prod),
                   ('argmax', np.argmax)]:
    for _axis in (None, 0, 1, -1):
        for _keep in (False, True):
            CASES.append(case(_name, lambda x, ax, k, f = _np: f(x, axis = ax, keepdims = k),
                              (A, _axis, _keep), ['x', 'axis', 'keepdims']))
    CASES.append(case(_name, lambda x, f = _np: f(x), (A,), ['x']))
CASES.append(case('sum', lambda x, ax, k: np.sum(x, axis = ax, keepdims = k), (X3, (0, 2), True), ['x', 'axis', 'keepdims']))


@pytest.mark.parametrize('name, np_func, args, kwnames', CASES)
def test_ac04_matches_numpy_by_position_and_keyword(B, name, np_func, args, kwnames):
    """AC-04: same values as numpy on float64 inputs; positional and keyword calls agree."""
    expected = np.asarray(np_func(*args))
    function = getattr(B, name)

    positional = np.asarray(function(*args))
    keyword    = np.asarray(function(**dict(zip(kwnames, args))))

    for got in (positional, keyword):
        assert got.shape == expected.shape, (got.shape, expected.shape)
        if expected.dtype.kind in 'iub':
            assert got.dtype.kind in 'iub'
            assert np.array_equal(got, expected)
        else:
            assert got.dtype == np.float64
            assert np.allclose(got, expected, rtol = 1e-12, atol = 1e-12)


def test_ac04_arange_without_stop_is_numpy_arange(B):
    """AC-04: arange(5) and arange(start = 5) count from 0 as numpy does."""
    assert np.array_equal(B.arange(5), np.arange(5))
    assert np.array_equal(B.arange(start = 5), np.arange(5))
    assert np.array_equal(B.arange(2, 9, 3), np.arange(2, 9, 3))


def test_ac04_matmul_batched_and_vector(B):
    """AC-04: matmul follows numpy for batched and 1-d operands."""
    assert np.allclose(B.matmul(X3, C), np.matmul(X3, C))
    assert np.allclose(B.matmul(V, C), np.matmul(V, C))


# ------------------------------------------------------------------ AC-05 float type

CREATORS = {
    'zeros'        : lambda B, **kw: B.zeros((2, 3), **kw),
    'ones'         : lambda B, **kw: B.ones((2, 3), **kw),
    'eye'          : lambda B, **kw: B.eye(3, **kw),
    'normal'       : lambda B, **kw: B.normal(0.0, 1.0, (2, 3), **kw),
    'uniform'      : lambda B, **kw: B.uniform(0.0, 1.0, (2, 3), **kw),
    'dropout_mask' : lambda B, **kw: B.dropout_mask((2, 3), 0.5, **kw),
}


def test_ac05_floatx_default_is_float64(B):
    """AC-05: floatx() is 'float64' by default."""
    assert B.floatx() == 'float64'


@pytest.mark.parametrize('name', sorted(CREATORS))
def test_ac05_creators_return_float64_by_default(B, name):
    """AC-05: creation and random functions return float64 when dtype is None."""
    out = CREATORS[name](B)
    assert out.dtype == np.float64
    assert B.dtype(out) == 'float64'


@pytest.mark.parametrize('name', sorted(CREATORS))
def test_ac05_creators_follow_set_floatx(restore_floatx, name):
    """AC-05: after set_floatx('float32') they return float32; an explicit dtype wins."""
    B = restore_floatx
    B.set_floatx('float32')
    assert B.floatx() == 'float32'
    assert CREATORS[name](B).dtype == np.float32
    assert CREATORS[name](B, dtype = 'float64').dtype == np.float64
    B.set_floatx('float64')
    assert CREATORS[name](B, dtype = 'float32').dtype == np.float32


def test_ac05_explicit_dtype_names(B):
    """AC-05: dtype accepts string names such as 'int64' and 'bool'."""
    assert B.zeros((2,), dtype = 'int64').dtype == np.int64
    assert B.ones((2,), dtype = 'bool').dtype == np.bool_
    assert B.asarray([1, 2], dtype = 'float32').dtype == np.float32
    assert B.arange(3, dtype = 'float64').dtype == np.float64


def test_ac05_set_floatx_rejects_other_names(restore_floatx):
    """AC-05: set_floatx('float16') raises ValueError listing the accepted values; state is kept."""
    B = restore_floatx
    for bad in ('float16', 'int32', 'Float32', ''):
        with pytest.raises(ValueError) as info:
            B.set_floatx(bad)
        assert 'float32' in str(info.value) and 'float64' in str(info.value)
    assert B.floatx() == 'float64'


def test_ac05_like_and_asarray_keep_argument_dtype(restore_floatx):
    """AC-05: zeros_like and asarray keep the dtype of their argument, whatever floatx is."""
    B = restore_floatx
    for floatx in ('float64', 'float32'):
        B.set_floatx(floatx)
        for dt in (np.float32, np.float64, np.int64):
            x = np.ones((2, 2), dtype = dt)
            assert B.zeros_like(x).dtype == dt
            assert B.asarray(x).dtype == dt
        assert B.zeros_like(np.ones(2), dtype = 'float32').dtype == np.float32


def test_ac05_arange_with_integers_is_integer(B):
    """AC-05: arange(5) is an integer array."""
    assert B.arange(5).dtype.kind == 'i'
    assert B.arange(1, 6, 2).dtype.kind == 'i'


def test_ac05_shape_and_dtype_helpers(B):
    """Section 4.2: shape returns a tuple of Python ints, dtype the name, to_numpy an ndarray."""
    x = np.ones((2, 3), dtype = np.float32)
    assert B.shape(x) == (2, 3) and all(type(d) is int for d in B.shape(x))
    assert B.dtype(x) == 'float32'
    assert isinstance(B.to_numpy(x), np.ndarray) and np.array_equal(B.to_numpy(x), x)


# ------------------------------------------------------------------ AC-06 dtype preservation

X32 = RNG.randn(3, 4).astype(np.float32)
Y32 = RNG.randn(3, 4).astype(np.float32)
P32 = (np.abs(X32) + 0.5).astype(np.float32)
C32 = RNG.randn(4, 2).astype(np.float32)
X32_3 = RNG.randn(2, 3, 4).astype(np.float32)

F32_CASES = {
    'add-array'        : lambda B: B.add(X32, Y32),
    'add-float'        : lambda B: B.add(X32, 1.5),
    'add-int'          : lambda B: B.add(X32, 2),
    'add-float-first'  : lambda B: B.add(1.5, X32),
    'subtract-float'   : lambda B: B.subtract(X32, 1.5),
    'subtract-int'     : lambda B: B.subtract(2, X32),
    'multiply-float'   : lambda B: B.multiply(X32, 0.5),
    'multiply-int'     : lambda B: B.multiply(X32, 3),
    'divide-array'     : lambda B: B.divide(X32, P32),
    'divide-float'     : lambda B: B.divide(X32, 2.5),
    'divide-int'       : lambda B: B.divide(X32, 2),
    'divide-int-first' : lambda B: B.divide(1, P32),
    'exp'              : lambda B: B.exp(X32),
    'log'              : lambda B: B.log(P32),
    'sqrt'             : lambda B: B.sqrt(P32),
    'square'           : lambda B: B.square(X32),
    'abs'              : lambda B: B.abs(X32),
    'maximum-array'    : lambda B: B.maximum(X32, Y32),
    'maximum-float'    : lambda B: B.maximum(X32, 0.0),
    'maximum-int'      : lambda B: B.maximum(X32, 1),
    'clip-float'       : lambda B: B.clip(X32, -1.0, 1.0),
    'clip-int'         : lambda B: B.clip(X32, -1, 1),
    'clip-min-only'    : lambda B: B.clip(X32, min = 0),
    'clip-max-only'    : lambda B: B.clip(X32, max = 0.5),
    'where-array'      : lambda B: B.where(X32 > 0, X32, Y32),
    'where-float'      : lambda B: B.where(X32 > 0, X32, 0.0),
    'where-int'        : lambda B: B.where(X32 > 0, 1, X32),
    'tanh'             : lambda B: B.tanh(X32),
    'sign'             : lambda B: B.sign(X32),
    'sum'              : lambda B: B.sum(X32),
    'sum-axis'         : lambda B: B.sum(X32, axis = 0, keepdims = True),
    'mean'             : lambda B: B.mean(X32, axis = 1),
    'var'              : lambda B: B.var(X32, axis = 0),
    'max'              : lambda B: B.max(X32, axis = 1, keepdims = True),
    'prod'             : lambda B: B.prod(X32, axis = 0),
    'matmul'           : lambda B: B.matmul(X32, C32),
    'transpose'        : lambda B: B.transpose(X32),
    'transpose-axes'   : lambda B: B.transpose(X32_3, (2, 0, 1)),
    'tensordot'        : lambda B: B.tensordot(X32, C32, axes = 1),
    'reshape'          : lambda B: B.reshape(X32, (4, 3)),
    'concatenate'      : lambda B: B.concatenate([X32, Y32], axis = 1),
    'stack'            : lambda B: B.stack([X32, Y32]),
    'repeat'           : lambda B: B.repeat(X32, 2, axis = 0),
    'pad'              : lambda B: B.pad(X32, ((1, 1), (1, 1))),
    'pad-float-value'  : lambda B: B.pad(X32, ((1, 1), (1, 1)), 'constant', 1.5),
    'zeros_like'       : lambda B: B.zeros_like(X32),
    'asarray'          : lambda B: B.asarray(X32),
    'iadd-array'       : lambda B: B.iadd(X32.copy(), Y32),
    'iadd-float'       : lambda B: B.iadd(X32.copy(), 1.5),
    'iadd-int'         : lambda B: B.iadd(X32.copy(), 2),
    'isub-array'       : lambda B: B.isub(X32.copy(), Y32),
    'isub-float'       : lambda B: B.isub(X32.copy(), 0.5),
    'imul-array'       : lambda B: B.imul(X32.copy(), Y32),
    'imul-float'       : lambda B: B.imul(X32.copy(), 0.5),
    'imul-int'         : lambda B: B.imul(X32.copy(), 3),
}


@pytest.mark.parametrize('case_id', sorted(F32_CASES))
def test_ac06_float32_in_float32_out(B, case_id):
    """AC-06: float32 array inputs give float32, also with a Python float or int operand."""
    out = F32_CASES[case_id](B)
    assert np.asarray(out).dtype == np.float32, (case_id, np.asarray(out).dtype)


def test_ac06_float32_network_primitives(B):
    """AC-06: every network primitive returns float32 for float32 inputs."""
    rng = np.random.RandomState(4)
    x   = rng.randn(2, 2, 6, 6).astype(np.float32)
    w   = rng.randn(3, 2, 3, 3).astype(np.float32)
    b   = rng.randn(3, 1).astype(np.float32)

    out, cache = B.conv2d_forward(x, w, b, (1, 1), 'same')
    assert out.dtype == np.float32
    grad = rng.randn(*out.shape).astype(np.float32)
    dx, dw, db = B.conv2d_backward(grad, cache)
    assert (dx.dtype, dw.dtype, db.dtype) == (np.float32, np.float32, np.float32)

    for kind in ('max', 'avg'):
        forward  = getattr(B, kind + '_pool2d_forward')
        backward = getattr(B, kind + '_pool2d_backward')
        for padding in ('valid', 'same'):
            out, cache = forward(x, (2, 2), (2, 2), padding)
            assert out.dtype == np.float32, (kind, padding)
            dx = backward(rng.randn(*out.shape).astype(np.float32), cache)
            assert dx.dtype == np.float32, (kind, padding)

    weights = rng.randn(5, 3).astype(np.float32)
    idx     = np.array([[0, 1, 1], [4, 2, 0]])
    out     = B.embedding_lookup(weights, idx)
    assert out.dtype == np.float32
    assert B.embedding_backward(rng.randn(*out.shape).astype(np.float32), idx, 5).dtype == np.float32


# ------------------------------------------------------------------ AC-07 in-place-or-return

@pytest.mark.parametrize('name, op', [('iadd', np.add), ('isub', np.subtract), ('imul', np.multiply)])
@pytest.mark.parametrize('y', [Bm, V, 2.5, 3], ids = ['array', 'broadcast', 'float', 'int'])
def test_ac07_returns_result_and_same_object(B, name, op, y):
    """AC-07: iadd/isub/imul return x op y; on numpy the returned object is x."""
    x        = A.copy()
    expected = op(A, y)
    out      = getattr(B, name)(x, y)
    assert out is x
    assert np.allclose(out, expected, rtol = 1e-12, atol = 1e-12)


@pytest.mark.parametrize('name', ['iadd', 'isub', 'imul'])
def test_ac07_keyword_names(B, name):
    """AC-07: the arguments are named x and y."""
    x = A.copy()
    assert getattr(B, name)(x = x, y = Bm) is x


@pytest.mark.parametrize('name', ['iadd', 'isub', 'imul'])
def test_ac07_non_broadcastable_raises_and_leaves_x(B, name):
    """Section 8: shapes that do not broadcast into x raise and leave x unchanged."""
    x      = np.arange(6, dtype = float).reshape(2, 3)
    before = x.copy()
    with pytest.raises(ValueError):
        getattr(B, name)(x, np.ones((4, 3)))
    assert np.array_equal(x, before)


# ------------------------------------------------------------------ AC-08 random

def test_ac08_shapes_and_dtypes(B):
    """AC-08: shapes and dtypes are as requested."""
    assert B.normal(0.0, 1.0, (3, 4)).shape == (3, 4)
    assert B.uniform(0.0, 1.0, (5,)).shape == (5,)
    assert B.dropout_mask((2, 3, 4), 0.8).shape == (2, 3, 4)
    assert B.normal(size = (2, 2), dtype = 'float32').dtype == np.float32
    assert B.uniform(size = (2, 2), dtype = 'float32').dtype == np.float32
    assert B.dropout_mask((2, 2), 0.5, dtype = 'float32').dtype == np.float32
    assert B.normal(size = (2, 2)).dtype == np.float64


def test_ac08_distribution_parameters(B):
    """AC-08: loc, scale, low and high are honoured."""
    np.random.seed(1)
    x = B.normal(5.0, 2.0, (50000,))
    assert abs(float(np.mean(x)) - 5.0) < 0.05 and abs(float(np.std(x)) - 2.0) < 0.05
    u = B.uniform(-1.0, 3.0, (50000,))
    assert u.min() >= -1.0 and u.max() < 3.0 and abs(float(np.mean(u)) - 1.0) < 0.05


@pytest.mark.parametrize('keep_prob', [0.8, 0.5, 0.95])
def test_ac08_dropout_mask_values_and_rate(B, keep_prob):
    """AC-08: only 0 and 1 / keep_prob, kept fraction within 0.02 of keep_prob over 100,000 elements."""
    np.random.seed(2)
    mask = B.dropout_mask((1000, 100), keep_prob)
    vals = np.unique(mask)
    assert set(np.round(vals, 12)) <= {0.0, round(1.0 / keep_prob, 12)}
    kept = float(np.mean(mask != 0))
    assert abs(kept - keep_prob) < 0.02, kept


@pytest.mark.parametrize('n', [1, 2, 10, 1000])
def test_ac08_permutation_is_a_permutation(B, n):
    """AC-08: permutation(n) is the integers 0 .. n - 1 in some order."""
    p = np.asarray(B.permutation(n))
    assert p.shape == (n,) and p.dtype.kind == 'i'
    assert sorted(p.tolist()) == list(range(n))


def test_ac08_permutation_is_random(B):
    """AC-08: permutation(100) is not the identity (probability of a false failure is 1/100!)."""
    np.random.seed(3)
    assert np.asarray(B.permutation(100)).tolist() != list(range(100))


@pytest.mark.parametrize('call', [
    lambda B: B.normal(1.0, 2.0, (6,)),
    lambda B: B.uniform(-1.0, 1.0, (6,)),
    lambda B: B.dropout_mask((6, 5), 0.7),
    lambda B: B.permutation(20),
], ids = ['normal', 'uniform', 'dropout_mask', 'permutation'])
def test_ac08_same_seed_same_values(B, call):
    """AC-08: after np.random.seed(s) a function returns the same values on two calls."""
    np.random.seed(11)
    first = np.asarray(call(B))
    np.random.seed(11)
    second = np.asarray(call(B))
    assert np.array_equal(first, second)
    np.random.seed(12)
    assert not np.array_equal(first, np.asarray(call(B)))


def test_ac08_draws_come_from_numpy_global_generator(B):
    """Section 4.2 Random: normal, uniform and permutation draw from numpy's global generator."""
    np.random.seed(5)
    expected = np.random.normal(1.0, 2.0, (4, 3))
    np.random.seed(5)
    assert np.allclose(B.normal(1.0, 2.0, (4, 3)), expected, rtol = 1e-12, atol = 1e-12)

    np.random.seed(6)
    expected = np.random.uniform(-2.0, 3.0, (7,))
    np.random.seed(6)
    assert np.allclose(B.uniform(-2.0, 3.0, (7,)), expected, rtol = 1e-12, atol = 1e-12)

    np.random.seed(7)
    expected = np.random.permutation(15)
    np.random.seed(7)
    assert np.array_equal(B.permutation(15), expected)


def test_ac08_no_seed_function_yet(B):
    """AC-08: ztlearn.backend has no attribute seed (phase 4)."""
    from ztlearn.backend import numpy_backend
    assert not hasattr(B, 'seed')
    assert 'seed' not in numpy_backend.__all__
