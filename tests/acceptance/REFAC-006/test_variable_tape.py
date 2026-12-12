# -*- coding: utf-8 -*-
"""REFAC-006 AC-03, AC-06, AC-07, AC-08, AC-09: Variable, record, backward and gradient."""

import operator

import numpy as np
import pytest

import a6common as common


@pytest.fixture
def auto(f64):
    common.set_mode('auto')
    from ztlearn import autodiff
    return autodiff


def rnd(*shape, lo = -1., hi = 1., seed = 5):
    return np.random.RandomState(seed).uniform(lo, hi, shape)


# ------------------------------------------------------------------ AC-03

def test_ac03_variable_attributes(auto):
    """AC-03: Variable(array) has .value, .grad None, .shape, .ndim."""
    a = rnd(3, 4)
    v = auto.Variable(a)
    assert np.array_equal(v.value, a)
    assert v.grad is None
    assert tuple(v.shape) == (3, 4)
    assert v.ndim == 2
    assert tuple(auto.Variable(np.float64(2.0) * np.ones(())).shape) == ()


BINARY = [('add', operator.add, False), ('sub', operator.sub, False), ('mul', operator.mul, False),
          ('truediv', operator.truediv, False), ('pow', operator.pow, False), ('matmul', operator.matmul, True)]


def operands(name):
    if name == 'matmul':
        return rnd(3, 4, seed = 1), rnd(4, 2, seed = 2)
    return rnd(3, 4, lo = 0.5, hi = 2., seed = 1), rnd(4, lo = 0.5, hi = 2., seed = 2)


@pytest.mark.parametrize('name, op, is_matmul', BINARY)
def test_ac03_binary_variable_variable(auto, name, op, is_matmul):
    """AC-03: Variable <op> Variable gives a Variable with the value the plain arrays give."""
    a, b = operands(name)
    r = op(auto.Variable(a), auto.Variable(b))
    assert isinstance(r, auto.Variable)
    assert np.allclose(r.value, op(a, b), rtol = 1e-12, atol = 1e-12)


@pytest.mark.parametrize('name, op, is_matmul', BINARY)
def test_ac03_binary_variable_array(auto, name, op, is_matmul):
    """AC-03: Variable <op> plain array gives a Variable."""
    a, b = operands(name)
    r = op(auto.Variable(a), b)
    assert isinstance(r, auto.Variable)
    assert np.allclose(r.value, op(a, b), rtol = 1e-12, atol = 1e-12)


@pytest.mark.parametrize('name, op, is_matmul', BINARY)
def test_ac03_reflected_plain_array_variable(auto, name, op, is_matmul):
    """AC-03: plain array <op> Variable (reflected form) gives a Variable, not an object array."""
    a, b = operands(name)
    r = op(a, auto.Variable(b))
    assert isinstance(r, auto.Variable), type(r)
    assert np.allclose(r.value, op(a, b), rtol = 1e-12, atol = 1e-12)


@pytest.mark.parametrize('name, op, is_matmul', [b for b in BINARY if not b[2]])
@pytest.mark.parametrize('number', [2, 1.5])
def test_ac03_python_numbers_both_sides(auto, name, op, is_matmul, number):
    """AC-03: Variable <op> number and number <op> Variable give Variables with the plain values."""
    a, _ = operands(name)
    left  = op(auto.Variable(a), number)
    right = op(number, auto.Variable(a))
    assert isinstance(left, auto.Variable) and isinstance(right, auto.Variable)
    assert np.allclose(left.value,  op(a, number), rtol = 1e-12, atol = 1e-12)
    assert np.allclose(right.value, op(number, a), rtol = 1e-12, atol = 1e-12)


def test_ac03_unary_minus(auto):
    """AC-03: unary minus gives a Variable of the negated value."""
    a = rnd(3, 4)
    r = -auto.Variable(a)
    assert isinstance(r, auto.Variable) and np.array_equal(r.value, -a)


@pytest.mark.parametrize('op', [operator.lt, operator.le, operator.gt, operator.ge, operator.eq, operator.ne])
def test_ac03_comparisons_give_plain_boolean_arrays(auto, op):
    """AC-03: < <= > >= == != give plain boolean arrays (against Variables, arrays and numbers)."""
    a = np.array([[0., 1., -1.], [2., 0.5, 0.]])
    b = np.array([[0., 2., -2.], [1., 0.5, 1.]])
    for other, expected in ((auto.Variable(b), op(a, b)), (b, op(a, b)), (0.5, op(a, 0.5))):
        r = op(auto.Variable(a), other)
        assert not isinstance(r, auto.Variable)
        assert isinstance(r, np.ndarray) and r.dtype == bool
        assert np.array_equal(r, expected)


@pytest.mark.parametrize('conv', [float, int, bool])
def test_ac03_scalar_conversions_raise_type_error(auto, conv):
    """AC-03: float(v), int(v) and bool(v) raise TypeError, also for a one-element Variable."""
    for a in (np.array(1.5), np.array([1.5]), rnd(2, 2)):
        with pytest.raises(TypeError):
            conv(auto.Variable(a))


def test_ac03_operations_outside_record_give_history_free_variables(auto):
    """AC-03: outside a record an operation on a Variable gives a Variable that has no history, so a later
    record that depends on it does not depend on the original."""
    from ztlearn import backend as B
    x = auto.Variable(rnd(3))
    y = x * 2.0 + 1.0
    assert isinstance(y, auto.Variable)
    z = B.tanh(x)
    assert isinstance(z, auto.Variable)
    with auto.record():
        out = B.sum(y * 3.0)
    auto.backward(out, [x])
    assert np.array_equal(x.grad, np.zeros(3))


def test_ac03_variable_indexing_values(auto):
    """AC-03: read indexing with ints, slices, None, ..., integer arrays and tuples gives Variables of the plain values."""
    a = rnd(4, 5, 3)
    v = auto.Variable(a)
    for index in (1, -1, slice(1, 3), slice(None, None, 2), None, Ellipsis, (Ellipsis, 0), (slice(None), None),
                  np.array([0, 2, 2]), (1, 2), (slice(None), np.array([0, 1, 1])), np.array([[0, 1], [2, 3]]),
                  (Ellipsis, None), (1, slice(None), np.array([0, 2]))):
        r = v[index]
        assert isinstance(r, auto.Variable), index
        assert np.array_equal(r.value, a[index]), index


# ------------------------------------------------------------------ AC-06

def grad_of(auto, f, a):
    """ (tape gradient, finite-difference gradient) of sum(f(x) * r) with f built from operators """
    r = np.random.RandomState(8).uniform(-1., 1., np.shape(f(a)))
    tape = common.tape_grads(lambda v: _sum(f(v) * r), [a])[0]
    num  = common.fd_grad(lambda x: float(np.sum(f(x) * r)), a)
    return tape, num


def _sum(v):
    from ztlearn import backend as B
    return B.sum(v)


OPERATOR_FUNCTIONS = {
    'add_var_array'        : lambda x: x + np.linspace(0.1, 1., 4),
    'add_array_var'        : lambda x: np.linspace(0.1, 1., 4) + x,
    'add_number'           : lambda x: 3 + x + 2.5,
    'sub_var_array'        : lambda x: x - np.linspace(0.1, 1., 4),
    'sub_array_var'        : lambda x: np.linspace(0.1, 1., 4) - x,
    'sub_number'           : lambda x: 3 - x - 2.5,
    'mul_var_array'        : lambda x: x * np.linspace(0.1, 1., 4),
    'mul_array_var'        : lambda x: np.linspace(0.1, 1., 4) * x,
    'mul_number'           : lambda x: 3 * x * 2.5,
    'div_var_array'        : lambda x: x / np.linspace(0.5, 1.5, 4),
    'div_array_var'        : lambda x: np.linspace(0.5, 1.5, 4) / (x + 3.0),
    'div_number'           : lambda x: 3 / (x + 3.0) / 2.5,
    'pow_number'           : lambda x: (x + 3.0) ** 2.5,
    'pow_number_reflected' : lambda x: 2.0 ** x,
    'pow_array_exponent'   : lambda x: (x + 3.0) ** np.linspace(0.5, 2., 4),
    'pow_array_base'       : lambda x: np.linspace(0.5, 2., 4) ** x,
    'neg'                  : lambda x: -x * 2.0,
    'matmul_var_array'     : lambda x: x @ np.arange(8.).reshape(4, 2) / 8,
    'matmul_array_var'     : lambda x: np.arange(6.).reshape(2, 3) / 6 @ x,
    'broadcast_row'        : lambda x: x * np.linspace(0.1, 1., 4).reshape(1, 4) + np.linspace(0, 1, 3).reshape(3, 1),
}


@pytest.mark.parametrize('name', sorted(OPERATOR_FUNCTIONS))
def test_ac06_operator_gradients(auto, name):
    """AC-06: the gradient of each operator form agrees with finite differences within 1e-6."""
    a = rnd(3, 4, lo = 0.3, hi = 1.5, seed = 4)
    if name == 'matmul_array_var':
        a = rnd(3, 4, lo = 0.3, hi = 1.5, seed = 4)
    tape, num = grad_of(auto, OPERATOR_FUNCTIONS[name], a)
    assert np.allclose(tape, num, rtol = 0, atol = 1e-6), np.max(np.abs(tape - num))


@pytest.mark.parametrize('name, f', [('var_var_add', lambda x, y: x + y), ('var_var_sub', lambda x, y: x - y),
                                    ('var_var_mul', lambda x, y: x * y), ('var_var_div', lambda x, y: x / y),
                                    ('var_var_pow', lambda x, y: x ** y), ('var_var_matmul', lambda x, y: x @ y.T)])
def test_ac06_operators_with_two_variables_and_broadcasting(auto, name, f):
    """AC-06: both operands of each operator are differentiated, with the gradient summed back over broadcast axes."""
    x = rnd(3, 4, lo = 0.5, hi = 2., seed = 1)
    y = rnd(4, lo = 0.5, hi = 2., seed = 2) if name != 'var_var_matmul' else rnd(2, 4, lo = 0.5, hi = 2., seed = 2)
    common.check_function(f, [x, y])


INDEX_KINDS = {
    'int'              : 1,
    'negative_int'     : -1,
    'slice'            : slice(1, 3),
    'strided_slice'    : slice(None, None, 2),
    'none'             : None,
    'ellipsis'         : Ellipsis,
    'ellipsis_int'     : (Ellipsis, 0),
    'slice_none'       : (slice(None), None),
    'ellipsis_none'    : (Ellipsis, None),
    'int_array'        : np.array([0, 2, 3]),
    'repeated_array'   : np.array([0, 2, 2, 0]),
    'int_array_2d'     : np.array([[0, 1], [2, 3]]),
    'tuple_ints'       : (1, 2),
    'slice_array'      : (slice(None), np.array([0, 1, 1])),
    'int_slice_array'  : (1, slice(None), np.array([0, 2])),
}


@pytest.mark.parametrize('kind', sorted(INDEX_KINDS))
def test_ac06_read_index_gradients(auto, kind):
    """AC-06: the gradient through each kind of read index agrees with finite differences within 1e-6;
    repeated indices accumulate."""
    index = INDEX_KINDS[kind]
    a     = rnd(4, 5, 3, seed = 6)
    tape, num = grad_of(auto, lambda x: x[index], a)
    assert np.allclose(tape, num, rtol = 0, atol = 1e-6), np.max(np.abs(tape - num))


def test_ac06_variable_used_three_times_gets_the_sum(auto):
    """AC-06: a Variable used three times in one expression gets the sum of the three contributions."""
    from ztlearn import backend as B
    a = rnd(3, 4, lo = 0.5, hi = 1.5)
    g = common.tape_grads(lambda x: B.sum(x * x * x), [a])[0]
    assert np.allclose(g, 3 * a ** 2, rtol = 1e-12, atol = 1e-12)
    g = common.tape_grads(lambda x: B.sum(x + x + x), [a])[0]
    assert np.allclose(g, 3 * np.ones_like(a), rtol = 1e-12, atol = 1e-12)
    g = common.tape_grads(lambda x: B.sum(x * 2.0 + B.tanh(x) + x ** 2), [a])[0]
    assert np.allclose(g, 2 + 1 - np.tanh(a) ** 2 + 2 * a, rtol = 1e-10, atol = 1e-12)


def test_ac06_same_variable_in_both_operands(auto):
    """AC-06: x * x (one Variable as both operands) gives 2x."""
    from ztlearn import backend as B
    a = rnd(5)
    g = common.tape_grads(lambda x: B.sum(x * x), [a])[0]
    assert np.allclose(g, 2 * a, rtol = 1e-12, atol = 1e-12)


# ------------------------------------------------------------------ AC-07

def test_ac07_non_scalar_output_raises_value_error(auto):
    """AC-07: backward of an output with more than one element raises ValueError."""
    from ztlearn import backend as B
    x = auto.Variable(rnd(3))
    with auto.record():
        y = B.tanh(x)
    with pytest.raises(ValueError):
        auto.backward(y, [x])


def test_ac07_one_element_output_of_any_shape_is_allowed(auto):
    """4.2: an output that holds exactly one element works whatever its shape."""
    from ztlearn import backend as B
    x = auto.Variable(rnd(3))
    with auto.record():
        y = B.reshape(B.sum(x * x), (1, 1))
    auto.backward(y, [x])
    assert np.allclose(x.grad, 2 * x.value)


def test_ac07_output_from_outside_the_record_raises_value_error(auto):
    """AC-07: an output that was not produced in the most recent record raises ValueError."""
    from ztlearn import backend as B
    x = auto.Variable(rnd(3))
    outside = B.sum(x * 2.0)                      # no record open: no history
    with auto.record():
        inside = B.sum(x * 3.0)
    with pytest.raises(ValueError):
        auto.backward(outside, [x])
    auto.backward(inside, [x])
    assert np.allclose(x.grad, 3.0)


def test_ac07_output_from_an_earlier_record_raises_value_error(auto):
    """AC-07: a Variable of an earlier record is not an output of the most recent record."""
    from ztlearn import backend as B
    x = auto.Variable(rnd(3))
    with auto.record():
        first = B.sum(x * 2.0)
    with auto.record():
        second = B.sum(x * 3.0)
    with pytest.raises(ValueError):
        auto.backward(first, [x])
    auto.backward(second, [x])
    assert np.allclose(x.grad, 3.0)


def test_ac07_second_backward_raises_runtime_error(auto):
    """AC-07: a second backward on the same record raises RuntimeError."""
    from ztlearn import backend as B
    x = auto.Variable(rnd(3))
    with auto.record():
        y = B.sum(x * x)
    auto.backward(y, [x])
    with pytest.raises(RuntimeError):
        auto.backward(y, [x])


def test_ac07_record_is_released_by_backward(auto):
    """4.2: after backward a new record can be opened."""
    from ztlearn import backend as B
    x = auto.Variable(rnd(3))
    with auto.record():
        y = B.sum(x * x)
    auto.backward(y, [x])
    with auto.record():
        z = B.sum(x * 4.0)
    auto.backward(z, [x])
    assert np.allclose(x.grad, 4.0)


@pytest.mark.parametrize('dtype', ['float32', 'float64'])
def test_ac07_target_not_depended_on_gets_zeros_of_the_right_shape_and_dtype(auto, dtype):
    """AC-07: a target that the output does not depend on gets zeros with its own shape and dtype."""
    from ztlearn import backend as B
    x = auto.Variable(rnd(3).astype(dtype))
    u = auto.Variable(rnd(2, 4).astype(dtype))
    with auto.record():
        y = B.sum(x * 2.0)
    auto.backward(y, [x, u])
    assert common.is_plain(u.grad) and u.grad.shape == (2, 4) and u.grad.dtype == np.dtype(dtype)
    assert np.array_equal(u.grad, np.zeros((2, 4), dtype = dtype))


def test_ac07_float32_targets_give_float32_gradients(auto):
    """AC-07: float32 targets give float32 gradients (a Python float constant does not promote)."""
    from ztlearn import backend as B
    x = auto.Variable(rnd(3, 4).astype('float32'))
    w = auto.Variable(rnd(4, 2).astype('float32'))
    with auto.record():
        y = B.sum(B.tanh(x @ w) * 2.0)
    auto.backward(y, [x, w])
    assert x.grad.dtype == np.float32 and w.grad.dtype == np.float32
    assert common.is_plain(x.grad) and common.is_plain(w.grad)


def test_ac07_frozen_parameter_is_not_traced_and_keeps_its_grad(auto):
    """AC-07: a Parameter with trainable False is not traced; its .grad is left as it was. A trainable one is set."""
    from ztlearn import backend as B
    from ztlearn.parameter import Parameter
    live   = Parameter(rnd(3, 2), 'live')
    frozen = Parameter(rnd(3, 2, seed = 9), 'frozen', trainable = False)
    sentinel = np.full((3, 2), 7.0)
    frozen.grad = sentinel
    x = rnd(4, 3, seed = 2)
    with auto.record([live, frozen]):
        y = B.sum(B.tanh(x @ live.value) * (x @ frozen.value))
    auto.backward(y, [live, frozen])
    assert frozen.grad is sentinel and np.array_equal(frozen.grad, np.full((3, 2), 7.0))
    assert common.is_plain(live.grad) and live.grad.shape == (3, 2) and live.grad.dtype == live.value.dtype

    def scalar(w):
        return float(np.sum(np.tanh(x @ w) * (x @ frozen.value)))

    assert np.allclose(live.grad, common.fd_grad(scalar, live.value), rtol = 0, atol = 1e-6)


def test_ac07_frozen_parameter_with_no_grad_stays_none(auto):
    """AC-07: a frozen Parameter whose grad is None still has grad None after backward."""
    from ztlearn import backend as B
    from ztlearn.parameter import Parameter
    frozen = Parameter(rnd(3), 'frozen', trainable = False)
    live   = Parameter(rnd(3, seed = 3), 'live')
    with auto.record([frozen, live]):
        y = B.sum(frozen.value * live.value)
    auto.backward(y, [frozen, live])
    assert frozen.grad is None
    assert np.allclose(live.grad, frozen.value)


def test_ac07_parameter_values_are_restored_after_backward(auto):
    """4.2: after the record block p.value is the plain array it was before."""
    from ztlearn import backend as B
    from ztlearn.parameter import Parameter
    p = Parameter(rnd(3), 'p')
    before = p.value
    with auto.record([p]):
        y = B.sum(p.value * p.value)
    assert p.value is before
    auto.backward(y, [p])
    assert p.value is before and np.allclose(p.grad, 2 * before)


# ------------------------------------------------------------------ AC-08

def dense_layer():
    from ztlearn.dl.layers import Dense
    layer = Dense(3)
    layer.weight_initializer = 'he_uniform'
    layer.build((4,))
    return layer


def test_ac08_record_with_parameters_traces_a_dense_forward(auto):
    """AC-08: inside record(parameters) a Dense forward gives a Variable; after the block every p.value is
    the identical array object as before."""
    layer  = dense_layer()
    params = layer.parameters()
    before = [p.value for p in params]
    x      = rnd(5, 4, seed = 2)
    with auto.record(params):
        out = layer.forward(x)
        assert isinstance(out, auto.Variable)
    for p, b in zip(params, before):
        assert p.value is b and common.is_plain(p.value)


def test_ac08_values_restored_when_the_block_raises(auto):
    """AC-08: after a block that ends with an exception every p.value is the identical array, and the exception propagates."""
    layer  = dense_layer()
    params = layer.parameters()
    before = [p.value for p in params]
    with pytest.raises(KeyError):
        with auto.record(params):
            layer.forward(rnd(5, 4, seed = 2))
            raise KeyError('inside the block')
    for p, b in zip(params, before):
        assert p.value is b
    with auto.record(params):                       # the record was released
        pass


def test_ac08_nested_record_raises_and_outer_record_survives(auto):
    """AC-08: opening a record inside a record raises RuntimeError; the outer record still works."""
    from ztlearn import backend as B
    x = auto.Variable(rnd(3))
    with auto.record():
        with pytest.raises(RuntimeError):
            with auto.record():
                pass
        y = B.sum(x * 5.0)
    auto.backward(y, [x])
    assert np.allclose(x.grad, 5.0)


def test_ac08_parameter_gradients_match_the_hand_written_backward(auto):
    """AC-08: backward on Parameter targets sets plain gradients equal to Dense.backward."""
    from ztlearn import backend as B
    layer  = dense_layer()
    params = layer.parameters()
    x = rnd(5, 4, seed = 2)
    r = rnd(5, 3, seed = 3)
    common.set_mode('manual')
    layer.forward(x, True)
    dx = layer.backward(r)
    expected = [np.array(p.grad, copy = True) for p in params]
    for p in params:
        p.grad = None
    common.set_mode('auto')
    with auto.record(params):
        y = B.sum(layer.forward(x, True) * r)
    auto.backward(y, params)
    for p, e in zip(params, expected):
        assert common.is_plain(p.grad) and p.grad.shape == p.value.shape and p.grad.dtype == p.value.dtype
        assert np.allclose(p.grad, e, rtol = 1e-9, atol = 1e-12)


# ------------------------------------------------------------------ AC-09

def test_ac09_gradient_one_argument_gives_an_array(auto):
    """AC-09: gradient(fn)(a) with one argument returns one array that agrees with finite differences."""
    from ztlearn import backend as B
    a = rnd(3, 4)
    g = auto.gradient(lambda x: B.sum(B.tanh(x) * 2.0))(a)
    assert common.is_plain(g) and not isinstance(g, tuple) and g.shape == a.shape
    assert np.allclose(g, 2 * (1 - np.tanh(a) ** 2), rtol = 1e-12, atol = 1e-12)


def test_ac09_gradient_two_arguments_gives_a_tuple(auto):
    """AC-09: two arguments give a tuple of two arrays that agree with finite differences for sum(tanh(a @ b))."""
    from ztlearn import backend as B
    a, b = rnd(3, 4, seed = 1), rnd(4, 2, seed = 2)
    result = auto.gradient(lambda x, y: B.sum(B.tanh(x @ y)))(a, b)
    assert isinstance(result, tuple) and len(result) == 2
    ga, gb = result
    assert ga.shape == a.shape and gb.shape == b.shape
    assert np.allclose(ga, common.fd_grad(lambda x: float(np.sum(np.tanh(x @ b))), a), rtol = 0, atol = 1e-6)
    assert np.allclose(gb, common.fd_grad(lambda y: float(np.sum(np.tanh(a @ y))), b), rtol = 0, atol = 1e-6)


def test_ac09_non_scalar_function_raises_value_error(auto):
    """AC-09: a fn that returns more than one element raises ValueError."""
    from ztlearn import backend as B
    with pytest.raises(ValueError):
        auto.gradient(lambda x: B.tanh(x))(rnd(3))


def test_ac09_arguments_are_unchanged(auto):
    """AC-09: the arguments are unchanged by gradient()."""
    from ztlearn import backend as B
    a, b = rnd(3, 4, seed = 1), rnd(4, 2, seed = 2)
    a0, b0 = a.copy(), b.copy()
    auto.gradient(lambda x, y: B.sum(B.tanh(x @ y)))(a, b)
    assert np.array_equal(a, a0) and np.array_equal(b, b0)
    assert isinstance(a, np.ndarray) and isinstance(b, np.ndarray)


def test_ac09_gradient_in_manual_mode_raises(auto):
    """FR-02 / AC-02: gradient needs auto mode (it opens a record), so it raises RuntimeError in manual mode."""
    from ztlearn import backend as B
    common.set_mode('manual')
    with pytest.raises(RuntimeError):
        auto.gradient(lambda x: B.sum(x))(rnd(3))
