# -*- coding: utf-8 -*-
"""FEAT-002 AC-09 (tape gradients) and AC-10 (tape behaviour): numpy backend, auto mode, float64."""

import numpy as np
import pytest

import f2common as common

CASES = common.GRAD_CASES
IDS   = [c[0] for c in CASES]


def setup_tape():
    B = common.setup('numpy', 'auto', 'float64')
    from ztlearn import autodiff
    return B, autodiff


def weights(call, x, seed = 11):
    """ the fixed random R of the shape of the result (a plain call in auto mode returns a plain array) """
    B = common.setup('numpy', 'auto', 'float64')
    return np.random.RandomState(seed).uniform(-1., 1., np.shape(call(B, np.array(x, copy = True))))


@pytest.mark.parametrize('cid, fname, x, call, closed', CASES, ids = IDS)
def test_ac09_gradient_matches_finite_differences_and_the_closed_form(cid, fname, x, call, closed):
    """AC-09: the gradient of sum(f(x) * R) from autodiff.gradient agrees with central differences within 1e-6 and with the closed form of section 4 within 1e-12."""
    B, autodiff = setup_tape()
    R = weights(call, x)
    got = autodiff.gradient(lambda v: B.sum(call(B, v) * R))(x.copy())
    assert isinstance(got, np.ndarray) and got.shape == x.shape and got.dtype == np.float64
    expected = closed(x, R)
    assert np.allclose(got, expected, rtol = 0.0, atol = 1e-12), 'closed form: max abs diff {:.3g}'.format(float(np.max(np.abs(got - expected))) if got.size else 0.)
    numeric = common.fd_grad(lambda v: float(np.sum(np.asarray(call(B, v)) * R)), x)
    assert np.allclose(got, numeric, rtol = 0.0, atol = 1e-6), 'finite differences: max abs diff {:.3g}'.format(float(np.max(np.abs(got - numeric))) if got.size else 0.)


@pytest.mark.parametrize('cid, fname, x, call, closed', CASES, ids = IDS)
def test_ac09_an_input_used_twice_gets_the_sum_of_both_gradients(cid, fname, x, call, closed):
    """AC-09: in sum(f(x) * R + f(x) * S) the gradient is the closed form for R plus that for S (and agrees with central differences)."""
    B, autodiff = setup_tape()
    R = weights(call, x, 11)
    S = weights(call, x, 12)
    got = autodiff.gradient(lambda v: B.sum(call(B, v) * R + call(B, v) * S))(x.copy())
    assert np.allclose(got, closed(x, R) + closed(x, S), rtol = 0.0, atol = 1e-12)
    numeric = common.fd_grad(lambda v: float(np.sum(np.asarray(call(B, v)) * (R + S))), x)
    assert np.allclose(got, numeric, rtol = 0.0, atol = 1e-6)


@pytest.mark.parametrize('cid, fname, x, call, closed', [c for c in CASES if c[1] in ('sin', 'cos', 'erf', 'tril') or c[0].startswith('cumsum-') and not c[0].endswith('none')],
                         ids = [c[0] for c in CASES if c[1] in ('sin', 'cos', 'erf', 'tril') or c[0].startswith('cumsum-') and not c[0].endswith('none')])
def test_ac09_f_of_x_times_x_agrees_with_finite_differences(cid, fname, x, call, closed):
    """AC-09: where f(x) has the shape of x, the gradient of sum(f(x) * x * R) (x on both sides of one product) agrees with central differences within 1e-6."""
    B, autodiff = setup_tape()
    R = weights(call, x)
    got = autodiff.gradient(lambda v: B.sum(call(B, v) * v * R))(x.copy())
    numeric = common.fd_grad(lambda v: float(np.sum(np.asarray(call(B, v)) * v * R)), x)
    assert np.allclose(got, numeric, rtol = 0.0, atol = 1e-6)


def test_ac09_the_cases_cover_every_function_and_the_section8_shapes():
    """AC-09 (control of the table): all six functions, 0-d, empty, 1-D, 3-D and 4-D shapes, repeated and negative indices, axis = None are in the cases."""
    names = {c[1] for c in CASES}
    assert names == set(common.SIX)
    shapes = {c[2].shape for c in CASES}
    assert () in shapes and (0, 3) in shapes and any(len(s) == 1 for s in shapes) and any(len(s) == 3 for s in shapes) and any(len(s) == 4 for s in shapes)
    assert any(c[0].startswith('cumsum') and c[0].endswith('none') for c in CASES) and 'take_along_axis-repeated' in IDS


# ------------------------------------------------------------------ AC-10

@pytest.mark.parametrize('fname', common.SIX)
def test_ac10_results_on_traced_input_are_variables(fname):
    """AC-10: sin, cos, erf, tril, cumsum and take_along_axis of a traced input give a Variable (inside a record)."""
    B, autodiff = setup_tape()
    case = [c for c in CASES if c[1] == fname and c[2].size and c[2].ndim >= 2][0]
    with autodiff.record():
        v   = autodiff.Variable(case[2].copy())
        out = case[3](B, v)
        assert isinstance(out, autodiff.Variable), type(out)
    assert np.array_equal(np.asarray(out.value), np.asarray(case[3](B, case[2].copy())))


def test_ac10_argsort_of_a_traced_input_is_a_plain_int64_array():
    """AC-10: argsort of a traced Variable returns a plain int64 numpy array (not a Variable), with the stable values."""
    B, autodiff = setup_tape()
    x = np.array([[3., 1., 3., 2.], [0., 0., 5., 5.]])
    with autodiff.record():
        v = autodiff.Variable(x.copy())
        for desc in (False, True):
            out = B.argsort(v, axis = -1, descending = desc)
            assert not isinstance(out, autodiff.Variable) and isinstance(out, np.ndarray) and out.dtype == np.int64
            assert np.array_equal(out, common.ref_argsort(x, -1, desc))


def test_ac10_top_k_of_a_traced_array_is_differentiable():
    """AC-10: take_along_axis(x, argsort(x, descending = True)[:, :2], axis = -1) of a traced x has the gradient of the picked positions, and agrees with central differences."""
    B, autodiff = setup_tape()
    x = (np.random.RandomState(4).permutation(18) * 0.3 - 1.).reshape(3, 6)
    R = np.random.RandomState(5).uniform(-1., 1., (3, 2))

    def fn(v):
        top = B.argsort(v, axis = -1, descending = True)[:, :2]
        return B.sum(B.take_along_axis(v, top, axis = -1) * R)

    got = autodiff.gradient(fn)(x.copy())
    top = common.ref_argsort(x, -1, True)[:, :2]
    assert np.allclose(got, common.ref_scatter(x.shape, top, -1, R), rtol = 0.0, atol = 1e-12)
    assert np.allclose(got, common.fd_grad(lambda v: float(fn(v)), x), rtol = 0.0, atol = 1e-6)


def test_ac10_a_traced_variable_given_as_indices_is_used_as_its_value():
    """AC-10: a Variable given for indices is used as its plain value: the result equals the plain call and the gradient with respect to x is the closed form."""
    B, autodiff = setup_tape()
    x  = np.random.RandomState(8).uniform(-1., 1., (3, 4))
    ix = np.array([[0, 3, 3], [1, -1, 2], [2, 2, 0]], dtype = np.int64)
    R  = np.random.RandomState(9).uniform(-1., 1., (3, 3))
    with autodiff.record():
        xv   = autodiff.Variable(x.copy())
        iv   = autodiff.Variable(ix.copy())
        out  = B.take_along_axis(xv, iv, axis = 1)
        loss = B.sum(out * R)
    assert isinstance(out, autodiff.Variable)
    assert np.array_equal(out.value, common.ref_take_along_axis(x, ix, 1))
    autodiff.backward(loss, [xv])
    assert np.allclose(xv.grad, common.ref_scatter(x.shape, ix, 1, R), rtol = 0.0, atol = 1e-12)


@pytest.mark.parametrize('fname', common.NEW)
def test_ac10_plain_arrays_in_auto_mode_give_plain_arrays(fname):
    """AC-10: on plain arrays in auto mode the seven functions return plain numpy arrays (no Variable)."""
    B, autodiff = setup_tape()
    x = np.array([[0.5, -1.0, 2.0], [1.5, 0.25, -0.75]])
    args = {'sin': (x,), 'cos': (x,), 'erf': (x,), 'tril': (x,), 'cumsum': (x,), 'take_along_axis': (x, np.array([[2], [0]]), 1), 'argsort': (x,)}[fname]
    out = getattr(B, fname)(*args)
    assert isinstance(out, np.ndarray) and not isinstance(out, autodiff.Variable)


@pytest.mark.parametrize('fname', ['sin', 'cos', 'erf'])
def test_ac10_python_numbers_in_auto_mode_give_python_floats(fname):
    """AC-10 / 4: a Python number in auto mode still gives a Python float."""
    B, autodiff = setup_tape()
    assert type(getattr(B, fname)(0.5)) is float
