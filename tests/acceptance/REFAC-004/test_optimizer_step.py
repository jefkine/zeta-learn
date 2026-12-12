# -*- coding: utf-8 -*-
"""REFAC-004 acceptance tests: the in-place optimizer step (AC-16 .. AC-19)."""

import tracemalloc

import numpy as np
import pytest

from ztlearn.optimizers import OptimizationFunction

OPTIMIZERS = sorted(OptimizationFunction._optimizers)


def Parameter(*args, **kwargs):
    """ lazy import so that a missing module fails the tests, not the collection """
    from ztlearn.parameter import Parameter as P
    return P(*args, **kwargs)


def make_opt(name):
    return OptimizationFunction.resolve(name)


def numbers(seed = 0, shape = (5, 4), steps = 3):
    rng = np.random.RandomState(seed)
    return rng.randn(*shape), [0.5 * rng.randn(*shape) for _ in range(steps)]


# ------------------------------------------------------------------ AC-16

@pytest.mark.parametrize('name', OPTIMIZERS)
def test_ac16_float32_steps_match_float64_steps(floatx_state, name):
    """AC-16: under float32, 3 steps on a float32 parameter give a float32 value within relative 1e-4 of the
    same 3 steps run in float64 on the same numbers."""
    B = floatx_state
    w0, grads = numbers(seed = 1)

    B.set_floatx('float64')
    ref = Parameter(w0.copy(), 'w')
    opt = make_opt(name)
    for g in grads:
        ref.grad = g.copy()
        opt.step([ref], 0)
    assert ref.value.dtype == np.float64

    B.set_floatx('float32')
    p   = Parameter(w0.astype(np.float32), 'w')
    opt = make_opt(name)
    for g in grads:
        p.grad = g.astype(np.float32)
        opt.step([p], 0)
        assert p.value.dtype == np.float32
    assert np.all(np.isfinite(p.value))
    np.testing.assert_allclose(p.value, ref.value, rtol = 1e-4, atol = 1e-6)


@pytest.mark.parametrize('floatx, value_dtype', [('float32', 'float64'), ('float64', 'float32')])
@pytest.mark.parametrize('name', OPTIMIZERS)
def test_ac16_step_keeps_the_dtype_of_each_value(floatx_state, name, floatx, value_dtype):
    """Section 4.3: the step keeps the dtype of each value."""
    floatx_state.set_floatx(floatx)
    w0, grads = numbers(seed = 2)
    p   = Parameter(w0.astype(value_dtype), 'w')
    opt = make_opt(name)
    for g in grads:
        p.grad = g.astype(value_dtype)
        opt.step([p], 0)
        assert p.value.dtype == np.dtype(value_dtype)


# ------------------------------------------------------------------ AC-17

@pytest.mark.parametrize('name', OPTIMIZERS)
def test_ac17_no_parameter_sized_allocation_after_the_first_steps(name):
    """AC-17: a parameter of 2,000,000 float32 elements (8 MB) with a gradient: during the 3rd and during the
    4th step the tracemalloc peak rises by less than 1 MB above its level at the start of that step."""
    n     = 2000000
    rng   = np.random.RandomState(0)
    p     = Parameter(rng.randn(n).astype(np.float32), 'w')
    p.grad = rng.randn(n).astype(np.float32)
    opt   = make_opt(name)

    tracemalloc.start()
    try:
        rises = []
        for step in range(4):
            tracemalloc.reset_peak()
            start, _ = tracemalloc.get_traced_memory()
            opt.step([p], 0)
            _, peak = tracemalloc.get_traced_memory()
            rises.append(peak - start)
    finally:
        tracemalloc.stop()
    assert p.value.dtype == np.float32 and np.all(np.isfinite(p.value))
    assert rises[2] < 1e6, 'step 3 allocated {:.2f} MB'.format(rises[2] / 1e6)
    assert rises[3] < 1e6, 'step 4 allocated {:.2f} MB'.format(rises[3] / 1e6)


# ------------------------------------------------------------------ AC-18

@pytest.mark.parametrize('name', OPTIMIZERS)
def test_ac18_step_leaves_the_gradient_unchanged(name):
    """AC-18: step leaves the gradient array bit-for-bit unchanged (also over several steps and with a frozen sibling)."""
    w0, grads = numbers(seed = 3)
    p      = Parameter(w0.copy(), 'w')
    frozen = Parameter(w0.copy(), 'frozen', trainable = False)
    opt    = make_opt(name)
    for g in grads:
        p.grad, frozen.grad = g.copy(), g.copy()
        opt.step([p, frozen], 0)
        assert np.array_equal(p.grad, g) and p.grad.dtype == g.dtype
        assert np.array_equal(frozen.grad, g)


@pytest.mark.parametrize('name', OPTIMIZERS)
def test_ac18_overwriting_an_old_gradient_changes_no_later_step(name):
    """AC-18: overwriting the old gradient array in place after each step, before a new gradient array is
    assigned, gives the same values after 3 steps as a run without the overwriting."""
    w0, grads = numbers(seed = 4)

    plain = Parameter(w0.copy(), 'w')
    opt   = make_opt(name)
    for g in grads:
        plain.grad = g.copy()
        opt.step([plain], 0)

    spoiled = Parameter(w0.copy(), 'w')
    opt     = make_opt(name)
    rng     = np.random.RandomState(99)
    old     = None
    for g in grads:
        if old is not None:
            old[...] = 100.0 * rng.randn(*old.shape)       # the step must keep no reference to it
        old = g.copy()
        spoiled.grad = old
        opt.step([spoiled], 0)
    assert np.array_equal(plain.value, spoiled.value)


@pytest.mark.parametrize('name', OPTIMIZERS)
def test_ac18_overwriting_the_gradient_right_after_the_last_step_changes_no_value(name):
    """AC-18: writing into the gradient after a step does not change the value already computed."""
    w0, grads = numbers(seed = 5)
    p = Parameter(w0.copy(), 'w')
    opt = make_opt(name)
    p.grad = grads[0].copy()
    opt.step([p], 0)
    after = p.value.copy()
    p.grad[...] = 1e6
    assert np.array_equal(p.value, after)


# ------------------------------------------------------------------ AC-19

def good_steps(name, count = 2):
    w0, grads = numbers(seed = 6, steps = count + 1)
    a, b = Parameter(w0.copy(), 'a'), Parameter(w0.copy() + 1.0, 'b')
    opt  = make_opt(name)
    for g in grads[:count]:
        a.grad, b.grad = g.copy(), 2 * g
        opt.step([a, b], 0)
    return opt, a, b, grads[count]


@pytest.mark.parametrize('name', OPTIMIZERS)
def test_ac19_duplicate_names_raise_and_change_nothing(name):
    """AC-19: after 2 good steps, two parameters of the same name raise ValueError and leave every value as it was."""
    opt, a, b, g = good_steps(name)
    twin = Parameter(a.value.copy() + 3.0, 'a')
    before = [a.value.copy(), b.value.copy(), twin.value.copy()]
    a.grad, b.grad, twin.grad = g.copy(), g.copy(), g.copy()
    with pytest.raises(ValueError):
        opt.step([a, b, twin], 0)
    for p, old in zip((a, b, twin), before):
        assert np.array_equal(p.value, old), p.name


@pytest.mark.parametrize('name', OPTIMIZERS)
def test_ac19_wrong_gradient_shape_raises_and_changes_nothing(name):
    """AC-19: after 2 good steps, a gradient of the wrong shape raises ValueError and leaves every value as it was."""
    opt, a, b, g = good_steps(name)
    before = [a.value.copy(), b.value.copy()]
    a.grad, b.grad = g.copy(), np.ones((3,))
    with pytest.raises(ValueError):
        opt.step([a, b], 0)
    for p, old in zip((a, b), before):
        assert np.array_equal(p.value, old), p.name


@pytest.mark.parametrize('name', OPTIMIZERS)
def test_ac19_a_failed_step_leaves_the_optimizer_state_alone(name):
    """Section 4.3: after the failed calls the next good step equals the next step of an optimizer that never failed."""
    opt, a, b, g = good_steps(name)
    ref_opt, ra, rb, _ = good_steps(name)

    bad = Parameter(a.value.copy(), 'a')
    a.grad, b.grad, bad.grad = g.copy(), g.copy(), g.copy()
    with pytest.raises(ValueError):
        opt.step([a, b, bad], 0)
    a.grad, b.grad = g.copy(), np.ones((3,))
    with pytest.raises(ValueError):
        opt.step([a, b], 0)

    a.grad, b.grad   = g.copy(), 2 * g
    ra.grad, rb.grad = g.copy(), 2 * g
    opt.step([a, b], 0)
    ref_opt.step([ra, rb], 0)
    assert np.array_equal(a.value, ra.value) and np.array_equal(b.value, rb.value)


@pytest.mark.parametrize('name', OPTIMIZERS)
def test_ac19_frozen_and_gradless_parameters_are_untouched(name):
    """Section 8: a frozen parameter and one whose gradient is None keep their values; the live one moves."""
    w0, grads = numbers(seed = 7)
    live    = Parameter(w0.copy(), 'live')
    frozen  = Parameter(w0.copy(), 'frozen', trainable = False)
    nograd  = Parameter(w0.copy(), 'nograd')
    opt     = make_opt(name)
    for g in grads:
        live.grad, frozen.grad, nograd.grad = g.copy(), g.copy(), None
        opt.step([live, frozen, nograd], 0)
    assert np.array_equal(frozen.value, w0) and np.array_equal(nograd.value, w0)
    assert not np.array_equal(live.value, w0)


@pytest.mark.parametrize('name', OPTIMIZERS)
def test_ac19_a_parameter_with_a_later_first_gradient_starts_fresh(name):
    """Section 8: a parameter that first receives a gradient at a later step follows the values of a fresh optimizer."""
    w0, grads = numbers(seed = 8)
    early = Parameter(w0.copy(), 'early')
    late  = Parameter(w0.copy(), 'late')
    opt   = make_opt(name)
    for g in grads[:2]:
        early.grad, late.grad = g.copy(), None
        opt.step([early, late], 0)
    late.grad = grads[2].copy()
    opt.step([late], 0)

    ref = Parameter(w0.copy(), 'late')
    ref.grad = grads[2].copy()
    make_opt(name).step([ref], 0)
    np.testing.assert_allclose(late.value, ref.value, rtol = 1e-12, atol = 1e-12)
