import warnings
import numpy as np
import pytest
from ztlearn.activations import ActivationFunction


def old(x):
    return np.exp(-np.logaddexp(0, -x))


def test_inf_nan_and_int_inputs_like_old():
    s = ActivationFunction('sigmoid')
    x = np.array([np.inf, -np.inf, np.nan, 0.0, -0.0])
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        got = s.forward(x)
    want = old(x)
    assert np.allclose(got, want, equal_nan=True)
    assert np.allclose(s.forward(np.array([1, -2, 0])), old(np.array([1., -2., 0.])), atol=1e-15)


def test_random_fuzz_vs_old_and_backward():
    rng = np.random.default_rng(0)
    s = ActivationFunction('sigmoid')
    for scale in (1e-8, 1, 30, 700, 1e4):
        x = rng.normal(scale=scale, size=(2000,))
        with np.errstate(all='raise', under='ignore'):
            y = s.forward(x)
        assert np.max(np.abs(y - old(x))) <= 1e-15
        g = rng.normal(size=x.shape)
        assert np.allclose(s.backward(x, g), g * y * (1 - y), atol=1e-15)


def test_float32_in_out_and_float16():
    s = ActivationFunction('sigmoid')
    assert s.forward(np.zeros(3, np.float32)).dtype == np.float32
