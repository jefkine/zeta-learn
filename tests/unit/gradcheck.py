# -*- coding: utf-8 -*-

"""
Finite-difference gradient checking helpers for the unit tests.

Only numpy and the standard library are imported, and nothing runs at import time.
"""

import numpy as np


def numerical_gradient(func, x, eps = 1e-6):
    """
    Central-difference gradient of the scalar-valued func() with respect to x.

    func takes no arguments and reads x (a float64 numpy array) from its closure.
    Each element x[i] is set to x[i] + eps, then x[i] - eps, then restored to its exact
    original value. Returns a float64 array with the shape of x whose element i is
    (func_plus - func_minus) / (2 * eps). x is unchanged on return.
    Raises TypeError if x is not a float64 numpy array.
    """

    if not isinstance(x, np.ndarray) or x.dtype != np.float64:
        raise TypeError('x must be a float64 numpy array, got {}'.format(
                        x.dtype if isinstance(x, np.ndarray) else type(x).__name__))

    grad = np.zeros(x.shape, dtype = np.float64)

    # x.flat writes through to x even when x is not contiguous
    for idx in range(x.size):
        original = x.flat[idx]

        try:
            x.flat[idx] = original + eps
            plus        = func()
            x.flat[idx] = original - eps
            minus       = func()
        finally:
            x.flat[idx] = original

        grad.flat[idx] = (plus - minus) / (2 * eps)

    return grad


def assert_gradients_close(analytic, numeric, atol = 1e-5):
    """
    Raise AssertionError unless analytic and numeric have the same shape and
    max(abs(analytic - numeric)) <= atol. A NaN or infinity in either array also raises
    AssertionError. The message includes the maximum absolute difference.
    """

    analytic = np.asarray(analytic)
    numeric  = np.asarray(numeric)

    if analytic.shape != numeric.shape:
        raise AssertionError('shape mismatch: analytic {} vs numeric {}'.format(analytic.shape, numeric.shape))

    if not (np.all(np.isfinite(analytic)) and np.all(np.isfinite(numeric))):
        raise AssertionError('non-finite value: analytic has {} bad entries, numeric has {}'.format(
                             int(np.sum(~np.isfinite(analytic))), int(np.sum(~np.isfinite(numeric)))))

    max_diff = float(np.max(np.abs(analytic - numeric))) if analytic.size else 0.0

    if max_diff > atol:
        raise AssertionError('max absolute difference {:.6e} exceeds atol {:.1e}'.format(max_diff, atol))
