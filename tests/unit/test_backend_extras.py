# -*- coding: utf-8 -*-
"""Unit tests for the backend functions beyond the section 4.2 surface, and for the network
primitives against the conv/pool layer maths as they were before the backend (hand-derived values)."""

import numpy as np
import pytest

from ztlearn import backend as B
from ztlearn.backend import numpy_backend


def test_every_exported_name_is_callable_and_a_package_attribute():
    for name in numpy_backend.__all__:
        assert callable(getattr(numpy_backend, name))
        assert callable(getattr(B, name))


def test_no_exported_name_is_numpy():
    assert not any(getattr(numpy_backend, n) is np for n in numpy_backend.__all__)


def test_set_floatx_error_lists_values_and_keeps_state():
    with pytest.raises(ValueError, match = 'float32'):
        B.set_floatx('float16')
    assert B.floatx() == 'float64'


def test_elementwise_extras_match_numpy():
    x = np.array([[0.5, 1.5], [2.0, 3.0]])
    assert np.array_equal(B.power(x, 2), x ** 2)
    assert np.array_equal(B.minimum(x, 1.0), np.minimum(x, 1.0))
    assert np.allclose(B.reciprocal(x), 1.0 / x)
    assert np.allclose(B.expm1(x), np.exp(x) - 1.0)
    assert np.allclose(B.logaddexp(0, x), np.log(1.0 + np.exp(x)))
    assert np.array_equal(B.round(np.array([0.4, 1.6])), np.array([0., 2.]))


def test_float32_is_kept_by_extras():
    x = np.array([[1.0, 2.0]], dtype = np.float32)
    for out in (B.power(x, 2), B.reciprocal(x), B.logaddexp(0, x), B.std(x), B.linalg_norm(x),
                B.expand_dims(x, 0), B.minimum(x, 1.5), B.index_update(x, (0, 0), 3.0), B.roll(x, 1, axis = 1)):
        assert B.dtype(out) == 'float32'


def test_reductions_extras():
    x = np.array([[1., 5.], [4., 2.]])
    assert B.min(x) == 1. and B.ptp(x) == 4.
    assert np.array_equal(B.argmin(x, axis = 1), np.array([0, 1]))
    assert B.count_nonzero(np.array([[0, 1], [2, 3]]), axis = 0).tolist() == [1, 2]
    assert B.any(np.array([0., 0.])) == False and B.all(np.array([1, 2])) == True


def test_shape_extras():
    x = np.arange(6.).reshape(2, 3)
    assert B.expand_dims(x, 0).shape == (1, 2, 3)
    assert B.squeeze(B.expand_dims(x, 0), axis = 0).shape == (2, 3)
    assert np.array_equal(B.column_stack((np.ones(2), x)), np.array([[1., 0., 1., 2.], [1., 3., 4., 5.]]))
    assert np.array_equal(B.delete(x, [0], 0), x[1:])
    assert np.array_equal(B.take(x, [2, 0], axis = 1), x[:, [2, 0]])
    assert np.array_equal(B.roll(np.array([1, 2, 3]), -1, axis = 0), np.array([2, 3, 1]))
    assert np.array_equal(B.tile(np.array([1, 2]), 2), np.array([1, 2, 1, 2]))
    assert B.nonzero(np.array([0, 3, 0, 4]))[0].tolist() == [1, 3]


def test_index_update_returns_a_copy():
    x = np.zeros((2, 3))
    y = B.index_update(x, (np.array([0, 1]), np.array([2, 0])), 1.0)
    assert x.sum() == 0.0
    assert y.tolist() == [[0., 0., 1.], [1., 0., 0.]]


def test_pad_with_non_constant_mode():
    assert B.pad(np.array([1., 2.]), 1, mode = 'edge').tolist() == [1., 1., 2., 2.]


def test_linalg_extras():
    a = np.array([[2., 0.], [0., 4.]])
    assert np.allclose(B.linalg_inv(a), np.diag([0.5, 0.25]))
    assert np.allclose(B.linalg_pinv(a), np.diag([0.5, 0.25]))
    assert np.allclose(B.linalg_svd(a, full_matrices = False)[1], [4., 2.])
    assert B.linalg_norm(np.array([3., 4.])) == 5.0
    assert np.allclose(B.linalg_norm(np.array([[3., 4.], [6., 8.]]), axis = 1), [5., 10.])


def test_conversion_extras():
    x = np.ones((2, 3), dtype = np.float32)
    assert B.ndim(x) == 2 and B.size(x) == 6
    assert B.dtype(B.astype(x, 'int64')) == 'int64'
    c = B.copy(x)
    assert c is not x and np.array_equal(B.to_numpy(c), B.to_numpy(x))
    assert B.tolist(np.array([1, 2])) == [1, 2]
    assert B.array_str(np.array([1.0, 2.5])) == '[1.0000 2.5000]'


def test_random_state_with_seed_is_repeatable_and_leaves_backend_and_global_streams_alone():
    state = np.random.get_state()[1].copy()
    B.seed(3)
    expected = B.uniform(size = 2)
    B.seed(3)
    first  = B.random_state(5).permutation(10)
    second = B.random_state(5).permutation(10)
    assert np.array_equal(first, second)
    assert np.array_equal(first, np.random.RandomState(5).permutation(10))
    assert np.array_equal(B.uniform(size = 2), expected)
    assert np.array_equal(B.random_state(7).choice(10, 4), np.random.RandomState(7).choice(range(10), 4))
    assert np.array_equal(np.random.get_state()[1], state)


def test_random_state_without_seed_uses_backend_generator():
    state = np.random.get_state()[1].copy()
    B.seed(9)
    expected = B.permutation(8)
    B.seed(9)
    assert np.array_equal(B.random_state().permutation(8), expected)
    assert np.array_equal(np.random.get_state()[1], state)


def test_randint_uses_backend_generator():
    B.seed(2)
    expected = B.randint(1, 9)
    B.seed(2)
    assert B.randint(1, 9) == expected
    B.seed(2)
    np.random.seed(5) # numpy's global stream has no effect on it
    reseeded = B.randint(1, 1000000)
    B.seed(2)
    assert B.randint(1, 1000000) == reseeded


def test_dropout_mask_is_repeatable_after_seed_and_scaled_by_keep_prob():
    B.seed(4)
    first = B.dropout_mask((3, 4), 0.8)
    B.seed(4)
    assert np.array_equal(B.dropout_mask((3, 4), 0.8), first)
    assert set(np.unique(first).tolist()) <= {0., 1.25}


def test_window_helpers():
    assert B.get_pad('valid', 5, 5, 1, 1, 3, 3) == ((0, 0), (0, 0))
    assert B.get_pad('same', 5, 5, 1, 1, 3, 3) == ((1, 1), (1, 1))
    assert B.get_window_dims(5, 5, 3, 3, ((1, 1), (1, 1)), (1, 1)) == (5, 5)


def test_im2col_col2im_round_trip_counts_window_overlaps():
    x    = np.ones((1, 1, 3, 3))
    cols = B.im2col(x, 2, 2, ((0, 0), (0, 0)), (1, 1))
    assert cols.shape == (4, 4)
    back = B.col2im(cols, x.shape, 2, 2, ((0, 0), (0, 0)), (1, 1))
    assert back[0, 0].tolist() == [[1., 2., 1.], [2., 4., 2.], [1., 2., 1.]]


# ------------------------------------------------------------------ primitives, hand-derived values

def test_conv2d_forward_known_values():
    x = np.arange(9.).reshape(1, 1, 3, 3)
    w = np.array([[[[1., 0.], [0., -1.]]]])
    out, cache = B.conv2d_forward(x, w, np.array([[0.5]]), (1, 1), 'valid')
    # window top-left minus bottom-right: x[i, j] - x[i + 1, j + 1] = -4 for every window, plus the bias
    assert out.tolist() == [[[[-3.5, -3.5], [-3.5, -3.5]]]]
    dx, dw, db = B.conv2d_backward(np.ones((1, 1, 2, 2)), cache)
    assert db.tolist() == [[4.]]
    assert dw.tolist() == [[[[0. + 1. + 3. + 4., 1. + 2. + 4. + 5.], [3. + 4. + 6. + 7., 4. + 5. + 7. + 8.]]]]
    assert dx[0, 0].tolist() == [[1., 1., 0.], [1., 0., -1.], [0., -1., -1.]]


def test_avg_pool_known_values():
    x = np.arange(16.).reshape(1, 1, 4, 4)
    out, cache = B.avg_pool2d_forward(x, (2, 2), (2, 2), 'valid')
    assert out[0, 0].tolist() == [[2.5, 4.5], [10.5, 12.5]]
    dx = B.avg_pool2d_backward(np.full((1, 1, 2, 2), 4.0), cache)
    assert np.all(B.to_numpy(dx) == 1.0) and B.shape(dx) == B.shape(x)


def test_pool_same_padding_gives_input_shaped_gradient():
    x = np.random.RandomState(0).randn(1, 2, 6, 6)
    for kind in ('max', 'avg'):
        out, cache = getattr(B, kind + '_pool2d_forward')(x, (3, 3), (3, 3), 'same')
        assert getattr(B, kind + '_pool2d_backward')(np.ones(out.shape), cache).shape == x.shape


def test_embedding_empty_indices():
    dw = B.embedding_backward(np.zeros((0, 3)), np.zeros((0,), dtype = int), 4)
    assert dw.shape == (4, 3) and not dw.any()


def test_embedding_out_of_range_index_raises():
    with pytest.raises(IndexError):
        B.embedding_backward(np.ones((1, 2)), np.array([5]), 4)
    with pytest.raises(IndexError):
        B.embedding_lookup(np.ones((4, 2)), np.array([5]))


def test_utils_helpers_delegate_to_backend_and_unroll_inputs():
    from ztlearn.utils import pad_inputs, get_pad, unroll_inputs
    x = np.ones((1, 1, 2, 2))
    assert pad_inputs(x, ((0, 0), (0, 0))) is x
    assert pad_inputs(x, ((1, 0), (0, 2))).shape == (1, 1, 3, 4)
    assert get_pad('same', 4, 4, 2, 2, 3, 3) == B.get_pad('same', 4, 4, 2, 2, 3, 3)

    padded = np.arange(2 * 3 * 4 * 4, dtype = float).reshape(2, 3, 4, 4)
    got    = unroll_inputs(padded, 2, 3, 3, 3, 2)

    # direct loop of the original implementation
    unrolled = np.zeros((2, 3, 9, 4))
    offset = 0
    for h in range(3):
        for w in range(3):
            for b in range(2):
                for f in range(3):
                    unrolled[b, f, offset, :] = padded[b, f, h:h + 2, w:w + 2].flatten()
            offset += 1
    assert np.array_equal(got, unrolled.reshape(3 * 4, -1))
