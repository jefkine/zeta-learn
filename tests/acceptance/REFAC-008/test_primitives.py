# -*- coding: utf-8 -*-
"""REFAC-008 AC-09: the network primitives of the torch backend against the numpy backend's (convolution, pooling,
embedding, im2col, col2im, get_pad, get_window_dims), the cache contract, ties and memory sharing."""

import numpy as np
import pytest

import t8common as common

CONV_STRIDES  = [(1, 1), (2, 1), (2, 2)]
PADDINGS      = ['valid', 'same']
KERNELS       = [(3, 3), (2, 3)]
POOL_CASES    = [(pool, strides, padding) for pool in ((2, 2), (3, 2)) for strides in ((1, 1), (2, 2)) for padding in ('valid', 'same')]


def NB():
    from ztlearn.backend import numpy_backend
    return numpy_backend


def pick_size(kernel, strides, padding):
    """ smallest (H, W) >= 6 for which (H + pad - k) % stride == 0 on both axes (the primitives assert it) """
    nb = NB()

    def fits(size, k, s, axis):
        pad = nb.get_pad(padding, size, size, s, s, k, k)[axis]
        return (size + sum(pad) - k) % s == 0

    return (next(h for h in range(6, 20) if fits(h, kernel[0], strides[0], 0)),
            next(w for w in range(6, 20) if fits(w, kernel[1], strides[1], 1)))


def conv_data(kernel, strides, padding, dt = np.float64, seed = 1):
    h, w = pick_size(kernel, strides, padding)
    rng  = np.random.RandomState(seed)
    return (rng.randn(2, 2, h, w).astype(dt), rng.randn(3, 2, *kernel).astype(dt), rng.randn(3, 1).astype(dt))


# ------------------------------------------------------------------ convolution

@pytest.mark.parametrize('dt', [np.float64, np.float32])
@pytest.mark.parametrize('kernel', KERNELS)
@pytest.mark.parametrize('padding', PADDINGS)
@pytest.mark.parametrize('strides', CONV_STRIDES)
def test_ac09_conv2d_forward_and_backward_equal_the_numpy_backends(tb, strides, padding, kernel, dt):
    """AC-09: conv2d_forward and conv2d_backward give the numpy backend's output, dx, dweights and dbias (strides (1, 1),
    (2, 1), (2, 2); 'same' and 'valid'; two kernel sizes)."""
    nb      = NB()
    x, w, b = conv_data(kernel, strides, padding, dt)
    ref, rc = nb.conv2d_forward(x.copy(), w.copy(), b.copy(), strides, padding)
    out, c  = tb.conv2d_forward(common.to_torch(x), common.to_torch(w), common.to_torch(b), strides, padding)
    common.assert_matches(out, ref, label = 'output')
    grad = np.random.RandomState(2).randn(*ref.shape).astype(dt)
    rdx, rdw, rdb = nb.conv2d_backward(grad.copy(), rc)
    dx, dw, db    = tb.conv2d_backward(common.to_torch(grad), c)
    common.assert_matches(dx, rdx, label = 'dx')
    common.assert_matches(dw, rdw, label = 'dweights')
    common.assert_matches(db, rdb, label = 'dbias')
    assert tb.shape(db) == (3, 1)


def test_ac09_conv2d_backward_twice_with_one_cache_and_numpy_inputs(tb):
    """AC-09 / cache contract: backward does not modify its cache (two calls agree); numpy arrays are accepted as arguments."""
    nb      = NB()
    x, w, b = conv_data((3, 3), (1, 1), 'same')
    ref, rc = nb.conv2d_forward(x.copy(), w.copy(), b.copy(), (1, 1), 'same')
    out, c  = tb.conv2d_forward(x.copy(), w.copy(), b.copy(), (1, 1), 'same')
    grad    = np.random.RandomState(2).randn(*ref.shape)
    first   = [common.to_np(v) for v in tb.conv2d_backward(grad.copy(), c)]
    again   = [common.to_np(v) for v in tb.conv2d_backward(common.to_torch(grad), c)]
    expected = nb.conv2d_backward(grad.copy(), rc)
    for f, a, e in zip(first, again, expected):
        assert np.array_equal(f, a) and np.allclose(f, e, rtol = 1e-12, atol = 1e-12)


def test_ac09_conv2d_backward_does_not_depend_on_later_writes_to_inputs_weights_or_output(tb):
    """AC-09: writing into the input tensor, the weight tensor (an in-place update) and the output after the forward call does
    not change the backward result."""
    import torch
    nb      = NB()
    x, w, b = conv_data((3, 3), (2, 2), 'same')
    ref, rc = nb.conv2d_forward(x.copy(), w.copy(), b.copy(), (2, 2), 'same')
    grad    = np.random.RandomState(2).randn(*ref.shape)
    expected = nb.conv2d_backward(grad.copy(), rc)
    xt, wt, bt = common.to_torch(x), common.to_torch(w), common.to_torch(b)
    out, c = tb.conv2d_forward(xt, wt, bt, (2, 2), 'same')
    xt.fill_(99.0)
    wt.fill_(-7.0)
    bt.fill_(5.0)
    out.zero_()
    for got, e in zip(tb.conv2d_backward(common.to_torch(grad), c), expected):
        common.assert_matches(got, e)
    assert isinstance(xt, torch.Tensor)


# ------------------------------------------------------------------ pooling

def pool_data(pool, strides, padding, dt = np.float64, seed = 7):
    h, w = pick_size(pool, strides, padding)
    return np.random.RandomState(seed).randn(2, 2, h, w).astype(dt)


@pytest.mark.parametrize('dt', [np.float64, np.float32])
@pytest.mark.parametrize('pool, strides, padding', POOL_CASES)
@pytest.mark.parametrize('kind', ['max', 'avg'])
def test_ac09_pooling_forward_and_backward_equal_the_numpy_backends(tb, kind, pool, strides, padding, dt):
    """AC-09: max and average pooling forward and backward equal the numpy backend's for the configurations of REFAC-003."""
    nb       = NB()
    x        = pool_data(pool, strides, padding, dt)
    ref, rc  = getattr(nb, kind + '_pool2d_forward')(x.copy(), pool, strides, padding)
    out, c   = getattr(tb, kind + '_pool2d_forward')(common.to_torch(x), pool, strides, padding)
    common.assert_matches(out, ref, label = 'output')
    grad     = np.random.RandomState(9).randn(*ref.shape).astype(dt)
    expected = getattr(nb, kind + '_pool2d_backward')(grad.copy(), rc)
    got      = getattr(tb, kind + '_pool2d_backward')(common.to_torch(grad), c)
    common.assert_matches(got, expected, label = 'dx')
    again    = getattr(tb, kind + '_pool2d_backward')(common.to_torch(grad), c)
    assert np.array_equal(common.to_np(got), common.to_np(again)), 'backward changed its cache'


@pytest.mark.parametrize('kind', ['max', 'avg'])
def test_ac09_pooling_does_not_depend_on_later_writes_to_input_or_output(tb, kind):
    """AC-09: writing into the input tensor and the output after the forward call does not change the backward result."""
    nb       = NB()
    x        = pool_data((2, 2), (2, 2), 'valid')
    ref, rc  = getattr(nb, kind + '_pool2d_forward')(x.copy(), (2, 2), (2, 2), 'valid')
    grad     = np.random.RandomState(9).randn(*ref.shape)
    expected = getattr(nb, kind + '_pool2d_backward')(grad.copy(), rc)
    xt       = common.to_torch(x)
    out, c   = getattr(tb, kind + '_pool2d_forward')(xt, (2, 2), (2, 2), 'valid')
    xt.fill_(-99.0)
    out.fill_(1000.0)
    common.assert_matches(getattr(tb, kind + '_pool2d_backward')(common.to_torch(grad), c), expected)


def test_ac09_max_pool_tie_goes_to_first_maximum_in_row_then_column_order(tb):
    """AC-09: with a tie the whole window gradient goes to the first maximum (row, then column)."""
    x = common.to_torch(np.array([[0., 1.], [1., 0.]]).reshape(1, 1, 2, 2))
    out, cache = tb.max_pool2d_forward(x, (2, 2), (2, 2), 'valid')
    dx = common.to_np(tb.max_pool2d_backward(common.to_torch(np.full((1, 1, 1, 1), 5.0)), cache))
    assert np.array_equal(dx.reshape(2, 2), np.array([[0., 5.], [0., 0.]]))


def test_ac09_max_pool_constant_input_and_non_square_window(tb):
    """AC-09: a constant input sends each window's gradient to its top-left element; in a (3, 2) window the maximum at (1, 0)
    wins over the equal one at (2, 1)."""
    x = common.to_torch(np.ones((1, 1, 4, 4)))
    out, cache = tb.max_pool2d_forward(x, (2, 2), (2, 2), 'valid')
    dx = common.to_np(tb.max_pool2d_backward(common.to_torch(np.arange(1., 5.).reshape(1, 1, 2, 2)), cache)).reshape(4, 4)
    expected = np.zeros((4, 4))
    expected[0, 0], expected[0, 2], expected[2, 0], expected[2, 2] = 1., 2., 3., 4.
    assert np.array_equal(dx, expected)

    window = np.array([[0., 0.], [3., 1.], [2., 3.]]).reshape(1, 1, 3, 2)
    out, cache = tb.max_pool2d_forward(common.to_torch(window), (3, 2), (1, 1), 'valid')
    dx = common.to_np(tb.max_pool2d_backward(common.to_torch(np.full(tuple(out.shape), 7.0)), cache)).reshape(3, 2)
    e  = np.zeros((3, 2))
    e[1, 0] = 7.0
    assert np.array_equal(dx, e)


def test_ac09_overlapping_windows_accumulate(tb):
    """AC-09: a gradient routed to one element from several overlapping windows is summed."""
    x = np.zeros((1, 1, 3, 3))
    x[0, 0, 1, 1] = 10.0
    out, cache = tb.max_pool2d_forward(common.to_torch(x), (2, 2), (1, 1), 'valid')
    dx = common.to_np(tb.max_pool2d_backward(common.to_torch(np.ones(tuple(out.shape))), cache))
    assert dx[0, 0, 1, 1] == 4.0 and dx.sum() == 4.0


def test_ac09_max_pool_ties_in_random_integer_valued_input_match_numpy(tb):
    """AC-09: on integer-valued inputs (many ties) the routed gradient equals the numpy backend's, window by window."""
    nb = NB()
    x  = np.random.RandomState(4).randint(0, 3, (2, 2, 6, 6)).astype(np.float64)
    ref, rc = nb.max_pool2d_forward(x.copy(), (2, 2), (2, 2), 'valid')
    grad = np.random.RandomState(5).randn(*ref.shape)
    out, c = tb.max_pool2d_forward(common.to_torch(x), (2, 2), (2, 2), 'valid')
    common.assert_matches(tb.max_pool2d_backward(common.to_torch(grad), c), nb.max_pool2d_backward(grad.copy(), rc))


# ------------------------------------------------------------------ im2col, col2im, window helpers

@pytest.mark.parametrize('strides', CONV_STRIDES)
@pytest.mark.parametrize('padding', PADDINGS)
def test_ac09_im2col_and_col2im_equal_the_numpy_backends(tb, strides, padding):
    """AC-09: im2col and col2im equal the numpy backend's results."""
    nb   = NB()
    x    = conv_data((3, 3), strides, padding)[0]
    pad  = nb.get_pad(padding, x.shape[2], x.shape[3], strides[0], strides[1], 3, 3)
    ref  = nb.im2col(x.copy(), 3, 3, padding = pad, strides = strides)
    got  = tb.im2col(common.to_torch(x), 3, 3, padding = pad, strides = strides)
    common.assert_matches(got, ref, label = 'im2col')
    cols = np.random.RandomState(3).randn(*ref.shape)
    common.assert_matches(tb.col2im(common.to_torch(cols), x.shape, 3, 3, padding = pad, strides = strides),
                          nb.col2im(cols.copy(), x.shape, 3, 3, padding = pad, strides = strides), label = 'col2im')


@pytest.mark.parametrize('padding', ['valid', 'same'])
@pytest.mark.parametrize('strides', [(1, 1), (2, 1), (2, 2)])
def test_ac09_get_pad_and_get_window_dims_equal_the_numpy_backends(tb, padding, strides):
    """AC-09: get_pad and get_window_dims return the numpy backend's Python values."""
    nb = NB()
    assert tb.get_pad(padding, 8, 9, strides[0], strides[1], 3, 3) == nb.get_pad(padding, 8, 9, strides[0], strides[1], 3, 3)
    pad = nb.get_pad(padding, 8, 9, strides[0], strides[1], 3, 3)
    assert tb.get_window_dims(8, 9, 3, 3, pad, strides) == nb.get_window_dims(8, 9, 3, 3, pad, strides)


# ------------------------------------------------------------------ embedding

def test_ac09_embedding_lookup_equals_the_numpy_backends(tb):
    """AC-09: embedding_lookup returns weights[indices] with shape indices.shape + (D,) for indices of several shapes and dtypes."""
    nb      = NB()
    weights = np.random.RandomState(0).randn(5, 3)
    for indices in (np.array([[1, 3, 1, 0], [4, 4, 2, 1]]), np.array([2, 0, 2]), np.arange(8).reshape(2, 2, 2) % 5, np.array([[1, 2]], dtype = np.int32),
                    np.zeros((0,), dtype = np.int64)):
        ref = nb.embedding_lookup(weights.copy(), indices)
        common.assert_matches(tb.embedding_lookup(common.to_torch(weights), common.to_torch(indices)), ref)
        common.assert_matches(tb.embedding_lookup(weights.copy(), indices.copy()), ref)


def test_ac09_embedding_lookup_result_does_not_share_memory_with_the_weights(tb):
    """AC-09: writing into the weights after the lookup does not change the looked-up rows."""
    weights = common.to_torch(np.random.RandomState(0).randn(5, 3))
    out     = tb.embedding_lookup(weights, common.to_torch(np.array([1, 2])))
    before  = common.to_np(out)
    weights.fill_(0.0)
    assert np.array_equal(common.to_np(out), before)


@pytest.mark.parametrize('dt', [np.float64, np.float32])
def test_ac09_embedding_backward_equals_the_numpy_backends(tb, dt):
    """AC-09: embedding_backward sums the gradient rows per index, with a zero row for an unused index; arguments are not modified."""
    nb      = NB()
    rng     = np.random.RandomState(1)
    indices = np.array([[1, 3, 1, 0], [3, 3, 1, 0]])
    grad    = rng.randn(2, 4, 3).astype(dt)
    ref     = nb.embedding_backward(grad.copy(), indices.copy(), 5)
    gt, it  = common.to_torch(grad), common.to_torch(indices)
    got     = tb.embedding_backward(gt, it, 5)
    common.assert_matches(got, ref)
    assert np.array_equal(common.to_np(gt), grad) and np.array_equal(common.to_np(it), indices)
    assert np.all(common.to_np(got)[2] == 0) and np.all(common.to_np(got)[4] == 0)
    one_d = tb.embedding_backward(common.to_torch(np.arange(9, dtype = dt).reshape(3, 3)), common.to_torch(np.array([2, 2, 0])), 4)
    common.assert_matches(one_d, nb.embedding_backward(np.arange(9, dtype = dt).reshape(3, 3), np.array([2, 2, 0]), 4))
    common.assert_matches(tb.embedding_backward(common.to_torch(np.zeros((0, 3), dtype = dt)), common.to_torch(np.zeros((0,), dtype = np.int64)), 4),
                          nb.embedding_backward(np.zeros((0, 3), dtype = dt), np.zeros((0,), dtype = np.int64), 4))
