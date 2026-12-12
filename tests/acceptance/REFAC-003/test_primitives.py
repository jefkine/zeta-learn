# -*- coding: utf-8 -*-
"""REFAC-003 AC-09 to AC-12: convolution, pooling and embedding primitives."""

import numpy as np
import pytest

CONV_CASES = [((1, 1), 'valid'), ((1, 1), 'same'), ((2, 1), 'valid'), ((2, 1), 'same')]
POOL_CASES = [(pool, strides, padding)
              for pool    in ((2, 2), (3, 2))
              for strides in ((1, 1), (2, 2))
              for padding in ('valid', 'same')]


def numeric_grad(f, x, eps = 1e-6):
    """ central differences of the scalar f() with respect to x, perturbed in place and restored """
    grad = np.zeros(x.shape, dtype = float)
    it   = np.nditer(x, flags = ['multi_index'], op_flags = ['readwrite'])
    while not it.finished:
        idx       = it.multi_index
        old       = x[idx]
        x[idx]    = old + eps
        plus      = f()
        x[idx]    = old - eps
        minus     = f()
        x[idx]    = old
        grad[idx] = (plus - minus) / (2. * eps)
        it.iternext()
    return grad


def pick_size(kernel, strides, padding):
    """ smallest (H, W) >= 6 for which (H + pad - k) % stride == 0 on both axes (the layers assert it) """
    from ztlearn.utils import get_pad

    def fits(size, k, s, axis):
        pad = get_pad(padding, size, size, s, s, k, k)[axis]
        return (size + sum(pad) - k) % s == 0

    height = next(h for h in range(6, 20) if fits(h, kernel[0], strides[0], 0))
    width  = next(w for w in range(6, 20) if fits(w, kernel[1], strides[1], 1))
    return height, width


# ------------------------------------------------------------------ AC-09 convolution

def conv_inputs(seed = 1):
    rng = np.random.RandomState(seed)
    return rng.randn(2, 2, 7, 6), rng.randn(2, 2, 3, 3), rng.randn(2, 1)


def conv_reference(x, w, b, strides, padding, grad):
    """ forward and backward built from the fancy indexing im2col_indices / col2im_indices (stride 1),
    sub-sampled to the strides: the stride-1 output at every strides-th window is the strided output """
    from ztlearn.utils import get_pad, im2col_indices, col2im_indices

    N, C, H, W = x.shape
    F, _, kh, kw = w.shape
    pad = get_pad(padding, H, W, strides[0], strides[1], kh, kw)
    assert sum(pad[0]) == sum(pad[1]) and pad[0][0] == pad[0][1] and pad[1][0] == pad[1][1]

    cols = im2col_indices(x, kh, kw, padding = pad, stride = 1)
    oh1  = H + sum(pad[0]) - kh + 1
    ow1  = W + sum(pad[1]) - kw + 1
    full = (w.reshape(F, -1) @ cols + b).reshape(F, oh1, ow1, N).transpose(3, 0, 1, 2)
    out  = full[:, :, ::strides[0], ::strides[1]]

    g_full = np.zeros(full.shape)
    g_full[:, :, ::strides[0], ::strides[1]] = grad
    g_cols = g_full.transpose(1, 2, 3, 0).reshape(F, -1)
    dw     = (g_cols @ cols.T).reshape(w.shape)
    db     = g_full.sum(axis = (0, 2, 3)).reshape(F, 1)
    dx     = col2im_indices(w.reshape(F, -1).T @ g_cols, x.shape, kh, kw, padding = pad, stride = 1)
    return out, dx, dw, db


@pytest.mark.parametrize('strides, padding', CONV_CASES)
def test_ac09_conv2d_matches_indices_reference(B, strides, padding):
    """AC-09: conv2d_forward / conv2d_backward equal the im2col_indices based reference within 1e-10."""
    x, w, b = conv_inputs()
    out, cache = B.conv2d_forward(x, w, b, strides, padding)

    rng  = np.random.RandomState(2)
    grad = rng.randn(*out.shape)
    ref_out, ref_dx, ref_dw, ref_db = conv_reference(x, w, b, strides, padding, grad)

    assert out.shape == ref_out.shape and out.shape[:2] == (2, 2)
    assert np.max(np.abs(out - ref_out)) < 1e-10

    dx, dw, db = B.conv2d_backward(grad, cache)
    assert dx.shape == x.shape and dw.shape == w.shape and db.shape == b.shape == (2, 1)
    assert np.max(np.abs(dx - ref_dx)) < 1e-10
    assert np.max(np.abs(dw - ref_dw)) < 1e-10
    assert np.max(np.abs(db - ref_db)) < 1e-10


@pytest.mark.parametrize('strides, padding', CONV_CASES)
def test_ac09_conv2d_gradients_match_finite_differences(B, strides, padding):
    """AC-09: dx, dweights, dbias match central differences of sum(out * R) within 1e-5."""
    x, w, b = conv_inputs(seed = 5)
    out, _  = B.conv2d_forward(x, w, b, strides, padding)
    R       = np.random.RandomState(6).randn(*out.shape)

    def scalar():
        return float(np.sum(B.conv2d_forward(x, w, b, strides, padding)[0] * R))

    _, cache   = B.conv2d_forward(x, w, b, strides, padding)
    dx, dw, db = B.conv2d_backward(R, cache)

    for name, analytic, array in (('x', dx, x), ('weights', dw, w), ('bias', db, b)):
        numeric = numeric_grad(scalar, array)
        assert np.allclose(analytic, numeric, rtol = 1e-5, atol = 1e-5), \
            '{}: max abs diff {:.3g}'.format(name, np.max(np.abs(analytic - numeric)))


@pytest.mark.parametrize('strides, padding', CONV_CASES)
def test_ac09_conv2d_backward_twice_with_one_cache(B, strides, padding):
    """AC-09: calling the backward function twice with one cache gives equal results."""
    x, w, b    = conv_inputs()
    out, cache = B.conv2d_forward(x, w, b, strides, padding)
    grad       = np.random.RandomState(3).randn(*out.shape)
    first      = [np.array(a) for a in B.conv2d_backward(grad, cache)]
    second     = [np.array(a) for a in B.conv2d_backward(grad, cache)]
    for a, c in zip(first, second):
        assert np.array_equal(a, c)


def test_ac09_conv2d_does_not_modify_its_inputs(B):
    """FR-05 / section 4.3: forward and backward leave x, weights, bias and grad untouched."""
    x, w, b = conv_inputs()
    copies  = [a.copy() for a in (x, w, b)]
    out, cache = B.conv2d_forward(x, w, b, (1, 1), 'same')
    grad, grad_copy = np.ones(out.shape), np.ones(out.shape)
    B.conv2d_backward(grad, cache)
    for a, c in zip((x, w, b, grad), copies + [grad_copy]):
        assert np.array_equal(a, c)


# ------------------------------------------------------------------ AC-10 pooling

def padded(x, pool, strides, padding):
    from ztlearn.utils import get_pad
    N, C, H, W = x.shape
    pad = get_pad(padding, H, W, strides[0], strides[1], pool[0], pool[1])
    return np.pad(x, ((0, 0), (0, 0), pad[0], pad[1]), mode = 'constant')


def pool_loop(x, pool, strides, padding, kind):
    """ direct loop over windows of the zero padded input """
    xp   = padded(x, pool, strides, padding)
    N, C = x.shape[:2]
    oh   = (xp.shape[2] - pool[0]) // strides[0] + 1
    ow   = (xp.shape[3] - pool[1]) // strides[1] + 1
    out  = np.zeros((N, C, oh, ow))
    for n in range(N):
        for c in range(C):
            for i in range(oh):
                for j in range(ow):
                    window = xp[n, c, i * strides[0]:i * strides[0] + pool[0], j * strides[1]:j * strides[1] + pool[1]]
                    out[n, c, i, j] = window.max() if kind == 'max' else window.mean()
    return out


def pool_input(pool, strides, padding, seed = 7):
    h, w = pick_size(pool, strides, padding)
    return np.random.RandomState(seed).randn(2, 2, h, w)


@pytest.mark.parametrize('kind', ['max', 'avg'])
@pytest.mark.parametrize('pool, strides, padding', POOL_CASES)
def test_ac10_pool_forward_equals_window_loop(B, kind, pool, strides, padding):
    """AC-10: the forward output equals a direct loop over windows (zero padded for 'same')."""
    x      = pool_input(pool, strides, padding)
    out, _ = getattr(B, kind + '_pool2d_forward')(x, pool, strides, padding)
    expected = pool_loop(x, pool, strides, padding, kind)
    assert out.shape == expected.shape
    assert np.max(np.abs(out - expected)) < 1e-12


@pytest.mark.parametrize('kind', ['max', 'avg'])
@pytest.mark.parametrize('pool, strides, padding', POOL_CASES)
def test_ac10_pool_backward_matches_finite_differences(B, kind, pool, strides, padding):
    """AC-10: dx matches central differences of sum(out * R) within 1e-5 (inputs without ties)."""
    x       = pool_input(pool, strides, padding, seed = 8)
    forward = getattr(B, kind + '_pool2d_forward')
    backward = getattr(B, kind + '_pool2d_backward')
    out, cache = forward(x, pool, strides, padding)
    R  = np.random.RandomState(9).randn(*out.shape)
    dx = backward(R, cache)
    assert dx.shape == x.shape

    numeric = numeric_grad(lambda: float(np.sum(forward(x, pool, strides, padding)[0] * R)), x)
    assert np.allclose(dx, numeric, rtol = 1e-5, atol = 1e-5), np.max(np.abs(dx - numeric))


@pytest.mark.parametrize('kind', ['max', 'avg'])
def test_ac10_pool_backward_twice_with_one_cache(B, kind):
    """Section 4.3: a backward function does not modify its cache."""
    x = pool_input((2, 2), (2, 2), 'valid')
    out, cache = getattr(B, kind + '_pool2d_forward')(x, (2, 2), (2, 2), 'valid')
    grad  = np.random.RandomState(1).randn(*out.shape)
    first = np.array(getattr(B, kind + '_pool2d_backward')(grad, cache))
    again = np.array(getattr(B, kind + '_pool2d_backward')(grad, cache))
    assert np.array_equal(first, again)


def test_ac10_max_pool_tie_goes_to_first_maximum_in_row_then_column_order(B):
    """AC-10: with a tie the whole window gradient goes to the first maximum (row, then column)."""
    x = np.array([[0., 1.], [1., 0.]]).reshape(1, 1, 2, 2)
    out, cache = B.max_pool2d_forward(x, (2, 2), (2, 2), 'valid')
    dx = B.max_pool2d_backward(np.full(out.shape, 5.0), cache)
    assert np.array_equal(dx.reshape(2, 2), np.array([[0., 5.], [0., 0.]]))


def test_ac10_max_pool_all_equal_window(B):
    """AC-10: a constant input sends each window's gradient to its top-left element."""
    x = np.ones((1, 1, 4, 4))
    out, cache = B.max_pool2d_forward(x, (2, 2), (2, 2), 'valid')
    grad = np.arange(1., 5.).reshape(1, 1, 2, 2)
    dx   = B.max_pool2d_backward(grad, cache)
    expected = np.zeros((4, 4))
    expected[0, 0], expected[0, 2], expected[2, 0], expected[2, 2] = 1., 2., 3., 4.
    assert np.array_equal(dx.reshape(4, 4), expected)


def test_ac10_max_pool_tie_in_non_square_window(B):
    """AC-10: in a (3, 2) window the maximum at (1, 0) wins over the equal one at (2, 1)."""
    window = np.array([[0., 0.], [3., 1.], [2., 3.]])
    out, cache = B.max_pool2d_forward(window.reshape(1, 1, 3, 2), (3, 2), (1, 1), 'valid')
    dx = B.max_pool2d_backward(np.full(out.shape, 7.0), cache)
    expected = np.zeros((3, 2))
    expected[1, 0] = 7.0
    assert np.array_equal(dx.reshape(3, 2), expected)


def test_ac10_overlapping_windows_accumulate(B):
    """AC-10: a gradient routed to one element from several overlapping windows is summed."""
    x = np.zeros((1, 1, 3, 3))
    x[0, 0, 1, 1] = 10.0
    out, cache = B.max_pool2d_forward(x, (2, 2), (1, 1), 'valid')
    dx = B.max_pool2d_backward(np.ones(out.shape), cache)
    assert dx[0, 0, 1, 1] == 4.0 and dx.sum() == 4.0


# ------------------------------------------------------------------ AC-11 embedding

def test_ac11_lookup_equals_fancy_indexing(B):
    """AC-11: embedding_lookup returns weights[indices] with shape indices.shape + (D,)."""
    weights = np.random.RandomState(0).randn(5, 3)
    for indices in (np.array([[1, 3, 1, 0], [4, 4, 2, 1]]), np.array([2, 0, 2]), np.arange(8).reshape(2, 2, 2) % 5,
                    np.array([[1, 2]], dtype = np.int32)):
        out = B.embedding_lookup(weights, indices)
        assert out.shape == indices.shape + (3,)
        assert np.array_equal(out, weights[indices])


def test_ac11_backward_sums_gradient_rows_per_index(B):
    """AC-11: shape (num_embeddings, D); a repeated index receives the sum; an unused one a zero row."""
    rng     = np.random.RandomState(1)
    indices = np.array([[1, 3, 1, 0], [3, 3, 1, 0]])      # 1 used 3 times, 3 used 3 times, 0 twice; 2 and 4 unused
    grad    = rng.randn(2, 4, 3)
    dw      = B.embedding_backward(grad, indices, 5)

    expected = np.zeros((5, 3))
    for n in range(2):
        for t in range(4):
            expected[indices[n, t]] += grad[n, t]
    assert dw.shape == (5, 3)
    assert np.allclose(dw, expected, rtol = 1e-12, atol = 1e-12)
    assert np.all(dw[2] == 0) and np.all(dw[4] == 0)
    assert np.allclose(dw[1], grad[0, 0] + grad[0, 2] + grad[1, 2])


def test_ac11_backward_with_1d_indices_and_inputs_unmodified(B):
    """AC-11: 1-d indices work, and the gradient and indices are not modified."""
    indices = np.array([2, 2, 0])
    grad    = np.arange(9, dtype = float).reshape(3, 3)
    g0, i0  = grad.copy(), indices.copy()
    dw      = B.embedding_backward(grad, indices, 4)
    assert np.array_equal(dw[2], grad[0] + grad[1]) and np.array_equal(dw[0], grad[2])
    assert np.all(dw[1] == 0) and np.all(dw[3] == 0)
    assert np.array_equal(grad, g0) and np.array_equal(indices, i0)


def test_ac11_float_indices_raise(B):
    """Section 8: embedding_lookup with a float index array raises TypeError or IndexError."""
    with pytest.raises((TypeError, IndexError)):
        B.embedding_lookup(np.ones((5, 3)), np.array([[1.0, 2.0]]))


# ------------------------------------------------------------------ AC-12 contiguity

def assert_c_contiguous(*arrays):
    for a in arrays:
        assert a.flags['C_CONTIGUOUS'], a.shape


@pytest.mark.parametrize('fortran', [False, True], ids = ['c-order-input', 'f-order-input'])
@pytest.mark.parametrize('strides, padding', CONV_CASES)
def test_ac12_conv_results_are_c_contiguous(B, strides, padding, fortran):
    """AC-12: outputs and gradients of conv2d are C-contiguous."""
    x, w, b = conv_inputs()
    if fortran:
        x = np.asfortranarray(x)
    out, cache = B.conv2d_forward(x, w, b, strides, padding)
    grad = np.random.RandomState(2).randn(*out.shape)
    if fortran:
        grad = np.asfortranarray(grad)
    assert_c_contiguous(out, *B.conv2d_backward(grad, cache))


@pytest.mark.parametrize('kind', ['max', 'avg'])
@pytest.mark.parametrize('pool, strides, padding', POOL_CASES)
def test_ac12_pool_results_are_c_contiguous(B, kind, pool, strides, padding):
    """AC-12: outputs and gradients of the pooling primitives are C-contiguous."""
    x = pool_input(pool, strides, padding)
    out, cache = getattr(B, kind + '_pool2d_forward')(x, pool, strides, padding)
    dx = getattr(B, kind + '_pool2d_backward')(np.random.RandomState(1).randn(*out.shape), cache)
    assert_c_contiguous(out, dx)


def test_ac12_embedding_results_are_c_contiguous(B):
    """AC-12: embedding_lookup and embedding_backward results are C-contiguous."""
    weights = np.random.RandomState(0).randn(5, 3)
    indices = np.array([[1, 3, 1, 0], [4, 4, 2, 1]])
    out     = B.embedding_lookup(weights, indices)
    assert_c_contiguous(out, B.embedding_backward(np.random.RandomState(1).randn(*out.shape), indices, 5))
