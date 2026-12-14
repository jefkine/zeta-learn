# -*- coding: utf-8 -*-
"""Verifier gap tests for FEAT-002: cases the locked acceptance tests may not reach."""
import math
import numpy as np
import pytest
from ztlearn import backend as B
from ztlearn import autodiff


def setup(backend, mode='manual', floatx='float64'):
    if backend == 'torch':
        pytest.importorskip('torch')
    B.set_backend(backend); B.set_floatx(floatx); B.set_differentiation(mode)


@pytest.fixture(autouse=True)
def restore():
    yield
    B.set_backend('numpy'); B.set_floatx('float32'); B.set_differentiation('manual')


def N(x):
    return np.array(B.to_numpy(x))


def fd(f, x, eps=1e-6):
    g = np.zeros_like(x)
    for i in np.ndindex(*x.shape):
        a = x.copy(); b = x.copy(); a[i] += eps; b[i] -= eps
        g[i] = (f(a) - f(b)) / (2 * eps)
    return g


@pytest.mark.parametrize('backend', ['numpy', 'torch'])
def test_take_along_axis_tape_negative_broadcast_repeat(backend):
    setup(backend)  # forward values on both backends
    x = np.arange(12.).reshape(3, 4)
    idx = np.array([[-1, 0, 0, 3]])      # broadcast over axis 0
    out = N(B.take_along_axis(x, idx, 1))
    assert out.shape == (3, 4)
    assert (out == x[:, [3, 0, 0, 3]]).all()
    # x broadcast: x has size 1 on axis 0
    x1 = np.array([[5., 6., 7.]])
    idx2 = np.array([[2, 1], [0, 0], [1, 2]])
    assert (N(B.take_along_axis(x1, idx2, 1)) == np.array([[7, 6], [5, 5], [6, 7]])).all()


def test_tape_gradients_broadcast_and_negative():
    setup('numpy', 'auto')
    rng = np.random.RandomState(0)
    cases = []
    x = rng.randn(3, 4); idx = np.array([[-1, 0, 0, 3]]); cases.append((x, idx, 1))
    x = rng.randn(1, 3); idx = np.array([[2, 1], [0, 0], [1, 2]]); cases.append((x, idx, 1))
    x = rng.randn(2, 3, 4); idx = np.array([[[0, 2, 1, 1]], [[2, 2, 0, -1]]]); cases.append((x, idx, 1))
    for x, idx, ax in cases:
        shp = np.broadcast_shapes(*[tuple(1 if d == ax else s for d, s in enumerate(a.shape)) for a in (x, idx)])
        out_shape = tuple(idx.shape[d] if d == ax else shp[d] for d in range(x.ndim))
        R = rng.randn(*out_shape)
        f = lambda v: (B.sum(B.multiply(B.take_along_axis(v, idx, ax), R)))
        g = autodiff.gradient(f)(x)
        num = fd(lambda v: float(np.sum(np.take_along_axis(v, idx, ax) * R)), x)
        assert np.allclose(g, num, atol=1e-6)


@pytest.mark.parametrize('axis', [None, 0, 1, 2, -1, -3])
def test_cumsum_tape_each_axis_3d(axis):
    setup('numpy', 'auto')
    rng = np.random.RandomState(1)
    x = rng.randn(2, 3, 4)
    R = rng.randn(*np.cumsum(x, axis=axis).shape)
    g = autodiff.gradient(lambda v: B.sum(B.multiply(B.cumsum(v, axis=axis), R)))(x)
    num = fd(lambda v: float(np.sum(np.cumsum(v, axis=axis) * R)), x)
    assert np.allclose(g, num, atol=1e-6)


@pytest.mark.parametrize('k', [-5, -1, 0, 1, 2, 9])
def test_tril_tape_batch_nonsquare(k):
    setup('numpy', 'auto')
    rng = np.random.RandomState(2)
    x = rng.randn(2, 3, 5); R = rng.randn(2, 3, 5)
    g = autodiff.gradient(lambda v: B.sum(B.multiply(B.tril(v, k), R)))(x)
    assert np.allclose(g, np.tril(R, k), atol=1e-12)


def test_tape_used_twice_and_float32():
    setup('numpy', 'auto', 'float32')
    x = np.linspace(-2, 2, 7).astype('float64')
    g = autodiff.gradient(lambda v: B.sum(B.multiply(B.sin(v), B.erf(v))))(x)
    from scipy.special import erf
    ref = np.cos(x) * erf(x) + np.sin(x) * 2 / np.sqrt(np.pi) * np.exp(-x ** 2)
    assert np.allclose(g, ref, atol=1e-12)


@pytest.mark.parametrize('backend', ['numpy', 'torch'])
def test_argsort_descending_ties_matches_python_and_extremes(backend):
    setup(backend)
    rng = np.random.RandomState(3)
    for dt in ['int64', 'int32', 'float32', 'float64', 'bool']:
        x = rng.randint(0, 3, size=(4, 5, 6)).astype(dt)
        for ax in range(3):
            for desc in (False, True):
                r = N(B.argsort(x, axis=ax, descending=desc))
                assert r.dtype == np.int64
                xs = np.moveaxis(x, ax, -1).reshape(-1, x.shape[ax])
                rr = np.moveaxis(r, ax, -1).reshape(-1, x.shape[ax])
                for row, ir in zip(xs, rr):
                    ref = sorted(range(len(row)), key=lambda i: (-int(row[i]) if desc else int(row[i]), i))
                    assert list(ir) == ref
    big = np.array([np.iinfo(np.int64).min, 0, np.iinfo(np.int64).max, np.iinfo(np.int64).min])
    assert list(N(B.argsort(big, descending=True))) == [2, 1, 0, 3]
    assert list(N(B.argsort(big))) == [0, 3, 1, 2]
    u = np.array([0, 255, 3, 255], dtype=np.uint8)
    assert list(N(B.argsort(u, descending=True))) == [1, 3, 2, 0]


@pytest.mark.parametrize('backend', ['numpy', 'torch'])
def test_error_types_match(backend):
    setup(backend)
    x = np.ones((2, 3))
    with pytest.raises(ValueError):
        B.tril(np.ones(3))
    with pytest.raises(ValueError):
        B.tril([1, 2])
    with pytest.raises(IndexError):
        B.take_along_axis(x, np.array([[3], [0]]), 1)
    with pytest.raises(IndexError):
        B.take_along_axis(x, np.array([[-4], [0]]), 1)
    with pytest.raises(ValueError):
        B.take_along_axis(x, np.array([0, 1]), 1)
    for f in (lambda: B.cumsum(x, axis=2), lambda: B.cumsum(x, axis=-3), lambda: B.argsort(x, axis=2),
              lambda: B.take_along_axis(x, np.zeros((2, 1), dtype=int), 2)):
        with pytest.raises(IndexError):
            f()
    with pytest.raises(TypeError):
        B.take_along_axis(x, np.zeros((2, 1), dtype=int))


@pytest.mark.parametrize('backend', ['numpy', 'torch'])
def test_inputs_not_modified_and_lists(backend):
    setup(backend)
    x = np.arange(9.).reshape(3, 3); c = x.copy()
    B.tril(x); B.cumsum(x, axis=0); B.take_along_axis(x, [[0], [1], [2]], 1); B.argsort(x); B.erf(x); B.sin(x)
    assert (x == c).all()
    assert N(B.tril([[1, 2], [3, 4]]), ).tolist() == [[1, 0], [3, 4]]
    assert N(B.cumsum([[1, 2], [3, 4]])).tolist() == [1, 3, 6, 10]
    assert N(B.argsort([3, 1, 3, 2], descending=True)).tolist() == [0, 2, 3, 1]
    assert isinstance(B.sin(0.0), float) and isinstance(B.erf(1), float) and B.cos(0) == 1.0
    assert N(B.erf([-1.0, 0.5])).tolist() == pytest.approx([-0.8427007929497149, 0.5204998778130465], abs=1e-15)


@pytest.mark.parametrize('backend', ['numpy', 'torch'])
def test_erf_float32_accuracy_and_dtype(backend):
    setup(backend, floatx='float32')
    from decimal import Decimal
    xs = np.linspace(-6, 6, 241).astype('float32')
    r = B.erf(xs)
    assert str(N(r).dtype) == 'float32'
    ref = np.array([math.erf(float(v)) for v in xs])
    assert np.abs(N(r) - ref).max() < 1e-6
    assert str(N(B.erf(np.array([True, False]))).dtype) == 'float64'
    assert str(N(B.sin(np.array([1, 2], dtype=np.int32))).dtype) == 'float64'
    assert str(N(B.cumsum(np.array([True, True]))).dtype) == 'int64'
    assert str(N(B.cumsum(np.array([1, 2], dtype=np.int8))).dtype) == 'int64'


def test_torch_autograd_take_along_axis_broadcast_matches_tape():
    pytest.importorskip('torch')
    import torch
    x = np.random.RandomState(5).randn(1, 3); idx = np.array([[2, 1], [0, 0], [1, 2]]); R = np.random.RandomState(6).randn(3, 2)
    setup('numpy', 'auto')
    gt = autodiff.gradient(lambda v: B.sum(B.multiply(B.take_along_axis(v, idx, 1), R)))(x)
    setup('torch', 'auto')
    xt = torch.tensor(x, requires_grad=True)
    (B.take_along_axis(xt, idx, 1) * torch.tensor(R)).sum().backward()
    assert np.allclose(xt.grad.numpy(), gt, atol=1e-12)
