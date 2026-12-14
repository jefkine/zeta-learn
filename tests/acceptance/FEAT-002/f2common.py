# -*- coding: utf-8 -*-
"""Shared helpers of the FEAT-002 acceptance tests. Only the public interface of the library is used. numpy is used here to
build inputs and to compare, which is allowed in tests; the EXPECTED values come from Python's `math`, the `decimal` module and
plain Python loops over flat lists (never from a numpy function of the same name as the function under test). torch is
imported lazily, inside functions."""

import itertools
import math
import os
import subprocess
from decimal import Decimal, localcontext

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..'))

BACKENDS = ['numpy', 'torch']
NEW      = ['sin', 'cos', 'erf', 'tril', 'cumsum', 'take_along_axis', 'argsort']
SIX      = ['sin', 'cos', 'erf', 'tril', 'cumsum', 'take_along_axis']

DTYPES = ['float32', 'float64', 'int32', 'int64', 'bool']
FLOAT_RULE = {'float32': 'float32', 'float64': 'float64', 'int32': 'float64', 'int64': 'float64', 'bool': 'float64'}


def need(backend_name):
    if backend_name == 'torch':
        pytest.importorskip('torch')


def run(cmd, timeout = 3000, extra_env = None, drop_env = ('ZTLEARN_BACKEND', 'ZTLEARN_DIFF', 'PYTHONHASHSEED'), cwd = None):
    env = {k: v for k, v in os.environ.items() if k not in drop_env}
    env['PYTHONPATH'] = os.pathsep.join([ROOT, env.get('PYTHONPATH', '')])
    env['MPLBACKEND'] = 'Agg'
    env.update(extra_env or {})
    return subprocess.run(cmd, capture_output = True, text = True, env = env, cwd = cwd or ROOT, timeout = timeout)


# ------------------------------------------------------------------ configuration and conversion

def setup(backend_name = 'numpy', mode = 'manual', floatx = 'float64'):
    from ztlearn import backend as B
    need(backend_name)
    B.set_backend(backend_name)
    B.set_floatx(floatx)
    B.set_differentiation(mode)
    return B


def to_np(x):
    if hasattr(x, 'detach') and hasattr(x, 'cpu'):
        return np.array(x.detach().cpu().numpy(), copy = True)
    return np.array(x, copy = True)


def is_tensor(x):
    import torch
    return isinstance(x, torch.Tensor)


def to_torch(x):
    import torch
    if isinstance(x, np.ndarray):
        return torch.from_numpy(np.array(x, copy = True))
    return x


def given(backend_name, a):
    """ the array as the backend's native input form: a tensor on torch, an array on numpy """
    return to_torch(a) if backend_name == 'torch' else a.copy()


def make(dtype, shape, seed = 1, kind = 'general'):
    """ deterministic input of the named dtype. 'general': floats in [-2, 2], ints in [-3, 3], bools random with both values present.
    'positive': values never zero (so that tril and masks are visible) """
    rng = np.random.RandomState(seed)
    if dtype == 'bool':
        out = np.array(rng.rand(*shape) > 0.35, dtype = np.bool_, ndmin = 0)
        if out.size > 1:
            out.flat[0] = True
        return np.asarray(out, dtype = np.bool_)
    if dtype in ('int32', 'int64'):
        base = rng.randint(1, 8, size = shape) if kind == 'positive' else rng.randint(-3, 4, size = shape)
        return np.asarray(base, dtype = dtype)
    base = rng.uniform(0.5, 2.5, size = shape) if kind == 'positive' else rng.uniform(-2., 2., size = shape)
    return np.asarray(base, dtype = dtype)


def pmap(fn, a):
    """ fn applied to each element in a Python loop; float64 result of the shape of a """
    a = np.asarray(a)
    return np.array([fn(v) for v in a.ravel().tolist()], dtype = np.float64).reshape(a.shape)


# ------------------------------------------------------------------ plain Python references over flat lists

def strides_of(shape):
    out, acc = [], 1
    for n in reversed(shape):
        out.append(acc)
        acc *= n
    return list(reversed(out))


def unravel(flat_index, shape):
    idx = []
    for n in reversed(shape):
        idx.append(flat_index % n if n else 0)
        flat_index //= n if n else 1
    return tuple(reversed(idx))


def lanes(shape, axis):
    """ for each lane along axis, the list of flat (row-major) indices of its elements """
    strides = strides_of(shape)
    others  = [i for i in range(len(shape)) if i != axis]
    out = []
    for pos in itertools.product(*[range(shape[i]) for i in others]):
        base = sum(p * strides[i] for p, i in zip(pos, others))
        out.append([base + j * strides[axis] for j in range(shape[axis])])
    return out


def norm_axis(axis, ndim):
    if not -ndim <= axis < ndim:
        raise IndexError('axis out of range')
    return axis % ndim


def ref_tril(a, k = 0):
    a = np.asarray(a)
    assert a.ndim >= 2
    shape, vals = a.shape, a.ravel().tolist()
    zero = False if a.dtype == np.bool_ else (0 if a.dtype.kind in 'iu' else 0.0)
    out  = []
    for flat, v in enumerate(vals):
        i, j = unravel(flat, shape)[-2:]
        out.append(v if j - i <= k else zero)
    return np.array(out, dtype = a.dtype).reshape(shape)


def ref_cumsum(a, axis = None, reverse = False):
    """ running sum in plain Python (exact integers; floats added in order); the dtype of the result is float64 or int64 """
    a    = np.asarray(a)
    vals = a.ravel().tolist()
    if axis is None:
        shape, lane_list = (len(vals),), [list(range(len(vals)))]
        axis = 0
    else:
        shape = a.shape
        axis  = norm_axis(axis, a.ndim)
        lane_list = lanes(shape, axis)
    out = [0] * len(vals)
    for lane in lane_list:
        run_sum = 0
        for flat in (reversed(lane) if reverse else lane):
            run_sum += int(vals[flat]) if a.dtype.kind in 'biu' else vals[flat]
            out[flat] = run_sum
    dt = np.int64 if a.dtype.kind in 'biu' else np.float64
    return np.array(out, dtype = dt).reshape(shape)


def ref_take_along_axis(x, indices, axis):
    x, indices = np.asarray(x), np.asarray(indices)
    assert x.ndim == indices.ndim
    axis = norm_axis(axis, x.ndim)
    shape = tuple(indices.shape[d] if d == axis else max(x.shape[d], indices.shape[d]) if 1 in (x.shape[d], indices.shape[d]) else x.shape[d]
                  for d in range(x.ndim))
    for d in range(x.ndim):
        if d != axis:
            assert x.shape[d] == shape[d] or x.shape[d] == 1
            assert indices.shape[d] == shape[d] or indices.shape[d] == 1
    xs, xstr = x.shape, strides_of(x.shape)
    istr     = strides_of(indices.shape)
    xv, iv   = x.ravel().tolist(), indices.ravel().tolist()
    out = []
    total = 1
    for n in shape:
        total *= n
    for flat in range(total):
        pos = unravel(flat, shape)
        ipos = sum((0 if indices.shape[d] == 1 else pos[d]) * istr[d] for d in range(x.ndim))
        pick = iv[ipos]
        if pick < 0:
            pick += xs[axis]
        assert 0 <= pick < xs[axis]
        xpos = sum((pick if d == axis else (0 if xs[d] == 1 else pos[d])) * xstr[d] for d in range(x.ndim))
        out.append(xv[xpos])
    return np.array(out, dtype = x.dtype).reshape(shape)


def ref_scatter(x_shape, indices, axis, grad):
    """ the gradient of take_along_axis with respect to x: grad added at the picked positions (sum for repeated picks) """
    indices, grad = np.asarray(indices), np.asarray(grad)
    axis  = norm_axis(axis, len(x_shape))
    xstr  = strides_of(x_shape)
    istr  = strides_of(indices.shape)
    iv, gv = indices.ravel().tolist(), grad.ravel().tolist()
    out = [0.0] * int(np.prod(x_shape, dtype = np.int64))
    for flat, g in enumerate(gv):
        pos  = unravel(flat, grad.shape)
        ipos = sum((0 if indices.shape[d] == 1 else pos[d]) * istr[d] for d in range(len(x_shape)))
        pick = iv[ipos]
        if pick < 0:
            pick += x_shape[axis]
        xpos = sum((pick if d == axis else (0 if x_shape[d] == 1 else pos[d])) * xstr[d] for d in range(len(x_shape)))
        out[xpos] += g
    return np.array(out, dtype = np.float64).reshape(x_shape)


def ref_argsort(a, axis = -1, descending = False):
    """ stable: among equal values the lower index first, in both directions """
    a = np.asarray(a)
    axis = norm_axis(axis, a.ndim)
    vals = [int(v) if a.dtype.kind in 'b' else v for v in a.ravel().tolist()]
    out  = [0] * len(vals)
    for lane in lanes(a.shape, axis):
        keys  = [vals[f] for f in lane]
        order = sorted(range(len(lane)), key = (lambda i: -keys[i]) if descending else (lambda i: keys[i]))
        for rank, i in enumerate(order):
            out[lane[rank]] = i
    return np.array(out, dtype = np.int64).reshape(a.shape)


# ------------------------------------------------------------------ erf with the decimal module (40 digits and more)

def _pi(prec):
    with localcontext() as ctx:
        ctx.prec = prec + 10

        def atan_inv(n):
            n2, term, total, k = n * n, Decimal(1) / n, Decimal(0), 0
            while abs(term) > Decimal(10) ** (-(prec + 8)):
                total += term / (2 * k + 1) * (1 if k % 2 == 0 else -1)
                term  /= n2
                k     += 1
            return total
        return 16 * atan_inv(Decimal(5)) - 4 * atan_inv(Decimal(239))


def erf_series(t):
    """ 2/sqrt(pi) * sum (-1)^n t^(2n+1) / (n! (2n+1)) for a Decimal t >= 0 """
    with localcontext() as ctx:
        ctx.prec = 100
        t2, term, total, n = t * t, t, Decimal(0), 0
        while True:
            total += term / (2 * n + 1)
            n     += 1
            term   = -term * t2 / n
            if abs(term) < Decimal(10) ** -90 and n > 5:
                break
        return 2 * total / _pi(90).sqrt()


def erfc_fraction(t, depth = 1500):
    """ exp(-t^2) / sqrt(pi) / (t + (1/2)/(t + 1/(t + (3/2)/(t + ...)))) for a Decimal t > 0 """
    with localcontext() as ctx:
        ctx.prec = 100
        f = t
        for k in range(depth, 0, -1):
            f = t + (Decimal(k) / 2) / f
        return (-t * t).exp() / _pi(90).sqrt() / f


def decimal_diff(a, b):
    """ a - b computed with 60 digits (the default context has 28), as a float """
    with localcontext() as ctx:
        ctx.prec = 60
        return float(Decimal(a) - Decimal(b))


_ERF_CACHE = {}


def erf_decimal(x):
    """ erf of the float x as a Decimal (the exact value of the float is used); series for |x| <= 3, 1 - erfc by continued fraction beyond """
    x = float(x)
    if x in _ERF_CACHE:
        return _ERF_CACHE[x]
    if x == 0.0:
        out = Decimal(0)
    elif math.isinf(x):
        out = Decimal(1 if x > 0 else -1)
    else:
        t = abs(Decimal(x))
        with localcontext() as ctx:
            ctx.prec = 100
            out = erf_series(t) if t <= 3 else 1 - erfc_fraction(t)
            out = out if x > 0 else -out
    _ERF_CACHE[x] = out
    return out


# ------------------------------------------------------------------ comparison

def tol_for(dtype_name, f64 = 1e-12, f32 = 1e-5):
    return f64 if dtype_name == 'float64' else f32


def assert_same(got, ref, label = ''):
    """ shape, dtype name and values equal (exactly for integers, bools; floats must be bit-equal here) """
    g, r = to_np(got), np.asarray(ref)
    assert g.shape == r.shape, '{} shape {} != {}'.format(label, g.shape, r.shape)
    assert g.dtype.name == r.dtype.name, '{} dtype {} != {}'.format(label, g.dtype.name, r.dtype.name)
    assert np.array_equal(g, r), '{} values differ: {} vs {}'.format(label, g.ravel()[:8], r.ravel()[:8])


def assert_close(got, ref, atol, label = '', rtol = 0.0):
    g, r = to_np(got), np.asarray(ref)
    assert g.shape == r.shape, '{} shape {} != {}'.format(label, g.shape, r.shape)
    assert np.allclose(g.astype(np.float64), r.astype(np.float64), rtol = rtol, atol = atol), \
        '{} max abs diff {:.3g}'.format(label, float(np.max(np.abs(g.astype(np.float64) - r.astype(np.float64)))) if g.size else 0.0)


def dtype_name(x):
    return to_np(x).dtype.name


# ------------------------------------------------------------------ finite differences

def fd_grad(scalar_fn, x, h = 1e-6):
    """ central differences of scalar_fn (float) at the float64 array x """
    x    = np.array(x, dtype = np.float64, copy = True)
    grad = np.zeros_like(x)
    flat = x.reshape(-1)
    g    = grad.reshape(-1)
    for i in range(flat.size):
        old     = flat[i]
        flat[i] = old + h
        up      = scalar_fn(x.copy())
        flat[i] = old - h
        down    = scalar_fn(x.copy())
        flat[i] = old
        g[i]    = (up - down) / (2 * h)
    return grad


# ------------------------------------------------------------------ the gradient cases (AC-09, AC-10, AC-11)

def _u(shape, seed, lo = -2., hi = 2.):
    return np.random.RandomState(seed).uniform(lo, hi, shape)


def _idx(shape, n, seed):
    return np.random.RandomState(seed).randint(-n, n, size = shape).astype(np.int64)


GRAD_CASES = []   # (id, x, call(B, x) -> output, closed(x, R) -> gradient array)


def _elementwise(name, derivative, lo, hi):
    for tag, shape in [('0d', ()), ('1d', (6,)), ('2d', (3, 4)), ('3d', (2, 3, 4)), ('empty', (0, 3))]:
        GRAD_CASES.append(('{}-{}'.format(name, tag), name, _u(shape, 3, lo, hi), (lambda B, x, n = name: getattr(B, n)(x)),
                           (lambda x, R, d = derivative: R * pmap(d, x))))


_elementwise('sin', math.cos, -3., 3.)
_elementwise('cos', lambda v: -math.sin(v), -3., 3.)
_elementwise('erf', lambda v: 2. / math.sqrt(math.pi) * math.exp(-v * v), -2.5, 2.5)

for _tag, _shape in [('square', (4, 4)), ('wide', (3, 5)), ('tall', (5, 3)), ('batch4d', (2, 3, 4, 4)), ('empty', (0, 3))]:
    for _k in (-1, 0, 2):
        GRAD_CASES.append(('tril-{}-k{}'.format(_tag, _k), 'tril', _u(_shape, 4), (lambda B, x, k = _k: B.tril(x, k = k)), (lambda x, R, k = _k: ref_tril(R, k))))

for _tag, _shape, _axis in [('1d', (6,), 0), ('2d-ax0', (3, 4), 0), ('2d-ax1', (3, 4), 1), ('2d-neg1', (3, 4), -1), ('3d-ax1', (2, 3, 4), 1), ('3d-ax2', (2, 3, 4), 2),
                            ('2d-none', (3, 4), None), ('3d-none', (2, 3, 4), None), ('empty-ax1', (0, 3), 1)]:
    GRAD_CASES.append(('cumsum-' + _tag, 'cumsum', _u(_shape, 5), (lambda B, x, a = _axis: B.cumsum(x, axis = a)),
                       (lambda x, R, a = _axis: ref_cumsum(R, a, reverse = True).reshape(x.shape))))

for _tag, _shape, _ishape, _axis in [('axis1', (3, 4), (3, 2), 1), ('axis0', (4, 3), (2, 3), 0), ('repeated', (3, 4), (3, 6), 1), ('bcast-x', (1, 4), (3, 2), 1),
                                     ('bcast-idx', (3, 4), (1, 2), 1), ('3d-last', (2, 3, 4), (2, 3, 2), -1), ('4d', (2, 2, 3, 3), (2, 2, 3, 2), 3)]:
    _ix = _idx(_ishape, _shape[_axis], 6)
    if _tag == 'repeated':
        _ix = np.array([[1, 1, 1, 3, 3, -1]] * 3, dtype = np.int64)
    GRAD_CASES.append(('take_along_axis-' + _tag, 'take_along_axis', _u(_shape, 7), (lambda B, x, i = _ix, a = _axis: B.take_along_axis(x, i, axis = a)),
                       (lambda x, R, i = _ix, a = _axis: ref_scatter(x.shape, i, a, R))))
