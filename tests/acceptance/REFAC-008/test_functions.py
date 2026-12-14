# -*- coding: utf-8 -*-
"""REFAC-008 AC-04 (function conformance with the numpy backend), AC-05 (numpy arrays, lists, Python numbers),
AC-06 (information and conversion, float type), AC-08 (in-place-or-return, no argument written).
The expected values are what the numpy backend's own functions give (the module is called directly)."""

import math

import numpy as np
import pytest

import t8common as common

F32, F64, I64, BOOL = np.float32, np.float64, np.int64, np.bool_
FLOATS = (F32, F64)
NUM    = (F32, F64, I64)
ALL4   = (F32, F64, I64, BOOL)


def A(dt, shape, pos = False, seed = 1):
    """ deterministic test array of dtype dt. floats in [-2, 2] (or [0.5, 2.5] when pos), ints in [-3, 3] ([1, 5] when pos),
    bools random """
    rng = np.random.RandomState(seed)
    if dt is BOOL:
        out = np.asarray(rng.rand(*shape) > 0.5)
        if out.size > 1:
            out.flat[0], out.flat[-1] = True, False
        return np.asarray(out, dtype = BOOL)
    if dt is I64:
        return np.asarray(rng.randint(1, 6, size = shape) if pos else rng.randint(-3, 4, size = shape), dtype = I64)
    return np.asarray(rng.uniform(0.5, 2.5, size = shape) if pos else rng.uniform(-2., 2., size = shape), dtype = dt)


CASES = []   # (id, name, args, kwargs)


def add(name, dts, makers):
    """ makers: list of (tag, function dt -> (args, kwargs)) """
    for dt in dts:
        for tag, maker in makers:
            args, kwargs = maker(dt)
            CASES.append(('{}-{}-{}'.format(name, np.dtype(dt).name, tag), name, args, kwargs))


# ------------------------------------------------------------------ creation (values; dtype rules are in AC-06)

add('zeros_like', ALL4, [('2d', lambda dt: ((A(dt, (3, 4)),), {})), ('0d', lambda dt: ((A(dt, ()),), {})),
                         ('empty', lambda dt: ((A(dt, (0, 3)),), {})), ('dtype', lambda dt: ((A(dt, (2, 3)),), {'dtype': 'float32'}))])
add('ones_like',  ALL4, [('2d', lambda dt: ((A(dt, (3, 4)),), {})), ('0d', lambda dt: ((A(dt, ()),), {})),
                         ('dtype', lambda dt: ((A(dt, (2, 3)),), {'dtype': 'int64'}))])
add('tile', NUM, [('int', lambda dt: ((A(dt, (2, 3)), 2), {})), ('tuple', lambda dt: ((A(dt, (2, 3)), (2, 1, 2)), {})),
                  ('1d', lambda dt: ((A(dt, (4,)), (3, 2)), {}))])
add('diag', NUM, [('1d', lambda dt: ((A(dt, (4,)),), {})), ('2d', lambda dt: ((A(dt, (4, 4)),), {})),
                  ('k1', lambda dt: ((A(dt, (3,)), 1), {})), ('k-1', lambda dt: ((A(dt, (4, 4)), -1), {})),
                  ('rect', lambda dt: ((A(dt, (3, 5)), 1), {}))])
for _ix in ('xy', 'ij'):
    add('meshgrid', (F64, I64), [('2-' + _ix, lambda dt, i = _ix: ((A(dt, (3,)), A(dt, (4,), seed = 2)), {'indexing': i})),
                                 ('3-' + _ix, lambda dt, i = _ix: ((A(dt, (2,)), A(dt, (3,), seed = 2), A(dt, (2,), seed = 3)), {'indexing': i}))])
for _name, _shape in [('zeros', (2, 3)), ('ones', (2, 3)), ('zeros', ()), ('ones', (0, 2))]:
    CASES.append(('{}-{}'.format(_name, _shape), _name, (_shape,), {'dtype': 'float64'}))
    CASES.append(('{}-{}-int'.format(_name, _shape), _name, (_shape,), {'dtype': 'int64'}))
CASES.append(('full-float', 'full', ((2, 3), 2.5), {'dtype': 'float64'}))
CASES.append(('full-int', 'full', ((2, 3), 7), {'dtype': 'int64'}))
CASES.append(('full-bool', 'full', ((2,), True), {'dtype': 'bool'}))
CASES.append(('eye-3', 'eye', (3,), {'dtype': 'float64'}))
CASES.append(('eye-2x4', 'eye', (2, 4), {'dtype': 'float32'}))
CASES.append(('eye-int', 'eye', (3,), {'dtype': 'int64'}))
CASES.append(('arange-stop', 'arange', (5,), {}))
CASES.append(('arange-start-stop', 'arange', (2, 9), {}))
CASES.append(('arange-step', 'arange', (1, 10, 3), {}))
CASES.append(('arange-float', 'arange', (0.0, 1.0, 0.25), {}))
CASES.append(('arange-keyword', 'arange', (), {'start': 5}))
CASES.append(('arange-negative-step', 'arange', (5, 0, -2), {}))
CASES.append(('arange-dtype', 'arange', (4,), {'dtype': 'float32'}))
CASES.append(('arange-empty', 'arange', (0,), {}))
CASES.append(('asarray-int-list', 'asarray', ([[1, 2], [3, 4]],), {}))
CASES.append(('asarray-float-list', 'asarray', ([1.5, 2.5],), {}))
CASES.append(('asarray-bool-list', 'asarray', ([True, False],), {}))
CASES.append(('asarray-tuple', 'asarray', ((1, 2, 3),), {}))
CASES.append(('asarray-scalar', 'asarray', (3,), {}))
CASES.append(('asarray-float-scalar', 'asarray', (3.5,), {}))
CASES.append(('asarray-dtype', 'asarray', ([1, 2],), {'dtype': 'float32'}))
CASES.append(('asarray-dtype64', 'asarray', ([1, 2],), {'dtype': 'float64'}))
CASES.append(('asarray-empty-list', 'asarray', ([],), {}))
for _dt in ALL4:
    CASES.append(('asarray-array-' + np.dtype(_dt).name, 'asarray', (A(_dt, (2, 3)),), {}))
    CASES.append(('asarray-array-0d-' + np.dtype(_dt).name, 'asarray', (A(_dt, ()),), {}))
CASES.append(('asarray-array-cast', 'asarray', (A(F64, (2, 2)),), {'dtype': 'float32'}))

# ------------------------------------------------------------------ elementwise

SHAPES_UNARY = [('2d', (3, 4)), ('0d', ()), ('empty', (0, 3)), ('3d', (2, 3, 2))]


def unary(name, dts, pos = False):
    add(name, dts, [(tag, lambda dt, s = shape: ((A(dt, s, pos = pos),), {})) for tag, shape in SHAPES_UNARY])


unary('exp', NUM)
unary('log', NUM, pos = True)
unary('sqrt', NUM, pos = True)
unary('square', NUM)
unary('abs', NUM)
unary('tanh', NUM)
unary('sign', NUM)
unary('expm1', FLOATS)
unary('reciprocal', FLOATS, pos = True)
unary('round', NUM)
add('round', FLOATS, [('decimals2', lambda dt: ((A(dt, (3, 4)), 2), {})), ('decimals-kw', lambda dt: ((A(dt, (3, 4)),), {'decimals': 1}))])
CASES.append(('round-half-even', 'round', (np.array([0.5, 1.5, 2.5, -0.5, -1.5, 3.5]),), {}))

# FEAT-002: sine, cosine and error function (float rule: integer and bool arrays give float64)
unary('sin', ALL4)
unary('cos', ALL4)
unary('erf', ALL4)
CASES.append(('sin-large-f64', 'sin', (np.linspace(-20., 20., 41),), {}))
CASES.append(('cos-large-f32', 'cos', (np.linspace(-20., 20., 41, dtype = F32),), {}))
CASES.append(('erf-extremes-f64', 'erf', (np.array([-np.inf, -8., -6., -1e-300, 0., 1e-300, 6., 8., np.inf]),), {}))
CASES.append(('erf-extremes-f32', 'erf', (np.array([-np.inf, -8., -6., -1., 0., 1e-30, 6., 8., np.inf], dtype = F32),), {}))
CASES.append(('erf-grid-f64', 'erf', (np.linspace(-6., 6., 49),), {}))

BIN_SHAPES = [('same', (3, 4), (3, 4)), ('row', (3, 4), (4,)), ('col', (3, 1), (1, 4)), ('0d-vec', (), (3,)),
              ('empty', (0, 3), (3,)), ('0d-0d', (), ())]


def binary(name, dts, pos2 = False, pos1 = False, shapes = BIN_SHAPES):
    makers = [(tag, lambda dt, a = a, b = b: ((A(dt, a, pos = pos1, seed = 1), A(dt, b, pos = pos2, seed = 2)), {})) for tag, a, b in shapes]
    add(name, dts, makers)


binary('add', ALL4)
binary('subtract', NUM)
binary('multiply', ALL4)
binary('divide', NUM, pos2 = True)
binary('maximum', ALL4)
binary('minimum', ALL4)
binary('power', FLOATS, pos1 = True)
binary('power', (I64,), pos1 = True, pos2 = True)
binary('logaddexp', FLOATS)
for _name in ('add', 'subtract', 'multiply', 'divide', 'maximum', 'minimum'):
    add(_name, NUM, [('pyint', lambda dt: ((A(dt, (3, 4), pos = True), 2), {})), ('pyint-left', lambda dt: ((2, A(dt, (3, 4), pos = True)), {}))])
    add(_name, FLOATS, [('pyfloat', lambda dt: ((A(dt, (3, 4), pos = True), 2.5), {})), ('pyfloat-left', lambda dt: ((2.5, A(dt, (3, 4), pos = True)), {}))])
add('power', FLOATS, [('pyfloat', lambda dt: ((A(dt, (3, 4), pos = True), 2.0), {})), ('square', lambda dt: ((A(dt, (3, 4)), 2), {})),
                      ('neg-exp', lambda dt: ((A(dt, (3, 4), pos = True), -0.5), {}))])
CASES.append(('add-f32-f64', 'add', (A(F32, (3,)), A(F64, (3,))), {}))
CASES.append(('multiply-f64-f32', 'multiply', (A(F64, (3,)), A(F32, (3,))), {}))

add('clip', FLOATS, [('both', lambda dt: ((A(dt, (3, 4)), -0.5, 0.5), {})), ('min', lambda dt: ((A(dt, (3, 4)), -0.5, None), {})),
                     ('max', lambda dt: ((A(dt, (3, 4)),), {'max': 0.5})), ('kw', lambda dt: ((A(dt, (3, 4)),), {'min': -1.0, 'max': 1.0}))])
add('clip', (I64,), [('both', lambda dt: ((A(dt, (3, 4)), -1, 2), {})), ('max', lambda dt: ((A(dt, (3, 4)),), {'max': 1}))])
add('clip', (F64,), [('empty', lambda dt: ((A(dt, (0, 3)), -1.0, 1.0), {})), ('0d', lambda dt: ((A(dt, ()), -0.1, 0.1), {}))])
add('where', ALL4, [('same', lambda dt: ((A(BOOL, (3, 4), seed = 5), A(dt, (3, 4), seed = 1), A(dt, (3, 4), seed = 2)), {})),
                    ('broadcast', lambda dt: ((A(BOOL, (3, 1), seed = 5), A(dt, (3, 4), seed = 1), A(dt, (4,), seed = 2)), {})),
                    ('empty', lambda dt: ((A(BOOL, (0, 3), seed = 5), A(dt, (0, 3), seed = 1), A(dt, (3,), seed = 2)), {}))])
CASES.append(('where-f64-scalar', 'where', (A(BOOL, (3, 4), seed = 5), A(F64, (3, 4)), 0.0), {}))

# ------------------------------------------------------------------ reductions

AXES = [('none', None, False), ('0', 0, False), ('1', 1, False), ('neg1', -1, False), ('none-keep', None, True),
        ('1-keep', 1, True), ('neg1-keep', -1, True), ('0-keep', 0, True)]


def reduction(name, dts, tuple_axis = False, pos = False, extra = ()):
    makers = [(tag, lambda dt, ax = ax, kd = kd: ((A(dt, (3, 4), pos = pos),), {'axis': ax, 'keepdims': kd})) for tag, ax, kd in AXES]
    makers.append(('positional', lambda dt: ((A(dt, (3, 4), pos = pos), 1), {})))
    makers.append(('default', lambda dt: ((A(dt, (3, 4), pos = pos),), {})))
    makers.append(('3d-neg2', lambda dt: ((A(dt, (2, 3, 4), pos = pos), -2), {'keepdims': True})))
    if tuple_axis:
        makers.append(('tuple', lambda dt: ((A(dt, (2, 3, 4), pos = pos),), {'axis': (0, 2)})))
        makers.append(('tuple-keep', lambda dt: ((A(dt, (2, 3, 4), pos = pos),), {'axis': (0, 2), 'keepdims': True})))
        makers.append(('tuple-neg', lambda dt: ((A(dt, (2, 3, 4), pos = pos),), {'axis': (-1, 1)})))
    makers.append(('1d', lambda dt: ((A(dt, (5,), pos = pos),), {})))
    for tag, maker in extra:
        makers.append((tag, maker))
    add(name, dts, makers)


reduction('sum', ALL4, tuple_axis = True, extra = [('0d', lambda dt: ((A(dt, ()),), {})), ('empty-none', lambda dt: ((A(dt, (0, 3)),), {})),
                                                   ('empty-0', lambda dt: ((A(dt, (0, 3)),), {'axis': 0})), ('empty-1', lambda dt: ((A(dt, (0, 3)),), {'axis': 1}))])
reduction('mean', NUM, tuple_axis = True, extra = [('0d', lambda dt: ((A(dt, ()),), {}))])
reduction('var', NUM, tuple_axis = True)
reduction('std', NUM, tuple_axis = True)
reduction('max', ALL4, tuple_axis = True)
reduction('min', ALL4, tuple_axis = True)
reduction('prod', NUM)
reduction('prod', (BOOL,))
reduction('ptp', NUM)
reduction('argmax', ALL4)
reduction('argmin', ALL4)
reduction('any', ALL4, extra = [('empty-0', lambda dt: ((A(dt, (0, 3)),), {'axis': 0}))])
reduction('all', ALL4, extra = [('empty-0', lambda dt: ((A(dt, (0, 3)),), {'axis': 0}))])
reduction('count_nonzero', ALL4)
CASES.append(('max-ties', 'argmax', (np.array([[1., 3., 3.], [2., 2., 1.]]),), {'axis': 1}))
CASES.append(('min-ties', 'argmin', (np.array([[1., 3., 1.], [2., 2., 1.]]),), {'axis': 1}))
CASES.append(('max-nan', 'max', (np.array([1., np.nan, 3.]),), {}))
CASES.append(('count_nonzero-zero', 'count_nonzero', (np.zeros((2, 3)),), {'axis': 0}))

# ------------------------------------------------------------------ linear algebra


def wellc(dt, shape, seed = 1):
    """ a well conditioned square or rectangular matrix """
    rng = np.random.RandomState(seed)
    n, m = shape
    return np.asarray(3. * np.eye(n, m) + 0.3 * rng.randn(n, m), dtype = dt)


add('matmul', NUM, [('2d', lambda dt: ((A(dt, (3, 4)), A(dt, (4, 2), seed = 2)), {})), ('3d-2d', lambda dt: ((A(dt, (2, 3, 4)), A(dt, (4, 2), seed = 2)), {})),
                    ('1d-2d', lambda dt: ((A(dt, (4,)), A(dt, (4, 2), seed = 2)), {})), ('2d-1d', lambda dt: ((A(dt, (3, 4)), A(dt, (4,), seed = 2)), {})),
                    ('1d-1d', lambda dt: ((A(dt, (4,)), A(dt, (4,), seed = 2)), {})), ('3d-3d', lambda dt: ((A(dt, (2, 3, 4)), A(dt, (2, 4, 2), seed = 2)), {})),
                    ('bcast', lambda dt: ((A(dt, (2, 1, 3, 4)), A(dt, (5, 4, 2), seed = 2)), {})), ('empty', lambda dt: ((A(dt, (0, 4)), A(dt, (4, 2), seed = 2)), {}))])
add('transpose', ALL4, [('2d', lambda dt: ((A(dt, (3, 4)),), {})), ('3d', lambda dt: ((A(dt, (2, 3, 4)),), {})), ('axes', lambda dt: ((A(dt, (2, 3, 4)), (2, 0, 1)), {})),
                        ('axes-kw', lambda dt: ((A(dt, (2, 3, 4)),), {'axes': (1, 0, 2)})), ('1d', lambda dt: ((A(dt, (4,)),), {})),
                        ('0d', lambda dt: ((A(dt, ()),), {})), ('neg-axes', lambda dt: ((A(dt, (2, 3, 4)), (-1, 0, 1)), {})),
                        ('empty', lambda dt: ((A(dt, (0, 3)),), {}))])
add('tensordot', FLOATS, [('default', lambda dt: ((A(dt, (3, 4)), A(dt, (3, 4), seed = 2)), {})), ('axes1', lambda dt: ((A(dt, (3, 4)), A(dt, (4, 2), seed = 2)), {'axes': 1})),
                          ('pair', lambda dt: ((A(dt, (2, 3, 4)), A(dt, (4, 3), seed = 2)), {'axes': ([1, 2], [1, 0])})),
                          ('axes0', lambda dt: ((A(dt, (3,)), A(dt, (4,), seed = 2)), {'axes': 0})),
                          ('4d', lambda dt: ((A(dt, (2, 3, 4, 2)), A(dt, (3, 4, 2, 5), seed = 2)), {'axes': ([1, 2, 3], [0, 1, 2])}))])
add('linalg_norm', FLOATS, [('default', lambda dt: ((A(dt, (3, 4)),), {})), ('axis1', lambda dt: ((A(dt, (3, 4)),), {'axis': 1})), ('axis0-keep', lambda dt: ((A(dt, (3, 4)),), {'axis': 0, 'keepdims': True})),
                            ('1d', lambda dt: ((A(dt, (6,)),), {})), ('ord1-vec', lambda dt: ((A(dt, (6,)),), {'ord': 1})), ('inf-vec', lambda dt: ((A(dt, (6,)),), {'ord': np.inf})),
                            ('ord1-mat', lambda dt: ((A(dt, (3, 4)),), {'ord': 1})), ('inf-mat', lambda dt: ((A(dt, (3, 4)),), {'ord': np.inf})),
                            ('fro', lambda dt: ((A(dt, (3, 4)),), {'ord': 'fro'})), ('ord2-axis', lambda dt: ((A(dt, (3, 4)),), {'ord': 2, 'axis': 1})),
                            ('ord3-axis', lambda dt: ((A(dt, (3, 4)),), {'ord': 3, 'axis': 0})), ('3d-axis', lambda dt: ((A(dt, (2, 3, 4)),), {'axis': (1, 2)})),
                            ('keep-all', lambda dt: ((A(dt, (3, 4)),), {'keepdims': True}))])
add('linalg_norm', (I64,), [('default', lambda dt: ((A(dt, (3, 4)),), {})), ('axis1', lambda dt: ((A(dt, (3, 4)),), {'axis': 1}))])
add('linalg_inv', FLOATS, [('3x3', lambda dt: ((wellc(dt, (3, 3)),), {})), ('batched', lambda dt: ((np.stack([wellc(dt, (3, 3), 1), wellc(dt, (3, 3), 2)]),), {}))])
add('linalg_pinv', FLOATS, [('tall', lambda dt: ((wellc(dt, (4, 3)),), {})), ('wide', lambda dt: ((wellc(dt, (3, 4)),), {})), ('square', lambda dt: ((wellc(dt, (3, 3)),), {}))])
add('linalg_svd', FLOATS, [('tall-full', lambda dt: ((wellc(dt, (4, 3)),), {})), ('tall-thin', lambda dt: ((wellc(dt, (4, 3)),), {'full_matrices': False})),
                           ('wide-full', lambda dt: ((wellc(dt, (3, 4)),), {})), ('wide-thin', lambda dt: ((wellc(dt, (3, 4)),), {'full_matrices': False}))])

# ------------------------------------------------------------------ shape and indexing

add('reshape', ALL4, [('flat', lambda dt: ((A(dt, (3, 4)), (-1,)), {})), ('2d', lambda dt: ((A(dt, (3, 4)), (4, 3)), {})), ('neg', lambda dt: ((A(dt, (3, 4)), (2, -1, 3)), {})),
                      ('0d-to-1', lambda dt: ((A(dt, ()), (1,)), {})), ('to-0d', lambda dt: ((A(dt, (1, 1)), ()), {})), ('empty', lambda dt: ((A(dt, (0, 3)), (3, 0)), {})),
                      ('kw', lambda dt: ((A(dt, (3, 4)),), {'shape': (6, 2)}))])
add('concatenate', ALL4, [('axis0', lambda dt: (([A(dt, (2, 3)), A(dt, (3, 3), seed = 2)],), {})), ('axis1', lambda dt: (([A(dt, (2, 3)), A(dt, (2, 2), seed = 2)], 1), {})),
                          ('neg', lambda dt: (([A(dt, (2, 3)), A(dt, (2, 2), seed = 2)],), {'axis': -1})), ('three', lambda dt: (([A(dt, (2,)), A(dt, (3,), seed = 2), A(dt, (1,), seed = 3)],), {})),
                          ('with-empty', lambda dt: (([A(dt, (0, 3)), A(dt, (2, 3), seed = 2)],), {})), ('tuple', lambda dt: (((A(dt, (2, 3)), A(dt, (1, 3), seed = 2)),), {}))])
add('concatenate', (F32, F64), [('mixed-dtypes', lambda dt: (([A(F32, (2, 3)), A(F64, (1, 3), seed = 2)],), {}))])
add('stack', ALL4, [('axis0', lambda dt: (([A(dt, (2, 3)), A(dt, (2, 3), seed = 2)],), {})), ('axis1', lambda dt: (([A(dt, (2, 3)), A(dt, (2, 3), seed = 2)], 1), {})),
                    ('axis2', lambda dt: (([A(dt, (2, 3)), A(dt, (2, 3), seed = 2)],), {'axis': 2})), ('neg', lambda dt: (([A(dt, (2, 3)), A(dt, (2, 3), seed = 2)],), {'axis': -1})),
                    ('0d', lambda dt: (([A(dt, ()), A(dt, (), seed = 2)],), {}))])
add('column_stack', NUM, [('1d', lambda dt: (([A(dt, (4,)), A(dt, (4,), seed = 2)],), {})), ('2d', lambda dt: (([A(dt, (4, 2)), A(dt, (4, 3), seed = 2)],), {})),
                          ('mixed', lambda dt: (([A(dt, (4,)), A(dt, (4, 2), seed = 2)],), {}))])
add('repeat', NUM, [('flat', lambda dt: ((A(dt, (2, 3)), 2), {})), ('axis1', lambda dt: ((A(dt, (2, 3)), 2, 1), {})), ('neg', lambda dt: ((A(dt, (2, 3)),), {'repeats': 3, 'axis': -1})),
                    ('array', lambda dt: ((A(dt, (3, 2)), [1, 2, 3], 0), {})), ('array-flat', lambda dt: ((A(dt, (2, 2)), [1, 0, 2, 1]), {})), ('zero', lambda dt: ((A(dt, (2, 3)), 0, 0), {}))])
add('repeat', (BOOL,), [('axis0', lambda dt: ((A(dt, (3, 2)), 2, 0), {}))])
add('pad', NUM, [('int', lambda dt: ((A(dt, (3, 4)), 1), {})), ('pairs', lambda dt: ((A(dt, (3, 4)), ((1, 2), (0, 1))), {})),
                 ('const', lambda dt: ((A(dt, (3, 4)), ((1, 1), (2, 0))), {'mode': 'constant', 'constant_values': 2})),
                 ('4d', lambda dt: ((A(dt, (2, 2, 3, 3)), ((0, 0), (0, 0), (1, 2), (2, 1))), {})), ('zero-width', lambda dt: ((A(dt, (2, 3)), ((0, 0), (0, 0))), {})),
                 ('pair-all', lambda dt: ((A(dt, (3, 4)), (1, 2)), {}))])
add('pad', (F64,), [('edge', lambda dt: ((A(dt, (3, 4)), ((1, 2), (2, 1))), {'mode': 'edge'})), ('reflect', lambda dt: ((A(dt, (4, 5)), ((1, 2), (2, 1))), {'mode': 'reflect'})),
                    ('float-const', lambda dt: ((A(dt, (2, 3)), 1), {'constant_values': 2.5}))])
add('pad', (BOOL,), [('int', lambda dt: ((A(dt, (2, 3)), 1), {}))])
add('expand_dims', ALL4, [('0', lambda dt: ((A(dt, (3, 4)), 0), {})), ('1', lambda dt: ((A(dt, (3, 4)), 1), {})), ('neg', lambda dt: ((A(dt, (3, 4)), -1), {})),
                          ('0d', lambda dt: ((A(dt, ()), 0), {})), ('kw', lambda dt: ((A(dt, (3,)),), {'axis': 1}))])
add('squeeze', ALL4, [('all', lambda dt: ((A(dt, (1, 3, 1)),), {})), ('axis0', lambda dt: ((A(dt, (1, 3, 1)), 0), {})), ('neg', lambda dt: ((A(dt, (1, 3, 1)),), {'axis': -1})),
                      ('nothing', lambda dt: ((A(dt, (2, 3)),), {})), ('0d', lambda dt: ((A(dt, ()),), {})), ('all-ones', lambda dt: ((A(dt, (1, 1)),), {}))])
add('roll', NUM, [('flat', lambda dt: ((A(dt, (3, 4)), 2), {})), ('axis0', lambda dt: ((A(dt, (3, 4)), -1, 0), {})), ('axis1', lambda dt: ((A(dt, (3, 4)),), {'shift': 1, 'axis': 1})),
                  ('neg-axis', lambda dt: ((A(dt, (3, 4)), 3, -1), {})), ('big', lambda dt: ((A(dt, (5,)), 12), {}))])
add('delete', NUM, [('int-axis0', lambda dt: ((A(dt, (4, 3)), 1, 0), {})), ('list-axis0', lambda dt: ((A(dt, (5, 3)), [0, 3], 0), {})), ('axis1', lambda dt: ((A(dt, (3, 4)), [1], 1), {})),
                    ('flat', lambda dt: ((A(dt, (3, 4)), [0, 5]), {})), ('array', lambda dt: ((A(dt, (6,)), np.array([1, 2, 4])), {})), ('neg', lambda dt: ((A(dt, (4, 3)), -1, 0), {}))])
add('take', NUM, [('flat', lambda dt: ((A(dt, (3, 4)), [0, 5, 11]), {})), ('axis0', lambda dt: ((A(dt, (4, 3)), [3, 0], 0), {})), ('axis-neg', lambda dt: ((A(dt, (3, 4)), [3, 1]), {'axis': -1})),
                  ('2d-idx', lambda dt: ((A(dt, (5, 3)), np.array([[0, 1], [4, 2]]), 0), {})), ('scalar', lambda dt: ((A(dt, (3, 4)), 5), {})), ('neg-idx', lambda dt: ((A(dt, (6,)), [-1, -2]), {})),
                  ('repeat-idx', lambda dt: ((A(dt, (4,)), [1, 1, 2]), {}))])
add('take', (BOOL,), [('axis0', lambda dt: ((A(dt, (4, 3)), [3, 0], 0), {}))])
add('nonzero', ALL4, [('1d', lambda dt: ((A(dt, (6,)),), {})), ('2d', lambda dt: ((A(dt, (3, 4)),), {})), ('3d', lambda dt: ((A(dt, (2, 3, 2)),), {})),
                      ('none', lambda dt: ((np.zeros((2, 3), dtype = dt),), {}))])
add('index_update', NUM, [('rows', lambda dt: ((A(dt, (4, 3)), np.array([0, 2]), 7), {})), ('tuple', lambda dt: ((A(dt, (4, 3)), (np.array([0, 1, 3]), np.array([2, 0, 1])), 5), {})),
                          ('slice', lambda dt: ((A(dt, (4, 3)), (slice(None), 1), 9), {})), ('slice-vals', lambda dt: ((A(dt, (4, 3)), slice(1, 3), A(dt, (2, 3), seed = 2)), {})),
                          ('last-axis', lambda dt: ((A(dt, (2, 3, 4)), (slice(None), -1, 1), 1), {})), ('mask', lambda dt: ((A(dt, (3, 3)), A(dt, (3, 3), seed = 4) > 0, 0), {})),
                          ('arange-argmax', lambda dt: ((A(dt, (4, 3)), (np.arange(4), np.array([0, 2, 1, 2])), 0), {})), ('bcast-vals', lambda dt: ((A(dt, (4, 3)), np.array([1, 3]), A(dt, (3,), seed = 2)), {}))])
add('index_add', NUM, [('rows', lambda dt: ((A(dt, (4, 3)), np.array([0, 2]), 7), {})), ('repeated', lambda dt: ((A(dt, (4, 3)), np.array([1, 1, 3, 1]), A(dt, (4, 3), seed = 2)), {})),
                       ('tuple-repeated', lambda dt: ((A(dt, (3, 3)), (np.array([0, 0, 2]), np.array([1, 1, 2])), A(dt, (3,), seed = 2)), {})),
                       ('slice', lambda dt: ((A(dt, (4, 3)), (slice(None), 1), 2), {})), ('axis1-fancy', lambda dt: ((A(dt, (2, 4)), (slice(None), np.array([3, 3, 0])), A(dt, (2, 3), seed = 2)), {})),
                       ('flat-zeros', lambda dt: ((np.zeros((6,), dtype = dt), np.array([2, 2, 5]), A(dt, (3,), seed = 2)), {}))])
add('index_update', (BOOL,), [('rows', lambda dt: ((A(dt, (4, 3)), np.array([0, 2]), True), {}))])

# FEAT-002: tril, cumsum, take_along_axis, argsort
add('tril', ALL4, [('square', lambda dt: ((A(dt, (4, 4)),), {})), ('wide', lambda dt: ((A(dt, (3, 5)),), {})), ('tall', lambda dt: ((A(dt, (5, 3)),), {})),
                   ('batch4d', lambda dt: ((A(dt, (2, 3, 4, 4)),), {})), ('3d-wide', lambda dt: ((A(dt, (2, 3, 5)),), {})),
                   ('k1', lambda dt: ((A(dt, (4, 4)), 1), {})), ('k-1-kw', lambda dt: ((A(dt, (4, 4)),), {'k': -1})), ('k2-wide', lambda dt: ((A(dt, (3, 5)), 2), {})),
                   ('k-5', lambda dt: ((A(dt, (4, 4)), -5), {})), ('k9', lambda dt: ((A(dt, (4, 4)), 9), {})), ('k-1-tall', lambda dt: ((A(dt, (5, 3)), -1), {})),
                   ('k1-batch', lambda dt: ((A(dt, (2, 3, 4, 4)), 1), {})), ('one', lambda dt: ((A(dt, (1, 1)),), {})),
                   ('empty-rows', lambda dt: ((A(dt, (0, 3)),), {})), ('empty-cols', lambda dt: ((A(dt, (3, 0)), 1), {}))])
add('cumsum', ALL4, [('default', lambda dt: ((A(dt, (3, 4)),), {})), ('none', lambda dt: ((A(dt, (3, 4)),), {'axis': None})), ('0', lambda dt: ((A(dt, (3, 4)), 0), {})),
                     ('1', lambda dt: ((A(dt, (3, 4)), 1), {})), ('neg1-kw', lambda dt: ((A(dt, (3, 4)),), {'axis': -1})), ('neg2', lambda dt: ((A(dt, (3, 4)), -2), {})),
                     ('3d-0', lambda dt: ((A(dt, (2, 3, 4)), 0), {})), ('3d-1', lambda dt: ((A(dt, (2, 3, 4)), 1), {})), ('3d-2', lambda dt: ((A(dt, (2, 3, 4)), 2), {})),
                     ('3d-none', lambda dt: ((A(dt, (2, 3, 4)),), {})), ('1d', lambda dt: ((A(dt, (6,)), 0), {})), ('1d-default', lambda dt: ((A(dt, (6,)),), {})),
                     ('empty-1d', lambda dt: ((A(dt, (0,)), 0), {})), ('empty-0', lambda dt: ((A(dt, (0, 3)), 0), {})), ('empty-1', lambda dt: ((A(dt, (0, 3)), 1), {})),
                     ('empty-none', lambda dt: ((A(dt, (0, 3)),), {})), ('empty-cols-none', lambda dt: ((A(dt, (3, 0)),), {}))])
add('take_along_axis', ALL4, [('axis1', lambda dt: ((A(dt, (2, 3)), np.array([[2], [0]]), 1), {})), ('axis1-kw', lambda dt: ((A(dt, (2, 3)), np.array([[2, 0, 1], [1, 1, 0]])), {'axis': 1})),
                              ('axis0', lambda dt: ((A(dt, (4, 3)), np.array([[3, 0, 1], [2, 2, 0]]), 0), {})), ('neg-axis', lambda dt: ((A(dt, (4, 3)), np.array([[0], [1], [2], [0]]), -1), {})),
                              ('repeated', lambda dt: ((A(dt, (2, 3)), np.array([[1, 1, 1, 1], [2, 2, 0, 2]]), 1), {})), ('neg-idx', lambda dt: ((A(dt, (3, 4)), np.array([[-1, -4], [0, -2], [3, -3]]), 1), {})),
                              ('bcast-x', lambda dt: ((A(dt, (1, 3)), np.array([[0, 2], [1, 1], [2, 0], [0, 0]]), 1), {})), ('bcast-idx', lambda dt: ((A(dt, (4, 3)), np.array([[2, 0]]), 1), {})),
                              ('3d-last', lambda dt: ((A(dt, (2, 3, 4)), np.array([[[3], [0], [1]], [[2], [2], [0]]]), 2), {})), ('3d-mid', lambda dt: ((A(dt, (2, 3, 4)), np.array([[[0, 2, 1, 1]], [[2, 2, 0, 1]]]), 1), {})),
                              ('3d-first', lambda dt: ((A(dt, (2, 3, 4)), np.array([[[1, 0, 1, 0], [0, 1, 0, 1], [1, 1, 0, 0]]]), 0), {})),
                              ('4d', lambda dt: ((A(dt, (2, 2, 3, 3)), np.array([[[[0, 1], [2, 2], [1, 0]], [[1, 1], [0, 2], [2, 1]]]]), 3), {})),
                              ('int32-idx', lambda dt: ((A(dt, (2, 3)), np.array([[2], [0]], dtype = np.int32), 1), {})),
                              ('empty', lambda dt: ((A(dt, (0, 3)), np.zeros((0, 2), dtype = np.int64), 1), {}))])
add('argsort', ALL4, [('default', lambda dt: ((A(dt, (3, 4)),), {})), ('axis0', lambda dt: ((A(dt, (3, 4)), 0), {})), ('neg1-kw', lambda dt: ((A(dt, (3, 4)),), {'axis': -1})),
                      ('desc', lambda dt: ((A(dt, (3, 4)),), {'descending': True})), ('desc-axis0', lambda dt: ((A(dt, (3, 4)), 0, True), {})),
                      ('desc-kw', lambda dt: ((A(dt, (3, 4)),), {'axis': 0, 'descending': True})), ('1d', lambda dt: ((A(dt, (7,)),), {})),
                      ('1d-desc', lambda dt: ((A(dt, (7,)),), {'descending': True})), ('single', lambda dt: ((A(dt, (1,)),), {})),
                      ('3d-0', lambda dt: ((A(dt, (3, 4, 5)), 0), {})), ('3d-1', lambda dt: ((A(dt, (3, 4, 5)), 1), {})), ('3d-2', lambda dt: ((A(dt, (3, 4, 5)), 2), {})),
                      ('3d-neg2-desc', lambda dt: ((A(dt, (3, 4, 5)), -2, True), {})), ('long-ties', lambda dt: ((A(dt, (2, 300)),), {})),
                      ('long-ties-desc', lambda dt: ((A(dt, (2, 300)),), {'descending': True})),
                      ('empty-axis1', lambda dt: ((A(dt, (3, 0)),), {})), ('empty-axis0', lambda dt: ((A(dt, (0, 3)), 0), {})), ('empty-1d', lambda dt: ((A(dt, (0,)),), {}))])
CASES.append(('argsort-ties-f64', 'argsort', (np.array([[3., 1., 3., 2.], [2., 2., 2., 2.]]),), {}))
CASES.append(('argsort-ties-desc-f64', 'argsort', (np.array([[3., 1., 3., 2.], [2., 2., 2., 2.]]),), {'descending': True}))
CASES.append(('argsort-sorted', 'argsort', (np.arange(6.),), {}))
CASES.append(('argsort-reversed-desc', 'argsort', (np.arange(6.)[::-1].copy(),), {'descending': True}))
CASES.append(('argsort-section5', 'argsort', (np.array([3, 1, 3, 2]),), {}))
CASES.append(('argsort-section5-desc', 'argsort', (np.array([3, 1, 3, 2]),), {'descending': True}))

CASE_PARAMS = [pytest.param(name, args, kwargs, id = cid) for cid, name, args, kwargs in CASES if cid is not None]
CASE_NAMES  = {c[1] for c in CASES}

EXCLUDED = {
    # random: AC-07
    'seed': 'AC-07', 'normal': 'AC-07', 'uniform': 'AC-07', 'dropout_mask': 'AC-07', 'permutation': 'AC-07', 'randint': 'AC-07', 'random_state': 'AC-07',
    # in-place-or-return: AC-08
    'iadd': 'AC-08', 'isub': 'AC-08', 'imul': 'AC-08', 'idiv': 'AC-08', 'iaddscaled': 'AC-08', 'add_into': 'AC-08', 'subtract_into': 'AC-08',
    'multiply_into': 'AC-08', 'divide_into': 'AC-08', 'square_into': 'AC-08', 'sqrt_into': 'AC-08', 'abs_into': 'AC-08', 'maximum_into': 'AC-08',
    # primitives: AC-09 (test_primitives.py)
    'conv2d_forward': 'AC-09', 'conv2d_backward': 'AC-09', 'max_pool2d_forward': 'AC-09', 'max_pool2d_backward': 'AC-09', 'avg_pool2d_forward': 'AC-09',
    'avg_pool2d_backward': 'AC-09', 'embedding_lookup': 'AC-09', 'embedding_backward': 'AC-09', 'im2col': 'AC-09', 'col2im': 'AC-09',
    'get_pad': 'AC-09', 'get_window_dims': 'AC-09',
    # information and conversion: AC-06 (below)
    'to_numpy': 'AC-06', 'tolist': 'AC-06', 'array_str': 'AC-06', 'detach': 'AC-06', 'astype': 'AC-06', 'copy': 'AC-06', 'floatx': 'AC-06',
    'set_floatx': 'AC-06', 'shape': 'AC-06', 'dtype': 'AC-06', 'ndim': 'AC-06', 'size': 'AC-06',
    # values of uninitialised memory cannot be compared: shape and dtype only, in AC-06
    'empty': 'AC-06', 'zeros_like_floatx': 'AC-06',
    # files: AC-10
    'save_arrays': 'AC-10', 'load_arrays': 'AC-10',
}


def test_ac04_guard_every_function_has_a_case_or_a_reason():
    """AC-04: every function of numpy_backend.__all__ has a case in the table or is in the explicit exclusion list."""
    from ztlearn.backend import numpy_backend
    uncovered = [n for n in numpy_backend.__all__ if n not in CASE_NAMES and n not in EXCLUDED]
    assert not uncovered, uncovered
    stale = [n for n in EXCLUDED if n not in numpy_backend.__all__ and n != 'zeros_like_floatx']
    assert not stale, stale
    assert len(CASE_PARAMS) > 800


def test_ac04_the_table_evaluates_on_the_numpy_backend():
    """Guard of the table itself: every case runs on the numpy backend (the reference) without error."""
    from ztlearn.backend import numpy_backend as NB
    failures = []
    for cid, name, args, kwargs in CASES:
        try:
            getattr(NB, name)(*common.copy_args(args), **kwargs)
        except Exception as error:
            failures.append((cid, repr(error)))
    assert not failures, failures[:10]


def run_pair(tb, name, args, kwargs, convert):
    from ztlearn.backend import numpy_backend as NB
    ref   = getattr(NB, name)(*common.copy_args(args), **kwargs)
    given = common.copy_args(convert(args))
    got   = getattr(tb, name)(*given, **kwargs)
    return ref, got


def compare(name, got, ref):
    if name == 'linalg_svd':
        u, s, vh = [common.to_np(g) for g in got]
        ru, rs, rvh = [np.asarray(r) for r in ref]
        assert (u.shape, s.shape, vh.shape) == (ru.shape, rs.shape, rvh.shape)
        assert u.dtype == ru.dtype and s.dtype == rs.dtype and vh.dtype == rvh.dtype
        common.assert_matches(got[1], ref[1], label = 'singular values')
        k   = s.shape[-1]
        tol = 1e-10 if s.dtype == np.float64 else 1e-4
        rec = (u[..., :, :k] * s[..., None, :]) @ vh[..., :k, :]
        assert np.allclose(rec, (ru[..., :, :k] * rs[..., None, :]) @ rvh[..., :k, :], rtol = tol, atol = tol)
        return
    common.assert_matches(got, ref, label = name)


@pytest.mark.parametrize('name, args, kwargs', CASE_PARAMS)
def test_ac04_function_matches_the_numpy_backend(tb, name, args, kwargs):
    """AC-04: the torch result converted with to_numpy equals the numpy backend's result in shape, dtype name and value
    (exactly for integer and boolean, 1e-12 relative for float64 and 1e-5 for float32), and the arguments are not written."""
    ref, got = run_pair(tb, name, args, kwargs, common.to_torch)
    compare(name, got, ref)


@pytest.mark.parametrize('name, args, kwargs', CASE_PARAMS)
def test_ac05_numpy_array_arguments_give_the_same_result(tb, name, args, kwargs):
    """AC-05: the same call with numpy arrays instead of tensors gives the same result (tensors out)."""
    ref, got = run_pair(tb, name, args, kwargs, lambda a: a)
    compare(name, got, ref)


@pytest.mark.parametrize('name, args, kwargs', CASE_PARAMS)
def test_ac05_nested_list_arguments_give_the_same_result(tb, name, args, kwargs):
    """AC-05: where the numpy backend accepts nested lists for the arrays, the torch backend gives the same result
    (the numpy backend's result for those lists is the expected one: for example float lists are float64)."""
    from ztlearn.backend import numpy_backend as NB
    listed = common.to_lists(args)
    if all(a is b for a, b in zip(listed, args)):
        pytest.skip('no array argument with elements: nothing to convert to a list')
    try:
        ref = getattr(NB, name)(*listed, **kwargs)
    except Exception:
        pytest.skip('the numpy backend does not accept lists in this call')
    got = getattr(tb, name)(*listed, **kwargs)
    compare(name, got, ref)


def test_ac04_arguments_are_not_written_by_any_case(tb):
    """Section 4.2: none of the functions of the table writes into an argument (tensor arguments compared before and after)."""
    import torch
    bad = []
    for cid, name, args, kwargs in CASES:
        targs  = common.to_torch(common.copy_args(args))
        before = common.copy_args(args)
        getattr(tb, name)(*targs, **kwargs)
        flat_t = [a for a in (targs if isinstance(targs, (list, tuple)) else [targs])]

        def check(t, b):
            if isinstance(t, torch.Tensor):
                if not np.array_equal(common.to_np(t), b, equal_nan = True) and not (b.dtype.kind == 'f' and np.isnan(b).any()):
                    bad.append(cid)
            elif isinstance(t, (list, tuple)):
                for x, y in zip(t, b):
                    check(x, y)
        for t, b in zip(flat_t, before):
            check(t, b)
    assert not bad, sorted(set(bad))[:10]


@pytest.mark.parametrize('name', ['exp', 'log', 'sqrt', 'square', 'abs', 'tanh', 'sign'])
@pytest.mark.parametrize('value', [2.0, 2, 0.5, -1.5])
def test_ac05_python_number_gives_python_float(tb, name, value):
    """AC-05: the elementwise functions given a Python float or int return a Python float with math's value."""
    if name in ('log', 'sqrt') and value < 0:
        pytest.skip('outside the domain')
    result = getattr(tb, name)(value)
    assert type(result) is float, (name, value, type(result))
    expected = {'exp': math.exp, 'log': math.log, 'sqrt': math.sqrt, 'square': lambda v: float(v) * float(v), 'abs': lambda v: abs(float(v)),
                'tanh': math.tanh, 'sign': lambda v: float((v > 0) - (v < 0))}[name](value)
    assert result == pytest.approx(expected, rel = 1e-12)


@pytest.mark.parametrize('name', ['exp', 'log', 'sqrt', 'square', 'abs', 'tanh', 'sign'])
def test_ac05_array_input_gives_a_tensor_with_the_same_dtype(tb, name):
    """AC-05: array results are torch.Tensor and a float32 input stays float32."""
    out = getattr(tb, name)(np.array([0.5, 1.5], dtype = np.float32))
    assert common.is_tensor(out) and common.to_np(out).dtype == np.float32


# ------------------------------------------------------------------ AC-06 information and conversion

@pytest.mark.parametrize('dt', ['float32', 'float64', 'int64', 'bool'])
def test_ac06_information_functions_on_tensors_arrays_and_lists(tb, dt):
    """AC-06: shape (tuple of ints), dtype (name string), ndim, size and tolist give the Python values numpy gives."""
    import torch
    x = A(np.dtype(dt).type, (2, 3))
    for given in (torch.from_numpy(x.copy()), x.copy()):
        assert tb.shape(given) == (2, 3) and type(tb.shape(given)) is tuple and all(type(d) is int for d in tb.shape(given))
        assert tb.dtype(given) == dt and type(tb.dtype(given)) is str
        assert tb.ndim(given) == 2 and type(tb.ndim(given)) is int
        assert tb.size(given) == 6 and type(tb.size(given)) is int
        assert tb.tolist(given) == x.tolist()
    zero = torch.from_numpy(A(np.dtype(dt).type, ()))
    assert tb.shape(zero) == () and tb.ndim(zero) == 0 and tb.size(zero) == 1
    empty = torch.from_numpy(A(np.dtype(dt).type, (0, 3)))
    assert tb.shape(empty) == (0, 3) and tb.size(empty) == 0 and tb.tolist(empty) == []


def test_ac06_information_functions_on_lists(tb):
    """AC-06: shape, ndim, size, dtype and tolist accept nested lists as the numpy backend does."""
    from ztlearn.backend import numpy_backend as NB
    for value in ([[1, 2], [3, 4]], [1.5, 2.5, 3.5], [[True], [False]]):
        assert tb.shape(value) == NB.shape(value) and tb.ndim(value) == NB.ndim(value) and tb.size(value) == NB.size(value)
        assert tb.dtype(value) == NB.dtype(value) and tb.tolist(value) == NB.tolist(value)


@pytest.mark.parametrize('dt', ['float32', 'float64', 'int64', 'bool'])
def test_ac06_to_numpy_gives_an_ndarray(tb, dt):
    """AC-06: to_numpy of a tensor, an array and a list is a numpy.ndarray with the values and dtype."""
    import torch
    x = A(np.dtype(dt).type, (2, 3))
    for given in (torch.from_numpy(x.copy()), x.copy(), x.tolist()):
        out = tb.to_numpy(given)
        assert type(out) is np.ndarray and np.array_equal(out, x)
    assert tb.to_numpy(torch.from_numpy(x.copy())).dtype == np.dtype(dt)
    assert tb.to_numpy(torch.tensor(3.0)).shape == ()


def test_ac06_to_numpy_of_a_tensor_that_requires_grad(tb):
    """AC-06: to_numpy of a tensor with requires_grad gives the values (no error)."""
    import torch
    t = torch.ones((2, 2), dtype = torch.float32, requires_grad = True)
    assert np.array_equal(tb.to_numpy(t), np.ones((2, 2), dtype = np.float32))


@pytest.mark.parametrize('floatx', ['float32', 'float64'])
def test_ac06_array_str_equals_the_numpy_backend_text(tb, floatx):
    """AC-06: array_str gives the same text as the numpy backend for the same values, default and custom float format."""
    from ztlearn.backend import numpy_backend as NB
    import torch
    x = A(np.dtype(floatx).type, (2, 3))
    assert tb.array_str(torch.from_numpy(x.copy())) == NB.array_str(x)
    assert tb.array_str(torch.from_numpy(x.copy()), '{0:.2f}') == NB.array_str(x, '{0:.2f}')
    assert tb.array_str(x.copy()) == NB.array_str(x)
    xi = A(I64, (2, 2))
    assert tb.array_str(torch.from_numpy(xi.copy())) == NB.array_str(xi)


@pytest.mark.parametrize('src', ['float32', 'float64', 'int64', 'bool'])
@pytest.mark.parametrize('dst', ['float32', 'float64', 'int64', 'bool'])
def test_ac06_astype_and_copy(tb, src, dst):
    """AC-06: astype changes the dtype and the values as numpy's astype does; copy is an independent tensor."""
    from ztlearn.backend import numpy_backend as NB
    import torch
    x   = A(np.dtype(src).type, (3, 2))
    out = tb.astype(torch.from_numpy(x.copy()), dst)
    common.assert_matches(out, NB.astype(x, dst), label = 'astype')
    out_np = tb.astype(x.copy(), dst)
    common.assert_matches(out_np, NB.astype(x, dst), label = 'astype of an array')
    t = torch.from_numpy(x.copy())
    c = tb.copy(t)
    assert common.is_tensor(c) and c is not t
    common.assert_matches(c, NB.copy(x), label = 'copy')
    before = common.to_np(t)
    c[0] = c[1]
    assert np.array_equal(common.to_np(t), before), 'copy shares memory with its argument'


def test_ac06_detach(tb):
    """AC-06 / 4.2: detach returns a tensor without history (requires_grad false, grad_fn None) and leaves its argument as it was."""
    import torch
    w = torch.ones((2, 2), dtype = torch.float32, requires_grad = True)
    y = w * 2.0
    d = tb.detach(y)
    assert common.is_tensor(d) and not d.requires_grad and d.grad_fn is None
    assert y.requires_grad and y.grad_fn is not None and w.requires_grad
    assert np.array_equal(common.to_np(d), np.full((2, 2), 2.0, dtype = np.float32))
    plain = tb.detach(np.ones((2,), dtype = np.float32))
    assert common.is_tensor(plain) and not plain.requires_grad
    assert common.is_tensor(tb.detach([1.0, 2.0]))


def test_ac06_floatx_names_and_errors(tb):
    """AC-06: floatx defaults to 'float32'; set_floatx accepts float32 and float64 only, with a ValueError naming them, and keeps the state."""
    assert tb.floatx() == 'float32'
    for bad in ('float16', 'int32', 'Float32', '', None):
        with pytest.raises((ValueError, TypeError)) as info:
            tb.set_floatx(bad)
        if isinstance(info.value, ValueError):
            assert 'float32' in str(info.value) and 'float64' in str(info.value)
    assert tb.floatx() == 'float32'
    tb.set_floatx('float64')
    assert tb.floatx() == 'float64'


CREATORS = {
    'zeros'        : lambda B, **kw: B.zeros((2, 3), **kw),
    'ones'         : lambda B, **kw: B.ones((2, 3), **kw),
    'empty'        : lambda B, **kw: B.empty((2, 3), **kw),
    'full'         : lambda B, **kw: B.full((2, 3), 1.5, **kw),
    'eye'          : lambda B, **kw: B.eye(3, **kw),
    'normal'       : lambda B, **kw: B.normal(0.0, 1.0, (2, 3), **kw),
    'uniform'      : lambda B, **kw: B.uniform(0.0, 1.0, (2, 3), **kw),
    'dropout_mask' : lambda B, **kw: B.dropout_mask((2, 3), 0.5, **kw),
}


@pytest.mark.parametrize('name', sorted(CREATORS))
@pytest.mark.parametrize('floatx', ['float32', 'float64'])
def test_ac06_creation_and_random_follow_floatx(tb, name, floatx):
    """AC-06: creation and random functions return the floatx dtype; an explicit dtype wins, under both settings."""
    tb.set_floatx(floatx)
    other = 'float64' if floatx == 'float32' else 'float32'
    out   = CREATORS[name](tb)
    assert common.is_tensor(out) and tb.dtype(out) == floatx
    assert tb.shape(out) == ((3, 3) if name == 'eye' else (2, 3))
    assert tb.dtype(CREATORS[name](tb, dtype = other)) == other
    assert tb.dtype(CREATORS[name](tb, dtype = floatx)) == floatx


def test_ac06_explicit_integer_and_bool_dtypes(tb):
    """AC-06: dtype accepts the names 'int64' and 'bool' and the creation values are right."""
    assert tb.dtype(tb.zeros((2,), dtype = 'int64')) == 'int64' and tb.dtype(tb.ones((2,), dtype = 'bool')) == 'bool'
    assert tb.dtype(tb.asarray([1, 2], dtype = 'float32')) == 'float32'
    assert tb.dtype(tb.arange(3, dtype = 'float64')) == 'float64'
    assert np.array_equal(common.to_np(tb.full((2,), 3, dtype = 'int64')), np.array([3, 3]))


@pytest.mark.parametrize('floatx', ['float32', 'float64'])
def test_ac06_dtype_of_like_asarray_and_arange_do_not_follow_floatx(tb, floatx):
    """AC-06: zeros_like and asarray keep their argument's dtype; arange of ints is int64; asarray of Python floats is float64
    (as numpy), whatever floatx is."""
    tb.set_floatx(floatx)
    for dt in ('float32', 'float64', 'int64', 'bool'):
        x = A(np.dtype(dt).type, (2, 2))
        assert tb.dtype(tb.zeros_like(x)) == dt and tb.dtype(tb.asarray(x)) == dt and tb.dtype(tb.ones_like(x)) == dt
    assert tb.dtype(tb.arange(5)) == 'int64' and tb.dtype(tb.arange(0.0, 1.0, 0.25)) == 'float64'
    assert tb.dtype(tb.asarray([1.5, 2.5])) == 'float64' and tb.dtype(tb.asarray([1, 2])) == 'int64'
    assert tb.dtype(tb.asarray(3.5)) == 'float64'


def test_ac06_empty_has_shape_and_dtype(tb):
    """AC-06: empty gives a tensor of the shape and the floatx dtype (its values are not specified)."""
    out = tb.empty((2, 3))
    assert common.is_tensor(out) and tb.shape(out) == (2, 3) and tb.dtype(out) == 'float32'
    assert tb.shape(tb.empty((0, 3))) == (0, 3)


# ------------------------------------------------------------------ AC-08 in-place-or-return

def _f(dt, seed, shape = (3, 4), pos = False):
    return A(dt, shape, pos = pos, seed = seed)


INPLACE = [
    ('iadd',          lambda dt: (_f(dt, 1), _f(dt, 2))),
    ('isub',          lambda dt: (_f(dt, 1), _f(dt, 2))),
    ('imul',          lambda dt: (_f(dt, 1), _f(dt, 2))),
    ('idiv',          lambda dt: (_f(dt, 1), _f(dt, 2, pos = True))),
    ('iadd-bcast',    lambda dt: (_f(dt, 1), _f(dt, 2, (4,)))),
    ('iaddscaled',    lambda dt: (_f(dt, 1), _f(dt, 2), 0.5, _f(dt, 3))),
    ('add_into',      lambda dt: (_f(dt, 1), _f(dt, 2), _f(dt, 3))),
    ('subtract_into', lambda dt: (_f(dt, 1), _f(dt, 2), _f(dt, 3))),
    ('multiply_into', lambda dt: (_f(dt, 1), _f(dt, 2), _f(dt, 3))),
    ('divide_into',   lambda dt: (_f(dt, 1), _f(dt, 2), _f(dt, 3, pos = True))),
    ('square_into',   lambda dt: (_f(dt, 1), _f(dt, 2))),
    ('sqrt_into',     lambda dt: (_f(dt, 1), _f(dt, 2, pos = True))),
    ('abs_into',      lambda dt: (_f(dt, 1), _f(dt, 2))),
    ('maximum_into',  lambda dt: (_f(dt, 1), _f(dt, 2), _f(dt, 3))),
]


@pytest.mark.parametrize('dt', [F32, F64])
@pytest.mark.parametrize('name, maker', INPLACE, ids = [i[0] for i in INPLACE])
def test_ac08_in_place_functions_return_the_numpy_backends_values(tb, name, maker, dt):
    """AC-08: the returned result of each in-place-or-return function has the numpy backend's values, dtype and shape
    (the caller rebinds the result; the argument may be written in place)."""
    from ztlearn.backend import numpy_backend as NB
    args = maker(dt)
    fn   = name.split('-')[0]
    ref  = getattr(NB, fn)(*common.copy_args(args))
    got  = getattr(tb, fn)(*common.to_torch(common.copy_args(args)))
    common.assert_matches(got, ref, label = fn)


def test_ac08_in_place_functions_also_accept_numpy_arrays(tb):
    """AC-08 / 4.2: arguments of the in-place functions may be numpy arrays; the result is correct."""
    x, y = _f(F64, 1), _f(F64, 2)
    out  = tb.iadd(x.copy(), y.copy())
    assert np.allclose(common.to_np(out), x + y, rtol = 1e-12, atol = 1e-12)


def test_ac08_detach_index_update_and_index_add_do_not_change_their_arguments(tb):
    """AC-08: detach, index_update and index_add return new tensors and leave their arguments' values unchanged."""
    import torch
    x   = torch.from_numpy(_f(F64, 1, (4, 3)))
    v   = torch.from_numpy(_f(F64, 2, (2, 3)))
    idx = torch.tensor([0, 2])
    x0, v0, i0 = x.clone(), v.clone(), idx.clone()
    for result in (tb.index_update(x, idx, v), tb.index_add(x, idx, v), tb.index_update(x, (slice(None), 1), 5.0),
                   tb.index_add(x, (torch.tensor([1, 1]), torch.tensor([0, 0])), 2.0), tb.detach(x)):
        assert common.is_tensor(result) and result is not x
    assert torch.equal(x, x0) and torch.equal(v, v0) and torch.equal(idx, i0)
    out = tb.index_update(x, idx, v)
    out[0, 0] = 123.0
    assert torch.equal(x, x0), 'index_update result shares memory with its argument'
    out = tb.index_add(x, idx, v)
    out[0, 0] = 123.0
    assert torch.equal(x, x0), 'index_add result shares memory with its argument'
