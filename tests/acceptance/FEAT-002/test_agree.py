# -*- coding: utf-8 -*-
"""FEAT-002 AC-08: the torch backend gives the same values, shapes and dtype names as the numpy backend for the cases of AC-02 to AC-07;
torch results are tensors; numpy arrays and lists are accepted on torch. (The numpy backend's values are themselves checked against
the loop references in the other files; here the two backends are compared with each other.)"""

import numpy as np
import pytest

import f2common as common

F = ['float32', 'float64']


def build_cases():
    cases = []

    def add(cid, name, args, kwargs = None, exact = False):
        cases.append(pytest.param(name, args, kwargs or {}, exact, id = cid))

    for name in ('sin', 'cos', 'erf'):
        for dt in common.DTYPES:
            for tag, shape in [('2d', (3, 4)), ('0d', ()), ('empty', (0, 3)), ('3d', (2, 3, 2))]:
                add('{}-{}-{}'.format(name, dt, tag), name, (common.make(dt, shape),))
        add(name + '-grid-f64', name, (np.linspace(-20., 20., 401),))
        add(name + '-grid-f32', name, (np.linspace(-20., 20., 401).astype(np.float32),))
    add('erf-extremes-f64', 'erf', (np.array([-np.inf, -8., -6., -1e-300, 0., 1e-300, 6., 8., np.inf]),))
    add('erf-extremes-f32', 'erf', (np.array([-np.inf, -8., -6., -1., 0., 1e-30, 6., 8., np.inf], dtype = np.float32),))
    for dt in common.DTYPES:
        for shape in [(4, 4), (3, 5), (5, 3), (2, 3, 4, 4), (0, 3), (3, 0), (1, 1)]:
            for k in (-5, -1, 0, 1, 2, 9):
                add('tril-{}-{}-k{}'.format(dt, 'x'.join(map(str, shape)), k), 'tril', (common.make(dt, shape),), {'k': k}, True)
        for shape, axis in [((3, 4), None), ((3, 4), 0), ((3, 4), 1), ((3, 4), -1), ((2, 3, 4), 0), ((2, 3, 4), 1), ((2, 3, 4), 2), ((2, 3, 4), None),
                            ((6,), 0), ((0,), 0), ((0, 3), 0), ((0, 3), 1), ((0, 3), None), ((3, 0), None)]:
            add('cumsum-{}-{}-{}'.format(dt, 'x'.join(map(str, shape)), axis), 'cumsum', (common.make(dt, shape),), {'axis': axis}, not dt.startswith('float'))
        take = [((2, 3), [[2], [0]], 1), ((4, 3), [[3, 0, 1], [2, 2, 0]], 0), ((2, 3), [[1, 1, 1, 1], [2, 2, 0, 2]], 1), ((3, 4), [[-1, -4], [0, -2], [3, -3]], 1),
                ((1, 3), [[0, 2], [1, 1], [2, 0], [0, 0]], 1), ((4, 3), [[2, 0]], 1), ((2, 3, 4), [[[3], [0], [1]], [[2], [2], [0]]], -1),
                ((2, 3, 4), [[[0, 2, 1, 1]], [[2, 2, 0, 1]]], 1), ((2, 2, 3, 3), [[[[0, 1], [2, 2], [1, 0]], [[1, 1], [0, 2], [2, 1]]]], 3)]
        for n, (shape, ix, axis) in enumerate(take):
            add('take_along_axis-{}-{}'.format(dt, n), 'take_along_axis', (common.make(dt, shape), np.array(ix, dtype = np.int64)), {'axis': axis}, True)
        add('take_along_axis-{}-int32-indices'.format(dt), 'take_along_axis', (common.make(dt, (2, 3)), np.array([[2], [0]], dtype = np.int32)), {'axis': 1}, True)
        add('take_along_axis-{}-empty'.format(dt), 'take_along_axis', (common.make(dt, (0, 3)), np.zeros((0, 2), dtype = np.int64)), {'axis': 1}, True)
        for shape in [(1,), (7,), (3, 4), (3, 4, 5), (3, 0), (0, 3), (0,)]:
            for axis in range(len(shape)):
                for desc in (False, True):
                    add('argsort-{}-{}-ax{}-{}'.format(dt, 'x'.join(map(str, shape)), axis, desc), 'argsort', (common.make(dt, shape),), {'axis': axis, 'descending': desc}, True)
        for desc in (False, True):
            add('argsort-{}-long-{}'.format(dt, desc), 'argsort', (common.make(dt, (2, 300)),), {'descending': desc}, True)
    return cases


CASES = build_cases()


def copy_args(args):
    return tuple(a.copy() if isinstance(a, np.ndarray) else a for a in args)


def lists(args):
    return tuple(a.tolist() if isinstance(a, np.ndarray) and a.ndim >= 1 and a.size > 0 else a for a in args)


def compare(got, ref, exact, label):
    r = np.asarray(ref)
    g = common.to_np(got)
    assert common.is_tensor(got), '{}: result is {}, not a torch.Tensor'.format(label, type(got))
    assert g.shape == r.shape, '{}: shape {} != {}'.format(label, g.shape, r.shape)
    assert g.dtype.name == r.dtype.name, '{}: dtype {} != {}'.format(label, g.dtype.name, r.dtype.name)
    if exact or r.dtype.kind in 'biu':
        assert np.array_equal(g, r), label
    elif r.size:
        tol    = common.tol_for(r.dtype.name)
        finite = r[np.isfinite(r)]
        scale  = float(np.max(np.abs(finite))) if finite.size else 1.0
        assert np.allclose(g, r, rtol = tol, atol = tol * max(scale, 1.0), equal_nan = True), '{}: max abs diff {:.3g}'.format(label, float(np.max(np.abs(g - r))))


@pytest.mark.parametrize('name, args, kwargs, exact', CASES)
def test_ac08_torch_tensors_agree_with_numpy(name, args, kwargs, exact):
    """AC-08: with tensors in, torch gives a tensor with the numpy backend's values, shape and dtype name (exact for tril, integer cumsum, take_along_axis, argsort; 1e-12 float64 and 1e-5 float32 otherwise)."""
    from ztlearn.backend import numpy_backend as NB
    B = common.setup('torch', floatx = 'float32')
    ref = getattr(NB, name)(*copy_args(args), **kwargs)
    got = getattr(B, name)(*[common.to_torch(a) for a in copy_args(args)], **kwargs)
    compare(got, ref, exact, name)


@pytest.mark.parametrize('name, args, kwargs, exact', CASES)
def test_ac08_numpy_array_arguments_are_accepted_on_torch(name, args, kwargs, exact):
    """AC-08: the same call with numpy arrays gives the same result (as a tensor)."""
    from ztlearn.backend import numpy_backend as NB
    B = common.setup('torch', floatx = 'float32')
    compare(getattr(B, name)(*copy_args(args), **kwargs), getattr(NB, name)(*copy_args(args), **kwargs), exact, name)


@pytest.mark.parametrize('name, args, kwargs, exact', CASES)
def test_ac08_nested_list_arguments_are_accepted_on_torch(name, args, kwargs, exact):
    """AC-08: the same call with nested lists (where an array has elements) gives the numpy backend's result for the same lists (float lists are float64)."""
    from ztlearn.backend import numpy_backend as NB
    B = common.setup('torch', floatx = 'float32')
    listed = lists(args)
    compare(getattr(B, name)(*listed, **kwargs), getattr(NB, name)(*listed, **kwargs), exact, name)


@pytest.mark.parametrize('name', ['sin', 'cos', 'erf'])
@pytest.mark.parametrize('value', [0, 0.0, 2.5, -1.5])
def test_ac08_python_numbers_agree(name, value):
    """AC-08: a Python number gives a Python float on torch with the numpy backend's value (1e-12)."""
    from ztlearn.backend import numpy_backend as NB
    B   = common.setup('torch')
    got = getattr(B, name)(value)
    ref = getattr(NB, name)(value)
    assert type(got) is float and type(ref) is float and abs(got - ref) <= 1e-12


@pytest.mark.parametrize('name, args, kwargs', [('tril', ([[1, 2], [3, 4]],), {'k': -1}), ('cumsum', ([[1, 2], [3, 4]],), {'axis': 1}), ('argsort', ([3, 1, 3, 2],), {'descending': True}),
                                               ('take_along_axis', ([[10, 20, 30], [40, 50, 60]], [[2], [0]]), {'axis': 1})])
def test_ac08_the_new_functions_return_tensors_for_list_input(name, args, kwargs):
    """AC-08: lists in, torch.Tensor out, with the dtype name numpy gives (int64)."""
    from ztlearn.backend import numpy_backend as NB
    B = common.setup('torch')
    got = getattr(B, name)(*args, **kwargs)
    assert common.is_tensor(got) and common.dtype_name(got) == common.dtype_name(getattr(NB, name)(*args, **kwargs)) == 'int64'
