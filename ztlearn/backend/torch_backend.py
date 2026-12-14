# -*- coding: utf-8 -*-

"""
The torch backend: plain functions over torch tensors on the CPU.

It offers the same names, arguments and results (as values) as the numpy backend. Array
arguments may be torch tensors, numpy arrays or Python sequences. Result dtypes follow
numpy's: for example integer inputs of ``divide``, ``exp``, ``mean`` give float64, and
``asarray`` of Python floats gives float64.

The backend owns one ``torch.Generator``. torch's global generator, numpy's global
generator and the thread count are never touched. Names that shadow Python builtins are
defined here on purpose; inside this module the builtins are reached as ``_py.<name>``.
"""

import builtins as _py
import zipfile as _zipfile
import numpy   as np
import torch

from .windows import get_pad
from .windows import get_window_dims

__all__ = [

    # creation
    'zeros', 'ones', 'zeros_like', 'ones_like', 'empty', 'full', 'eye', 'arange', 'asarray', 'tile', 'meshgrid', 'diag',

    # elementwise
    'add', 'subtract', 'multiply', 'divide', 'exp', 'log', 'sqrt', 'square', 'abs', 'maximum', 'minimum', 'clip',
    'where', 'tanh', 'sign', 'power', 'reciprocal', 'expm1', 'logaddexp', 'round', 'sin', 'cos', 'erf',

    # reductions
    'sum', 'mean', 'var', 'std', 'max', 'min', 'prod', 'ptp', 'argmax', 'argmin', 'any', 'all', 'count_nonzero',

    # linear algebra
    'matmul', 'transpose', 'tensordot', 'linalg_norm', 'linalg_svd', 'linalg_inv', 'linalg_pinv',

    # shape and indexing
    'reshape', 'concatenate', 'stack', 'column_stack', 'repeat', 'pad', 'expand_dims', 'squeeze', 'roll', 'delete',
    'take', 'nonzero', 'index_update', 'index_add', 'tril', 'cumsum', 'take_along_axis', 'argsort',

    # random
    'seed', 'normal', 'uniform', 'dropout_mask', 'permutation', 'randint', 'random_state',

    # in-place-or-return
    'iadd', 'isub', 'imul', 'idiv', 'iaddscaled', 'add_into', 'subtract_into', 'multiply_into', 'divide_into',
    'square_into', 'sqrt_into', 'abs_into', 'maximum_into',

    # network primitives
    'conv2d_forward', 'conv2d_backward', 'max_pool2d_forward', 'max_pool2d_backward', 'avg_pool2d_forward',
    'avg_pool2d_backward', 'embedding_lookup', 'embedding_backward', 'im2col', 'col2im', 'get_pad', 'get_window_dims',

    # conversion and information
    'to_numpy', 'tolist', 'array_str', 'detach', 'astype', 'copy', 'floatx', 'set_floatx', 'shape', 'dtype', 'ndim', 'size',

    # files
    'save_arrays', 'load_arrays'

]


#-----------------------------------------------------------------------------#
#                               FLOAT TYPE                                    #
#-----------------------------------------------------------------------------#

_FLOAT_TYPES = ('float32', 'float64')
_FLOATX      = 'float32'

_TORCH_DTYPES = {
    'float16' : torch.float16, 'float32' : torch.float32, 'float64' : torch.float64,
    'int8'    : torch.int8,    'int16'   : torch.int16,   'int32'   : torch.int32,   'int64' : torch.int64,
    'uint8'   : torch.uint8,   'bool'    : torch.bool,
}

def floatx():
    """ name of the default float type """
    return _FLOATX

def set_floatx(name):
    """ set the default float type: 'float32' or 'float64' """
    global _FLOATX
    if not isinstance(name, str) or name not in _FLOAT_TYPES:
        raise ValueError("Unknown float type {!r}; accepted values: {}".format(name, ', '.join(_FLOAT_TYPES)))
    _FLOATX = name

def _resolve(dtype):
    """ dtype argument (name, numpy dtype or type, torch dtype) to a torch dtype, None stays None """
    if dtype is None or isinstance(dtype, torch.dtype):
        return dtype
    name = np.dtype(dtype).name
    if name not in _TORCH_DTYPES:
        raise TypeError('the torch backend has no dtype {!r}'.format(name))
    return _TORCH_DTYPES[name]

def _float_dtype(dtype):
    """ dtype argument to a torch dtype, None gives the default float type """
    return _TORCH_DTYPES[_FLOATX] if dtype is None else _resolve(dtype)

def _name(tensor):
    """ numpy name of the dtype of a tensor """
    return str(tensor.dtype)[len('torch.'):]


#-----------------------------------------------------------------------------#
#                         CONVERSION OF ARGUMENTS                             #
#-----------------------------------------------------------------------------#

def _from_numpy(array):
    """ a tensor over the memory of a numpy array (a copy when torch cannot share it) """
    if not array.flags.writeable or not array.dtype.isnative or _py.any(s < 0 for s in array.strides):
        array = array.copy()
    return torch.from_numpy(array)

def _t(x, dtype = None):
    """ x as a tensor: a tensor is returned as it is, a numpy array shares its memory, anything else is converted
        with numpy's rules (floats give float64, ints int64) """
    if isinstance(x, torch.Tensor):
        tensor = x
    elif isinstance(x, np.ndarray):
        tensor = _from_numpy(x)
    elif isinstance(x, (list, tuple)) and _py.any(isinstance(item, torch.Tensor) for item in x):
        tensor = torch.stack([_t(item) for item in x])
    else:
        tensor = _from_numpy(np.asarray(x))

    dtype = _resolve(dtype)
    if dtype is not None and tensor.dtype != dtype:
        tensor = tensor.to(dtype)
    return tensor

def _is_number(x):
    return type(x) is int or type(x) is float or type(x) is bool

def _promote(*xs):
    """ the arguments as tensors of one dtype, chosen by numpy's promotion rules (a Python number is weak) """
    tensors = [_t(x) for x in xs]
    first   = tensors[0].dtype
    if _py.all(not _is_number(x) and t.dtype == first for x, t in zip(xs, tensors)):
        return tensors

    kinds  = [x if _is_number(x) else np.dtype(_name(t)) for x, t in zip(xs, tensors)]
    target = _resolve(np.result_type(*kinds))
    return [t if t.dtype == target else t.to(target) for t in tensors]

def _floating(x):
    """ x as a tensor of a float type: an integer or bool tensor becomes float64 """
    tensor = _t(x)
    return tensor if tensor.dtype.is_floating_point else tensor.to(torch.float64)

def _keep(result, ndim, keepdims):
    """ result of a reduction over all axes, with every axis kept as size 1 when keepdims """
    return result.reshape((1,) * ndim) if keepdims else result

def _dims(axis, ndim):
    """ axis (int, tuple or None) as a tuple of non negative dims, None meaning all of them """
    if axis is None:
        return tuple(range(ndim))
    axes = (axis,) if isinstance(axis, (int, np.integer)) else tuple(axis)
    return tuple(int(a) % ndim if ndim else 0 for a in axes)


#-----------------------------------------------------------------------------#
#                                CREATION                                     #
#-----------------------------------------------------------------------------#

def zeros(shape, dtype = None):
    return torch.zeros(shape, dtype = _float_dtype(dtype))

def ones(shape, dtype = None):
    return torch.ones(shape, dtype = _float_dtype(dtype))

def zeros_like(x, dtype = None):
    return torch.zeros_like(_t(x), dtype = _resolve(dtype))

def ones_like(x, dtype = None):
    return torch.ones_like(_t(x), dtype = _resolve(dtype))

def empty(shape, dtype = None):
    return torch.empty(shape, dtype = _float_dtype(dtype))

def full(shape, fill_value, dtype = None):
    out = torch.empty(shape, dtype = _float_dtype(dtype))
    out.fill_(_scalar(fill_value))
    return out

def eye(n_rows, n_cols = None, dtype = None):
    return torch.eye(n_rows, n_cols if n_cols is not None else n_rows, dtype = _float_dtype(dtype))

def _scalar(v):
    """ a Python number for a tensor or numpy scalar, other values unchanged """
    if isinstance(v, torch.Tensor):
        return v.item()
    if isinstance(v, np.generic):
        return v.item()
    return v

def arange(start, stop = None, step = 1, dtype = None):
    start, stop, step = _scalar(start), _scalar(stop), _scalar(step)
    if stop is None:
        start, stop = 0, start
    if dtype is None:
        # numpy: all integer arguments give int64, any float gives float64 whatever the float type
        dtype = torch.float64 if _py.any(isinstance(v, float) for v in (start, stop, step)) else torch.int64
    return torch.arange(start, stop, step, dtype = _resolve(dtype))

def asarray(obj, dtype = None):
    """ tensor of obj. text has no tensor type: a string input gives a numpy string array (it is only used in weight files) """
    if dtype is None and isinstance(obj, (str, np.ndarray)) and np.asarray(obj).dtype.kind == 'U':
        return np.asarray(obj)
    return _t(obj, dtype)

def tile(x, reps):
    reps = (reps,) if isinstance(reps, (int, np.integer)) else tuple(reps)
    return torch.tile(_t(x), reps)

def meshgrid(*arrays, indexing = 'xy'):
    grids = torch.meshgrid(*[_t(a).reshape(-1) for a in arrays], indexing = indexing)
    return tuple(g.clone() for g in grids)

def diag(x, k = 0):
    return torch.diag(_t(x), k)


def _unary(function, x):
    """ function(x); a Python int or float gives a Python float, a tensor keeps its dtype """
    if type(x) is int or type(x) is float:
        return float(function(torch.tensor(float(x), dtype = torch.float64)))
    return function(_t(x))

def _unary_float(function, x):
    """ like _unary, an integer or bool tensor is first made float64 """
    if type(x) is int or type(x) is float:
        return float(function(torch.tensor(float(x), dtype = torch.float64)))
    return function(_floating(x))


#-----------------------------------------------------------------------------#
#                               ELEMENTWISE                                   #
#-----------------------------------------------------------------------------#

def add(x1, x2):
    a, b = _promote(x1, x2)
    return torch.add(a, b)

def subtract(x1, x2):
    a, b = _promote(x1, x2)
    return torch.sub(a, b)

def multiply(x1, x2):
    a, b = _promote(x1, x2)
    return torch.mul(a, b)

def divide(x1, x2):
    a, b = _promote(x1, x2)
    if not a.dtype.is_floating_point:
        a, b = a.to(torch.float64), b.to(torch.float64)
    return torch.div(a, b)

def exp(x):
    return _unary_float(torch.exp, x)

def log(x):
    return _unary_float(torch.log, x)

def sqrt(x):
    return _unary_float(torch.sqrt, x)

def square(x):
    return _unary(torch.square, x)

def abs(x):
    return _unary(torch.abs, x)

def maximum(x1, x2):
    a, b = _promote(x1, x2)
    return torch.maximum(a, b)

def minimum(x1, x2):
    a, b = _promote(x1, x2)
    return torch.minimum(a, b)

def clip(x, min = None, max = None):
    x = _t(x)
    if min is not None:
        x = maximum(x, min)
    if max is not None:
        x = minimum(x, max)
    return x

def where(condition, x1, x2):
    a, b = _promote(x1, x2)
    return torch.where(_t(condition).to(torch.bool), a, b)

def tanh(x):
    return _unary_float(torch.tanh, x)

def sign(x):
    return _unary(torch.sign, x)

def power(x1, x2):
    a, b = _promote(x1, x2)
    return torch.pow(a, b)

def reciprocal(x):
    return torch.reciprocal(_t(x))

def expm1(x):
    return torch.expm1(_t(x))

def logaddexp(x1, x2):
    a, b = _promote(x1, x2)
    return torch.logaddexp(a, b)

def round(x, decimals = 0):
    x = _t(x)
    if x.dtype.is_floating_point:
        return torch.round(x, decimals = decimals)
    if decimals >= 0:
        return x.clone()

    factor = 10.0 ** (-decimals)
    return (torch.round(x.to(torch.float64) / factor) * factor).to(x.dtype)


def sin(x):
    return _unary_float(torch.sin, x)

def cos(x):
    return _unary_float(torch.cos, x)

def erf(x):
    return _unary_float(torch.erf, x)


#-----------------------------------------------------------------------------#
#                                REDUCTIONS                                   #
#-----------------------------------------------------------------------------#

def sum(x, axis = None, keepdims = False):
    x = _t(x)
    if axis is None:
        return _keep(torch.sum(x), x.dim(), keepdims)
    return torch.sum(x, dim = axis, keepdim = keepdims)

def mean(x, axis = None, keepdims = False):
    x = _floating(x)
    if axis is None:
        return _keep(torch.mean(x), x.dim(), keepdims)
    return torch.mean(x, dim = axis, keepdim = keepdims)

def var(x, axis = None, keepdims = False):
    x = _floating(x)
    if axis is None:
        return _keep(torch.var(x, correction = 0), x.dim(), keepdims)
    return torch.var(x, dim = axis, correction = 0, keepdim = keepdims)

def std(x, axis = None, keepdims = False):
    x = _floating(x)
    if axis is None:
        return _keep(torch.std(x, correction = 0), x.dim(), keepdims)
    return torch.std(x, dim = axis, correction = 0, keepdim = keepdims)

def _extreme(function, x, axis, keepdims):
    x = _t(x)
    if x.dtype == torch.bool:
        return _extreme(function, x.to(torch.uint8), axis, keepdims).to(torch.bool)
    return function(x, dim = _dims(axis, x.dim()), keepdim = keepdims)

def max(x, axis = None, keepdims = False):
    return _extreme(torch.amax, x, axis, keepdims)

def min(x, axis = None, keepdims = False):
    return _extreme(torch.amin, x, axis, keepdims)

def prod(x, axis = None, keepdims = False):
    x = _t(x)
    if x.dtype == torch.bool:
        x = x.to(torch.int64)
    if axis is None:
        return _keep(torch.prod(x), x.dim(), keepdims)

    out = x
    for d in sorted(_dims(axis, x.dim()), reverse = True):
        out = torch.prod(out, dim = d, keepdim = keepdims)
    return out

def ptp(x, axis = None, keepdims = False):
    return subtract(max(x, axis, keepdims), min(x, axis, keepdims))

def _arg_extreme(function, x, axis, keepdims):
    x = _t(x)
    if x.dtype == torch.bool:
        x = x.to(torch.uint8)
    if axis is None:
        return _keep(function(x), x.dim(), keepdims)
    return function(x, dim = axis, keepdim = keepdims)

def argmax(x, axis = None, keepdims = False):
    return _arg_extreme(torch.argmax, x, axis, keepdims)

def argmin(x, axis = None, keepdims = False):
    return _arg_extreme(torch.argmin, x, axis, keepdims)

def any(x, axis = None, keepdims = False):
    x = _t(x) != 0
    if axis is None:
        return _keep(torch.any(x), x.dim(), keepdims)
    return torch.any(x, dim = _dims(axis, x.dim()), keepdim = keepdims)

def all(x, axis = None, keepdims = False):
    x = _t(x) != 0
    if axis is None:
        return _keep(torch.all(x), x.dim(), keepdims)
    return torch.all(x, dim = _dims(axis, x.dim()), keepdim = keepdims)

def count_nonzero(x, axis = None, keepdims = False):
    x = _t(x)
    if axis is None:
        return _keep(torch.count_nonzero(x), x.dim(), keepdims)

    dims = _dims(axis, x.dim())
    out  = torch.count_nonzero(x, dim = dims)
    if keepdims:
        for d in sorted(dims):
            out = out.unsqueeze(d)
    return out


#-----------------------------------------------------------------------------#
#                              LINEAR ALGEBRA                                 #
#-----------------------------------------------------------------------------#

def matmul(x1, x2):
    a, b = _promote(x1, x2)
    return torch.matmul(a, b)

def transpose(x, axes = None):
    x = _t(x)
    if x.dim() < 2 and axes is None:
        return x
    return x.permute(tuple(reversed(range(x.dim()))) if axes is None else tuple(axes))

def tensordot(x1, x2, axes = 2):
    a, b = _promote(x1, x2)
    if not isinstance(axes, (int, np.integer)):
        axes = tuple([int(v)] if isinstance(v, (int, np.integer)) else [int(i) for i in v] for v in axes)
    return torch.tensordot(a, b, dims = axes)

def linalg_norm(x, ord = None, axis = None, keepdims = False):
    return torch.linalg.norm(_floating(x), ord = ord, dim = axis, keepdim = keepdims)

def linalg_svd(x, full_matrices = True):
    u, s, vh = torch.linalg.svd(_floating(x), full_matrices = full_matrices)
    return u, s, vh

def linalg_inv(x):
    return torch.linalg.inv(_floating(x))

def linalg_pinv(x):
    return torch.linalg.pinv(_floating(x))


#-----------------------------------------------------------------------------#
#                          SHAPE AND INDEXING                                 #
#-----------------------------------------------------------------------------#

def reshape(x, shape):
    return torch.reshape(_t(x), (shape,) if isinstance(shape, (int, np.integer)) else tuple(shape))

def _common(arrays):
    """ a list of arrays as tensors of one dtype """
    return _promote(*arrays)

def concatenate(arrays, axis = 0):
    return torch.cat(_common(list(arrays)), dim = axis)

def stack(arrays, axis = 0):
    return torch.stack(_common(list(arrays)), dim = axis)

def column_stack(arrays):
    return torch.column_stack(_common(list(arrays)))

def repeat(x, repeats, axis = None):
    x = _t(x)
    if not isinstance(repeats, (int, np.integer)):
        repeats = _t(repeats).to(torch.int64)
    return torch.repeat_interleave(x, repeats, dim = axis)

def _pad_pairs(pad_width, ndim):
    """ pad_width as ndim (before, after) pairs, broadcast as numpy does """
    return [(int(before), int(after)) for before, after in np.broadcast_to(np.asarray(pad_width), (ndim, 2))]

def _reflect_index(n, before, after):
    """ source index of every position of a reflect padded axis of length n (numpy's 'reflect' mode) """
    if n == 1:
        return torch.zeros(n + before + after, dtype = torch.int64)
    period = 2 * (n - 1)
    index  = torch.arange(-before, n + after, dtype = torch.int64) % period
    return torch.where(index >= n, period - index, index)

def _pad_fills(constant_values, ndim):
    """ (before, after) fill value of each axis from a number, a (before, after) pair or one pair per axis """
    values = np.broadcast_to(np.asarray(constant_values), (ndim, 2)) if ndim else np.zeros((0, 2))
    return [(values[axis][0].item(), values[axis][1].item()) for axis in range(ndim)]

def pad(x, pad_width, mode = 'constant', constant_values = 0):
    x     = _t(x)
    pairs = _pad_pairs(pad_width, x.dim())

    if mode == 'constant':
        out_shape = [n + before + after for n, (before, after) in zip(x.shape, pairs)]
        out       = torch.zeros(out_shape, dtype = x.dtype)
        fills     = _pad_fills(constant_values, x.dim())
        for axis, (before, after) in enumerate(pairs):
            # a later axis overwrites the corners of an earlier one, as numpy fills axis by axis
            if before:
                out[(slice(None),) * axis + (slice(0, before),)] = fills[axis][0]
            if after:
                out[(slice(None),) * axis + (slice(out_shape[axis] - after, None),)] = fills[axis][1]
        out[tuple(slice(before, before + n) for n, (before, _) in zip(x.shape, pairs))] = x
        return out

    out = x
    for axis, (before, after) in enumerate(pairs):
        n = out.shape[axis]
        if mode == 'edge':
            index = torch.arange(-before, n + after, dtype = torch.int64).clamp(0, n - 1)
        elif mode == 'reflect':
            index = _reflect_index(n, before, after)
        else:
            raise ValueError('pad: unsupported mode {!r}'.format(mode))
        out = torch.index_select(out, axis, index)

    return out if out is not x else x.clone()

def expand_dims(x, axis):
    x    = _t(x)
    axes = (axis,) if isinstance(axis, (int, np.integer)) else tuple(axis)
    rank = x.dim() + len(axes)
    for a in sorted(int(a) % rank for a in axes):
        x = x.unsqueeze(a)
    return x

def squeeze(x, axis = None):
    x = _t(x)
    if axis is None:
        return torch.squeeze(x)

    for a in ((axis,) if isinstance(axis, (int, np.integer)) else tuple(axis)):
        if x.shape[a] != 1:
            raise ValueError('cannot select an axis to squeeze out which has size not equal to one')
    return torch.squeeze(x, dim = axis if isinstance(axis, (int, np.integer)) else tuple(axis))

def roll(x, shift, axis = None):
    return torch.roll(_t(x), shift, axis)

def delete(x, indices, axis = None):
    x = _t(x)
    if axis is None:
        x, axis = x.reshape(-1), 0

    keep = np.ones(x.shape[axis], dtype = bool)
    keep[to_numpy(indices) if isinstance(indices, torch.Tensor) else indices] = False
    return torch.index_select(x, axis, torch.from_numpy(np.flatnonzero(keep)))

def take(x, indices, axis = None):
    x       = _t(x)
    indices = _t(indices).to(torch.int64)
    if axis is None:
        return x.reshape(-1)[indices]

    axis    = int(axis) % x.dim()
    n       = x.shape[axis]
    indices = torch.where(indices < 0, indices + n, indices)
    out     = torch.index_select(x, axis, indices.reshape(-1))

    return out.reshape(tuple(x.shape[:axis]) + tuple(indices.shape) + tuple(x.shape[axis + 1:]))

def nonzero(x):
    return torch.nonzero(_t(x), as_tuple = True)

def _index(indices):
    """ an index expression with arrays, lists and tensors made into tensors """
    if isinstance(indices, tuple):
        return tuple(_index(i) for i in indices)
    if isinstance(indices, (slice, int, type(None), type(Ellipsis))):
        return indices
    tensor = _t(indices)
    return tensor if tensor.dtype == torch.bool else tensor.to(torch.int64)

def index_update(x, indices, values):
    """ a copy of x in which x[indices] = values; x itself is not written """
    updated = _t(x).clone()
    updated[_index(indices)] = _t(values).to(updated.dtype)
    return updated

def index_add(x, indices, values):
    """ a copy of x in which values are added at x[indices]; a repeated index accumulates. x itself is not written """
    x         = _t(x)
    positions = torch.arange(x.numel(), dtype = torch.int64).reshape(x.shape)[_index(indices)]  # flat position in x of every selected element
    values    = torch.broadcast_to(_t(values).to(x.dtype), positions.shape)

    # a position selected several times receives the sum of its values
    sums = torch.zeros(x.numel(), dtype = x.dtype).index_add_(0, positions.reshape(-1), values.reshape(-1))

    return x + sums.reshape(x.shape)


def _axis(axis, ndim):
    """ axis as a non negative int; IndexError when it is out of range """
    if axis is None or isinstance(axis, bool) or not isinstance(axis, (int, np.integer)):
        raise TypeError('axis must be an integer, got {!r}'.format(axis))
    if not -ndim <= axis < ndim:
        raise IndexError('axis {} is out of range for an array of {} dimensions'.format(axis, ndim))
    return int(axis) % ndim

def tril(x, k = 0):
    """ x with the elements above the k-th diagonal of the last two axes set to zero; needs 2 or more dimensions """
    x = _t(x)
    if x.dim() < 2:
        raise ValueError('tril needs an array with at least 2 dimensions, got {}'.format(x.dim()))
    return torch.tril(x, int(k))

def cumsum(x, axis = None):
    """ running sum along axis; axis None runs over the flattened array """
    x = _t(x)
    if axis is None:
        return torch.cumsum(x.reshape(-1), 0)
    return torch.cumsum(x, _axis(axis, x.dim()))

def take_along_axis(x, indices, axis):
    """ the values of x picked by the integer array indices along axis; the other axes broadcast """
    x       = _t(x)
    indices = _t(indices)
    if indices.dtype.is_floating_point or indices.dtype == torch.bool:
        raise IndexError('indices must be an integer array, got {}'.format(str(indices.dtype).replace('torch.', '')))
    if indices.dim() != x.dim():
        raise ValueError('indices and x must have the same number of dimensions, got {} and {}'.format(indices.dim(), x.dim()))

    axis = _axis(axis, x.dim())
    n    = x.shape[axis]
    if indices.numel() and (indices.min() < -n or indices.max() >= n):
        raise IndexError('an index is out of range for axis {} of size {}'.format(axis, n))

    indices = indices.to(torch.int64)
    indices = torch.where(indices < 0, indices + n, indices)
    shape   = [_py.max(a, b) if _py.min(a, b) == 1 else a for a, b in zip(x.shape, indices.shape)]
    if _py.any(a != b and _py.min(a, b) != 1 for d, (a, b) in enumerate(zip(x.shape, indices.shape)) if d != axis):
        raise ValueError('indices of shape {} do not broadcast against x of shape {}'.format(tuple(indices.shape), tuple(x.shape)))

    x_shape       = list(shape)
    x_shape[axis] = n
    index_shape   = list(shape)
    index_shape[axis] = indices.shape[axis]

    return torch.gather(x.expand(x_shape), axis, indices.expand(index_shape))

def argsort(x, axis = -1, descending = False):
    """ int64 indices that sort x along axis; a stable sort, so equal elements keep the lower index first in both directions """
    x    = _t(x)
    axis = _axis(axis, x.dim())
    if not descending:
        return torch.sort(x, dim = axis, stable = True).indices

    # ascending sort of the reversed axis, read backwards: the ties come out with the lower original index first
    reverse = torch.flip(torch.sort(torch.flip(x, (axis,)), dim = axis, stable = True).indices, (axis,))
    return x.shape[axis] - 1 - reverse


#-----------------------------------------------------------------------------#
#                                  RANDOM                                     #
#-----------------------------------------------------------------------------#

# one generator owned by the backend. every draw below comes from it; torch's and numpy's global generators are never used

_generator = torch.Generator(device = 'cpu')
_generator.seed()

def seed(n = None):
    """ seed the backend generator with an int >= 0, or from the operating system when n is None """
    if n is not None:
        if isinstance(n, bool) or not isinstance(n, (int, np.integer)):
            raise TypeError("seed must be an int or None, got {!r}".format(n))
        if n < 0:
            raise ValueError("seed must be >= 0, got {!r}".format(n))
        _generator.manual_seed(int(n))
    else:
        _generator.seed()

def _size(size):
    """ size argument (None, int or sequence) as a tuple """
    if size is None:
        return ()
    if isinstance(size, (int, np.integer)):
        return (int(size),)
    return tuple(int(s) for s in size)

def _plain(v):
    """ a numpy or torch scalar as a Python float, so that it does not upcast a float32 draw """
    if isinstance(v, (torch.Tensor, np.ndarray)):
        return v.item() if v.ndim == 0 else _t(v)
    return float(v) if isinstance(v, np.generic) else v

def normal(loc = 0.0, scale = 1.0, size = None, dtype = None):
    loc, scale = _plain(loc), _plain(scale)
    return loc + scale * torch.randn(_size(size), generator = _generator, dtype = _float_dtype(dtype))

def uniform(low = 0.0, high = 1.0, size = None, dtype = None):
    low, high = _plain(low), _plain(high)
    return low + (high - low) * torch.rand(_size(size), generator = _generator, dtype = _float_dtype(dtype))

def dropout_mask(shape, keep_prob, dtype = None):
    """ elements are 0 or 1 / keep_prob, each kept with probability keep_prob """
    dtype = _float_dtype(dtype)
    mask  = (torch.rand(_size(shape), generator = _generator, dtype = dtype) < keep_prob).to(dtype)
    return mask / keep_prob

def permutation(n):
    if isinstance(n, (int, np.integer)):
        return torch.randperm(int(n), generator = _generator)
    x = _t(n)
    return x[torch.randperm(x.shape[0], generator = _generator)]

def randint(low, high = None, size = None):
    if high is None:
        low, high = 0, low
    return torch.randint(int(low), int(high), _size(size), generator = _generator, dtype = torch.int64)

class _RandomState(object):
    """ draws from its own legacy numpy generator when given a seed (to give numpy's permutations and choices),
        from the backend generator otherwise """

    def __init__(self, seed):
        self._seeded = None if seed is None else np.random.RandomState(seed)

    def choice(self, n, size = None):
        if self._seeded is None:
            return randint(0, n, size)
        return _t(np.asarray(self._seeded.choice(n, size)))

    def permutation(self, n):
        if self._seeded is None:
            return permutation(n)
        return _t(np.asarray(self._seeded.permutation(to_numpy(n) if not isinstance(n, (int, np.integer)) else n)))

def random_state(seed = None):
    """ an object with choice(n, size) and permutation(n); a given seed leaves the backend generator alone """
    return _RandomState(seed)


#-----------------------------------------------------------------------------#
#                           IN-PLACE-OR-RETURN                                #
#-----------------------------------------------------------------------------#

def iadd(x, y):
    """ x + y, written into x. callers rebind the result """
    return _t(x).add_(_t(y))

def isub(x, y):
    """ x - y, written into x. callers rebind the result """
    return _t(x).sub_(_t(y))

def imul(x, y):
    """ x * y, written into x. callers rebind the result """
    return _t(x).mul_(_t(y))

def idiv(x, y):
    """ x / y, written into x. callers rebind the result """
    return _t(x).div_(_t(y))

def iaddscaled(x, y, alpha, scratch):
    """ x + alpha * y, written into x; alpha * y is formed in scratch (a tensor shaped like y). callers rebind the result """
    torch.mul(_t(y), alpha, out = _t(scratch))
    return _t(x).add_(_t(scratch))

def add_into(out, x, y):
    """ x + y, written into out. callers rebind the result """
    return torch.add(_t(x), _t(y), out = _t(out))

def subtract_into(out, x, y):
    """ x - y, written into out. callers rebind the result """
    return torch.sub(_t(x), _t(y), out = _t(out))

def multiply_into(out, x, y):
    """ x * y, written into out. callers rebind the result """
    return torch.mul(_t(x), _t(y), out = _t(out))

def divide_into(out, x, y):
    """ x / y, written into out. callers rebind the result """
    return torch.div(_t(x), _t(y), out = _t(out))

def square_into(out, x):
    """ x squared, written into out. callers rebind the result """
    return torch.square(_t(x), out = _t(out))

def sqrt_into(out, x):
    """ square root of x, written into out. callers rebind the result """
    return torch.sqrt(_t(x), out = _t(out))

def abs_into(out, x):
    """ absolute value of x, written into out. callers rebind the result """
    return torch.abs(_t(x), out = _t(out))

def maximum_into(out, x, y):
    """ elementwise maximum of x and y, written into out. callers rebind the result """
    return torch.maximum(_t(x), _t(y), out = _t(out))


#-----------------------------------------------------------------------------#
#                           CONVERSION AND INFORMATION                        #
#-----------------------------------------------------------------------------#

def to_numpy(x):
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    if isinstance(x, (list, tuple)) and _py.any(isinstance(item, torch.Tensor) for item in x):
        return _t(x).detach().cpu().numpy()
    return np.asarray(x)

def detach(x):
    """ x as a tensor without history. a new tensor object that shares the memory of x """
    return _t(x).detach()

def tolist(x):
    return to_numpy(x).tolist()

def array_str(x, float_format = '{0:.4f}'):
    """ text of an array with every float written with float_format """
    return np.array2string(to_numpy(x), formatter = {'float_kind': float_format.format})

def astype(x, dtype):
    return _t(x).to(_resolve(dtype), copy = True)

def copy(x):
    return _t(x).clone()

def shape(x):
    if isinstance(x, torch.Tensor):
        return tuple(int(d) for d in x.shape)
    return tuple(int(d) for d in np.shape(x))

def dtype(x):
    if isinstance(x, torch.Tensor):
        return _name(x)
    return np.asarray(x).dtype.name

def ndim(x):
    if isinstance(x, torch.Tensor):
        return int(x.dim())
    return int(np.ndim(x))

def size(x):
    if isinstance(x, torch.Tensor):
        return int(x.numel())
    return int(np.size(x))


#-----------------------------------------------------------------------------#
#                                    FILES                                    #
#-----------------------------------------------------------------------------#

def save_arrays(path, arrays):
    """ write a dict of str -> array (numeric or string) as one uncompressed .npz archive at exactly path """
    converted = {}
    for key, value in arrays.items():
        array = np.asarray(to_numpy(value))
        if array.dtype.kind not in 'biufU':
            raise ValueError('save_arrays: array {!r} has dtype {}; only numeric and string arrays can be saved'.format(key, array.dtype))
        converted[str(key)] = array

    with open(path, 'wb') as handle:
        np.savez(handle, **converted)

def load_arrays(path):
    """ read an .npz archive into a dict of str -> tensor (string arrays stay numpy arrays). never unpickles; object arrays
        raise ValueError """
    try:
        with np.load(path, allow_pickle = False) as archive:
            if not hasattr(archive, 'files'):
                raise ValueError('not an .npz archive')
            arrays = {key: archive[key] for key in archive.files}
    except FileNotFoundError:
        raise
    except (ValueError, OSError, EOFError, KeyError, _zipfile.BadZipFile) as error:
        raise ValueError('load_arrays: {!r} is not a readable .npz archive of numeric or string arrays ({})'.format(str(path), error))

    return {key: (_from_numpy(array) if array.dtype.kind in 'biuf' else array) for key, array in arrays.items()}


#-----------------------------------------------------------------------------#
#                 IM2COL AND COL2IM USING KERNEL OFFSET SLICES                #
#-----------------------------------------------------------------------------#

def _pad_inputs(x, padding):
    """ zero pad the height and width of a (N, C, H, W) input. returns the input itself when there is no padding """
    (pad_top, pad_bottom), (pad_left, pad_right) = padding
    if pad_top == pad_bottom == pad_left == pad_right == 0:
        return x

    N, C, H, W = x.shape
    x_padded   = torch.zeros((N, C, H + pad_top + pad_bottom, W + pad_left + pad_right), dtype = x.dtype)
    x_padded[:, :, pad_top:pad_top + H, pad_left:pad_left + W] = x

    return x_padded

def im2col(x, field_height, field_width, padding = ((0, 0), (0, 0)), strides = (1, 1)):
    """ columns of shape (C * field_height * field_width, N * out_height * out_width) of (N, C, H, W) inputs; the rows are
        ordered (channel, row offset, column offset), the columns (sample, output row, output column) """

    x                           = _t(x)
    N, C, H, W                  = x.shape
    (pad_top, _), (pad_left, _) = padding
    stride_height, stride_width = strides
    out_height, out_width       = get_window_dims(H, W, field_height, field_width, padding, strides)

    # channels first so that every slice copy below is over contiguous memory
    x_padded = torch.zeros((C, N, H + int(_py.sum(padding[0])), W + int(_py.sum(padding[1]))), dtype = x.dtype)
    x_padded[:, :, pad_top:pad_top + H, pad_left:pad_left + W] = x.permute(1, 0, 2, 3)

    cols = torch.empty((C, field_height, field_width, N, out_height, out_width), dtype = x.dtype)
    for i in range(field_height):
        for j in range(field_width):
            cols[:, i, j] = x_padded[:,
                                     :,
                                     i:i + stride_height * out_height:stride_height,
                                     j:j + stride_width  * out_width:stride_width]

    return cols.reshape(C * field_height * field_width, N * out_height * out_width)

def col2im(cols, x_shape, field_height, field_width, padding = ((0, 0), (0, 0)), strides = (1, 1)):
    """ the inverse of im2col: adds every column back into the position it was copied from. (N, C, H, W) result """

    cols                        = _t(cols)
    N, C, H, W                  = x_shape
    (pad_top, _), (pad_left, _) = padding
    stride_height, stride_width = strides
    out_height, out_width       = get_window_dims(H, W, field_height, field_width, padding, strides)

    cols     = cols.reshape(C, field_height, field_width, N, out_height, out_width)
    x_padded = torch.zeros((C, N, H + int(_py.sum(padding[0])), W + int(_py.sum(padding[1]))), dtype = cols.dtype)

    for i in range(field_height):
        for j in range(field_width):
            x_padded[:,
                     :,
                     i:i + stride_height * out_height:stride_height,
                     j:j + stride_width  * out_width:stride_width] += cols[:, i, j]

    return x_padded[:, :, pad_top:pad_top + H, pad_left:pad_left + W].permute(1, 0, 2, 3).contiguous()


#-----------------------------------------------------------------------------#
#                              CONVOLUTION                                    #
#-----------------------------------------------------------------------------#

def conv2d_forward(x, weights, bias, strides, padding):
    """
    2D convolution of (N, C, H, W) inputs with (F, C, kh, kw) weights and (F, 1) bias

    Returns:
        tuple: the (N, F, H_out, W_out) output and an opaque cache for conv2d_backward
    """

    x, weights, bias = _t(x), _t(weights), _t(bias)

    input_height, input_width                  = x.shape[2], x.shape[3]
    filter_num, _, kernel_height, kernel_width = weights.shape

    pad = get_pad(padding, input_height, input_width, strides[0], strides[1], kernel_height, kernel_width)
    pad_height, pad_width = pad

    # confirm dimensions
    assert (input_height + _py.sum(pad_height) - kernel_height) % strides[0] == 0, 'height does not work'
    assert (input_width  + _py.sum(pad_width)  - kernel_width)  % strides[1] == 0, 'width does not work'

    x_padded = _pad_inputs(x, pad)
    output   = torch.nn.functional.conv2d(x_padded, weights, bias.reshape(-1), stride = tuple(strides))

    # the cache keeps its own copies: later in-place changes of the input or the weights must not change it
    cache = (tuple(x.shape), weights.detach().clone(), (x_padded.detach().clone() if x_padded is x else x_padded.detach()), pad, tuple(strides))

    return output, cache

def conv2d_backward(grad, cache):
    """ gradients (dx, dweights, dbias) of conv2d_forward given the gradient of its output and its cache """

    x_shape, weights, x_padded, pad, strides = cache
    grad                                     = _t(grad)

    dbias    = torch.sum(grad, dim = (0, 2, 3)).reshape(weights.shape[0], 1)
    dweights = torch.nn.grad.conv2d_weight(x_padded, weights.shape, grad, stride = strides)
    dx       = torch.nn.grad.conv2d_input(x_padded.shape, weights, grad, stride = strides)

    return _unpad(dx, pad, x_shape), dweights, dbias


#-----------------------------------------------------------------------------#
#                                 POOLING                                     #
#-----------------------------------------------------------------------------#

def _window_slices(pool_size, strides, out_height, out_width):
    """ one (row, column) slice pair per pool offset. each pair selects the element at that offset in every window """
    for i in range(pool_size[0]):
        for j in range(pool_size[1]):
            yield (slice(i, i + strides[0] * out_height, strides[0]),
                   slice(j, j + strides[1] * out_width,  strides[1]))

def _pool_setup(x, pool_size, strides, padding):
    """ padding, padded inputs and window counts of a pooling pass """
    input_height, input_width = x.shape[2], x.shape[3]

    pad = get_pad(padding, input_height, input_width, strides[0], strides[1], pool_size[0], pool_size[1])
    pad_height, pad_width = pad

    assert (input_height + _py.sum(pad_height) - pool_size[0]) % strides[0] == 0, 'Invalid height'
    assert (input_width  + _py.sum(pad_width)  - pool_size[1]) % strides[1] == 0, 'Invalid width'

    out_height, out_width = get_window_dims(input_height, input_width, pool_size[0], pool_size[1], pad, strides)

    return pad, _pad_inputs(x, pad), out_height, out_width

def _unpad(d_inputs_padded, pad, x_shape):
    (pad_top, _), (pad_left, _) = pad
    return d_inputs_padded[:, :, pad_top:pad_top + x_shape[2], pad_left:pad_left + x_shape[3]].contiguous()

def _route_to_first_maximum(x_padded, output, grad, pool_size, strides):
    """ gradient of the padded inputs: the gradient of each window goes to its first maximum, in row then column order """
    d_inputs_padded = torch.zeros_like(x_padded)
    routed          = torch.zeros(grad.shape, dtype = torch.bool)
    for rows, cols in _window_slices(pool_size, strides, grad.shape[2], grad.shape[3]):
        is_max  = x_padded[:, :, rows, cols] == output
        is_max &= ~routed
        routed |= is_max

        d_inputs_padded[:, :, rows, cols] += is_max * grad

    return d_inputs_padded

class _MaxPool(torch.autograd.Function):
    """ window maximum whose autograd gradient follows the manual rule (first maximum), not the equal split of torch.maximum """

    @staticmethod
    def forward(ctx, x_padded, pool_size, strides, out_height, out_width):
        output = None
        for rows, cols in _window_slices(pool_size, strides, out_height, out_width):
            window_elems = x_padded[:, :, rows, cols]
            output       = window_elems.clone() if output is None else torch.maximum(output, window_elems)

        ctx.pool_size, ctx.strides = pool_size, strides
        ctx.save_for_backward(x_padded, output)

        return output

    @staticmethod
    def backward(ctx, grad):
        x_padded, output = ctx.saved_tensors

        return _route_to_first_maximum(x_padded, output, grad, ctx.pool_size, ctx.strides), None, None, None, None

def max_pool2d_forward(x, pool_size, strides, padding):
    """ max pooling of (N, C, H, W) inputs. returns the output and an opaque cache for max_pool2d_backward """
    x = _t(x)
    pad, x_padded, out_height, out_width = _pool_setup(x, pool_size, strides, padding)

    output = _MaxPool.apply(x_padded, pool_size, strides, out_height, out_width)

    # the cache keeps its own copies of the output, and of the input when no padding made a fresh array
    x_cached = x_padded.detach().clone() if x_padded is x else x_padded.detach()

    return output, (tuple(x.shape), x_cached, output.detach().clone(), pad, pool_size, strides)

def max_pool2d_backward(grad, cache):
    """ the gradient of each window goes to its first maximum, in row then column order """
    x_shape, x_padded, output, pad, pool_size, strides = cache
    grad = _t(grad)

    d_inputs_padded = _route_to_first_maximum(x_padded, output, grad, pool_size, strides)

    return _unpad(d_inputs_padded, pad, x_shape)

def avg_pool2d_forward(x, pool_size, strides, padding):
    """ average pooling of (N, C, H, W) inputs. returns the output and an opaque cache for avg_pool2d_backward """
    x = _t(x)
    pad, x_padded, out_height, out_width = _pool_setup(x, pool_size, strides, padding)

    output = None
    for rows, cols in _window_slices(pool_size, strides, out_height, out_width):
        window_elems = x_padded[:, :, rows, cols]
        output       = window_elems.clone() if output is None else output + window_elems

    output = output / (pool_size[0] * pool_size[1])

    return output, (tuple(x.shape), tuple(x_padded.shape), pad, pool_size, strides)

def avg_pool2d_backward(grad, cache):
    x_shape, padded_shape, pad, pool_size, strides = cache
    grad = _t(grad)

    grad_share      = grad / (pool_size[0] * pool_size[1])
    d_inputs_padded = torch.zeros(padded_shape, dtype = grad.dtype)
    for rows, cols in _window_slices(pool_size, strides, grad.shape[2], grad.shape[3]):
        d_inputs_padded[:, :, rows, cols] += grad_share

    return _unpad(d_inputs_padded, pad, x_shape)


#-----------------------------------------------------------------------------#
#                                EMBEDDING                                    #
#-----------------------------------------------------------------------------#

def embedding_lookup(weights, indices):
    """ rows of weights (num_embeddings, D) for an integer index array of any shape: indices.shape + (D,) """
    return _t(weights)[_t(indices).to(torch.int64)].contiguous()

def embedding_backward(grad, indices, num_embeddings):
    """ gradient of the weights: a row used several times receives the sum of its gradient rows """
    grad      = _t(grad)
    grad_rows = grad.reshape(-1, grad.shape[-1])
    flat      = _t(indices).reshape(-1).to(torch.int64)

    if flat.numel() and (int(flat.max()) >= num_embeddings or int(flat.min()) < 0):
        raise IndexError('embedding_backward: an index is out of bounds for {} embeddings'.format(num_embeddings))

    return torch.zeros((num_embeddings, grad_rows.shape[1]), dtype = grad.dtype).index_add(0, flat, grad_rows)


#-----------------------------------------------------------------------------#
#                                  ENGINE                                     #
#-----------------------------------------------------------------------------#

def auto_engine():
    """ the engine that gets gradients from torch.autograd. it lives in ztlearn/backend/torch_engine.py and is imported on use """
    from .torch_engine import TorchEngine
    return TorchEngine()
