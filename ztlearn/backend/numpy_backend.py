# -*- coding: utf-8 -*-

"""
The numpy backend: plain functions over numpy arrays.

Library code reaches this module as ``B.<function>`` where ``B`` is the
``ztlearn.backend`` package. Names that shadow Python builtins (sum, max, min,
abs, round, any, all) are defined here on purpose; inside this module the
builtins are reached as ``_py.<name>``.
"""

import builtins as _py
import zipfile as _zipfile
import numpy   as np

from scipy import special as _special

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

def floatx():
    """ name of the default float type """
    return _FLOATX

def set_floatx(name):
    """ set the default float type: 'float32' or 'float64' """
    global _FLOATX
    if name not in _FLOAT_TYPES:
        raise ValueError("Unknown float type {!r}; accepted values: {}".format(name, ', '.join(_FLOAT_TYPES)))
    _FLOATX = name

def _resolve(dtype):
    """ dtype argument to a numpy dtype, None stays None """
    return None if dtype is None else np.dtype(dtype)

def _float_dtype(dtype):
    """ dtype argument to a numpy dtype, None gives the default float type """
    return np.dtype(_FLOATX if dtype is None else dtype)


#-----------------------------------------------------------------------------#
#                                CREATION                                     #
#-----------------------------------------------------------------------------#

def zeros(shape, dtype = None):
    return np.zeros(shape, dtype = _float_dtype(dtype))

def ones(shape, dtype = None):
    return np.ones(shape, dtype = _float_dtype(dtype))

def zeros_like(x, dtype = None):
    return np.zeros_like(x, dtype = _resolve(dtype))

def ones_like(x, dtype = None):
    return np.ones_like(x, dtype = _resolve(dtype))

def empty(shape, dtype = None):
    return np.empty(shape, dtype = _float_dtype(dtype))

def full(shape, fill_value, dtype = None):
    return np.full(shape, fill_value, dtype = _float_dtype(dtype))

def eye(n_rows, n_cols = None, dtype = None):
    return np.eye(n_rows, n_cols, dtype = _float_dtype(dtype))

def arange(start, stop = None, step = 1, dtype = None):
    return np.arange(start, stop, step, dtype = _resolve(dtype))

def asarray(obj, dtype = None):
    return np.asarray(obj, dtype = _resolve(dtype))

def tile(x, reps):
    return np.tile(x, reps)

def meshgrid(*arrays, indexing = 'xy'):
    return np.meshgrid(*arrays, indexing = indexing)

def diag(x, k = 0):
    return np.diag(x, k)


def _unary(function, x):
    """ function(x); a Python int or float gives a Python float, an array keeps its dtype """
    if type(x) is int or type(x) is float:
        return float(function(float(x)))
    return function(x)


#-----------------------------------------------------------------------------#
#                               ELEMENTWISE                                   #
#-----------------------------------------------------------------------------#

def add(x1, x2):
    return np.add(x1, x2)

def subtract(x1, x2):
    return np.subtract(x1, x2)

def multiply(x1, x2):
    return np.multiply(x1, x2)

def divide(x1, x2):
    return np.divide(x1, x2)

def exp(x):
    return _unary(np.exp, x)

def log(x):
    return _unary(np.log, x)

def sqrt(x):
    return _unary(np.sqrt, x)

def square(x):
    return _unary(np.square, x)

def abs(x):
    return _unary(np.abs, x)

def maximum(x1, x2):
    return np.maximum(x1, x2)

def minimum(x1, x2):
    return np.minimum(x1, x2)

def clip(x, min = None, max = None):
    return np.clip(x, min, max)

def where(condition, x1, x2):
    return np.where(condition, x1, x2)

def tanh(x):
    return _unary(np.tanh, x)

def sign(x):
    return _unary(np.sign, x)

def power(x1, x2):
    return np.power(x1, x2)

def reciprocal(x):
    return np.reciprocal(x)

def expm1(x):
    return np.expm1(x)

def logaddexp(x1, x2):
    return np.logaddexp(x1, x2)

def round(x, decimals = 0):
    return np.round(x, decimals)

def _float_unary(function, x):
    """ like _unary, an integer or bool array is first made float64 """
    if type(x) is int or type(x) is float:
        return float(function(float(x)))
    x = np.asarray(x)
    return function(x if x.dtype.kind == 'f' else x.astype(np.float64))

def sin(x):
    return _float_unary(np.sin, x)

def cos(x):
    return _float_unary(np.cos, x)

def erf(x):
    return _float_unary(_special.erf, x)


#-----------------------------------------------------------------------------#
#                                REDUCTIONS                                   #
#-----------------------------------------------------------------------------#

def sum(x, axis = None, keepdims = False):
    return np.sum(x, axis = axis, keepdims = keepdims)

def mean(x, axis = None, keepdims = False):
    return np.mean(x, axis = axis, keepdims = keepdims)

def var(x, axis = None, keepdims = False):
    return np.var(x, axis = axis, keepdims = keepdims)

def std(x, axis = None, keepdims = False):
    return np.std(x, axis = axis, keepdims = keepdims)

def max(x, axis = None, keepdims = False):
    return np.max(x, axis = axis, keepdims = keepdims)

def min(x, axis = None, keepdims = False):
    return np.min(x, axis = axis, keepdims = keepdims)

def prod(x, axis = None, keepdims = False):
    return np.prod(x, axis = axis, keepdims = keepdims)

def ptp(x, axis = None, keepdims = False):
    return np.ptp(x, axis = axis, keepdims = keepdims)

def argmax(x, axis = None, keepdims = False):
    return np.argmax(x, axis = axis, keepdims = keepdims)

def argmin(x, axis = None, keepdims = False):
    return np.argmin(x, axis = axis, keepdims = keepdims)

def any(x, axis = None, keepdims = False):
    return np.any(x, axis = axis, keepdims = keepdims)

def all(x, axis = None, keepdims = False):
    return np.all(x, axis = axis, keepdims = keepdims)

def count_nonzero(x, axis = None, keepdims = False):
    return np.count_nonzero(x, axis = axis, keepdims = keepdims)


#-----------------------------------------------------------------------------#
#                              LINEAR ALGEBRA                                 #
#-----------------------------------------------------------------------------#

def matmul(x1, x2):
    return np.matmul(x1, x2)

def transpose(x, axes = None):
    return np.transpose(x, axes)

def tensordot(x1, x2, axes = 2):
    return np.tensordot(x1, x2, axes = axes)

def linalg_norm(x, ord = None, axis = None, keepdims = False):
    return np.linalg.norm(x, ord = ord, axis = axis, keepdims = keepdims)

def linalg_svd(x, full_matrices = True):
    return np.linalg.svd(x, full_matrices = full_matrices)

def linalg_inv(x):
    return np.linalg.inv(x)

def linalg_pinv(x):
    return np.linalg.pinv(x)


#-----------------------------------------------------------------------------#
#                          SHAPE AND INDEXING                                 #
#-----------------------------------------------------------------------------#

def reshape(x, shape):
    return np.reshape(x, shape)

def concatenate(arrays, axis = 0):
    return np.concatenate(arrays, axis = axis)

def stack(arrays, axis = 0):
    return np.stack(arrays, axis = axis)

def column_stack(arrays):
    return np.column_stack(arrays)

def repeat(x, repeats, axis = None):
    return np.repeat(x, repeats, axis = axis)

def pad(x, pad_width, mode = 'constant', constant_values = 0):
    if mode == 'constant':
        return np.pad(x, pad_width, mode = mode, constant_values = constant_values)
    return np.pad(x, pad_width, mode = mode)

def expand_dims(x, axis):
    return np.expand_dims(x, axis)

def squeeze(x, axis = None):
    return np.squeeze(x, axis = axis)

def roll(x, shift, axis = None):
    return np.roll(x, shift, axis = axis)

def delete(x, indices, axis = None):
    return np.delete(x, indices, axis)

def take(x, indices, axis = None):
    return np.take(x, indices, axis = axis)

def nonzero(x):
    return np.nonzero(x)

def index_update(x, indices, values):
    """ a copy of x in which x[indices] = values; x itself is not written """
    updated = np.array(x, copy = True)
    updated[indices] = values
    return updated

def index_add(x, indices, values):
    """ a copy of x in which values are added at x[indices]; a repeated index accumulates. x itself is not written """
    x         = np.asarray(x)
    positions = np.arange(x.size).reshape(x.shape)[indices]  # flat position in x of every selected element
    values    = np.broadcast_to(values, positions.shape)

    # one weighted count per position of x: a position selected several times receives the sum of its values
    sums = np.bincount(positions.ravel(), weights = values.ravel(), minlength = x.size)

    return x + sums.reshape(x.shape).astype(x.dtype)

def tril(x, k = 0):
    """ x with the elements above the k-th diagonal of the last two axes set to zero; needs 2 or more dimensions """
    x = np.asarray(x)
    if x.ndim < 2:
        raise ValueError('tril needs an array with at least 2 dimensions, got {}'.format(x.ndim))
    return np.tril(x, k)

def cumsum(x, axis = None):
    """ running sum along axis; axis None runs over the flattened array """
    return np.cumsum(x, axis = axis)

def take_along_axis(x, indices, axis):
    """ the values of x picked by the integer array indices along axis; the other axes broadcast """
    if axis is None:
        raise TypeError('take_along_axis needs an integer axis')
    return np.take_along_axis(np.asarray(x), np.asarray(indices), axis)

def argsort(x, axis = -1, descending = False):
    """ int64 indices that sort x along axis; a stable sort, so equal elements keep the lower index first in both directions """
    x = np.asarray(x)
    if not descending:
        return np.argsort(x, axis = axis, kind = 'stable').astype(np.int64)

    # ascending sort of the reversed axis, read backwards: the ties come out with the lower original index first
    n       = x.shape[axis]
    reverse = np.flip(np.argsort(np.flip(x, axis), axis = axis, kind = 'stable'), axis)
    return (n - 1 - reverse).astype(np.int64)


#-----------------------------------------------------------------------------#
#                                  RANDOM                                     #
#-----------------------------------------------------------------------------#

# one generator owned by the backend. every draw below comes from it; numpy's global generator is never used

_generator = np.random.default_rng()

def seed(n = None):
    """ seed the backend generator with an int >= 0, or from the operating system when n is None """
    global _generator
    if n is not None:
        if isinstance(n, bool) or not isinstance(n, (int, np.integer)):
            raise TypeError("seed must be an int or None, got {!r}".format(n))
        if n < 0:
            raise ValueError("seed must be >= 0, got {!r}".format(n))
        n = int(n)
    _generator = np.random.default_rng(n)

def _plain(v):
    """ a numpy scalar as a Python float, so that it does not upcast a float32 draw """
    return float(v) if np.ndim(v) == 0 else v

def normal(loc = 0.0, scale = 1.0, size = None, dtype = None):
    loc, scale = _plain(loc), _plain(scale)
    return loc + scale * _generator.standard_normal(size, dtype = _float_dtype(dtype))

def uniform(low = 0.0, high = 1.0, size = None, dtype = None):
    low, high = _plain(low), _plain(high)
    return low + (high - low) * _generator.random(size, dtype = _float_dtype(dtype))

def dropout_mask(shape, keep_prob, dtype = None):
    """ elements are 0 or 1 / keep_prob, each kept with probability keep_prob. no float64 array is made for float32 """
    mask = _generator.random(shape, dtype = _float_dtype(dtype)) < keep_prob
    mask = mask.astype(_float_dtype(dtype))
    return np.divide(mask, keep_prob, out = mask)

def permutation(n):
    return _generator.permutation(n)

def randint(low, high = None, size = None):
    return _generator.integers(low, high, size)

class _RandomState(object):
    """ draws from its own legacy numpy generator when given a seed, from the backend generator otherwise """

    def __init__(self, seed):
        self._seeded = None if seed is None else np.random.RandomState(seed)

    def _source(self):
        return _generator if self._seeded is None else self._seeded

    def choice(self, n, size = None):
        return self._source().choice(n, size)

    def permutation(self, n):
        return self._source().permutation(n)

def random_state(seed = None):
    """ an object with choice(n, size) and permutation(n); a given seed leaves the backend generator alone """
    return _RandomState(seed)


#-----------------------------------------------------------------------------#
#                           IN-PLACE-OR-RETURN                                #
#-----------------------------------------------------------------------------#

def iadd(x, y):
    """ x + y, written into x. callers rebind the result """
    return np.add(x, y, out = x)

def isub(x, y):
    """ x - y, written into x. callers rebind the result """
    return np.subtract(x, y, out = x)

def imul(x, y):
    """ x * y, written into x. callers rebind the result """
    return np.multiply(x, y, out = x)

def idiv(x, y):
    """ x / y, written into x. callers rebind the result """
    return np.divide(x, y, out = x)

def iaddscaled(x, y, alpha, scratch):
    """ x + alpha * y, written into x; alpha * y is formed in scratch (an array shaped like y). callers rebind the result """
    np.multiply(y, alpha, out = scratch)
    return np.add(x, scratch, out = x)

def add_into(out, x, y):
    """ x + y, written into out. callers rebind the result """
    return np.add(x, y, out = out)

def subtract_into(out, x, y):
    """ x - y, written into out. callers rebind the result """
    return np.subtract(x, y, out = out)

def multiply_into(out, x, y):
    """ x * y, written into out. callers rebind the result """
    return np.multiply(x, y, out = out)

def divide_into(out, x, y):
    """ x / y, written into out. callers rebind the result """
    return np.divide(x, y, out = out)

def square_into(out, x):
    """ x squared, written into out. callers rebind the result """
    return np.square(x, out = out)

def sqrt_into(out, x):
    """ square root of x, written into out. callers rebind the result """
    return np.sqrt(x, out = out)

def abs_into(out, x):
    """ absolute value of x, written into out. callers rebind the result """
    return np.abs(x, out = out)

def maximum_into(out, x, y):
    """ elementwise maximum of x and y, written into out. callers rebind the result """
    return np.maximum(x, y, out = out)


#-----------------------------------------------------------------------------#
#                           CONVERSION AND INFORMATION                        #
#-----------------------------------------------------------------------------#

def to_numpy(x):
    return np.asarray(x)

def detach(x):
    """ x as a plain backend array, without history: the same array when x is one already """
    return np.asarray(x)

def tolist(x):
    return np.asarray(x).tolist()

def array_str(x, float_format = '{0:.4f}'):
    """ text of an array with every float written with float_format """
    return np.array2string(np.asarray(x), formatter = {'float_kind': float_format.format})

def astype(x, dtype):
    return np.asarray(x).astype(np.dtype(dtype))

def copy(x):
    return np.array(x, copy = True)

def shape(x):
    return tuple(int(d) for d in np.shape(x))

def dtype(x):
    return np.asarray(x).dtype.name

def ndim(x):
    return int(np.ndim(x))

def size(x):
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
    """ read an .npz archive into a dict of str -> array. never unpickles; object arrays raise ValueError """
    try:
        with np.load(path, allow_pickle = False) as archive:
            if not hasattr(archive, 'files'):
                raise ValueError('not an .npz archive')
            return {key: archive[key] for key in archive.files}
    except FileNotFoundError:
        raise
    except (ValueError, OSError, EOFError, KeyError, _zipfile.BadZipFile) as error:
        raise ValueError('load_arrays: {!r} is not a readable .npz archive of numeric or string arrays ({})'.format(str(path), error))


#-----------------------------------------------------------------------------#
#                 IM2COL AND COL2IM USING KERNEL OFFSET SLICES                #
#-----------------------------------------------------------------------------#

def _pad_inputs(x, padding):
    """ zero pad the height and width of a (N, C, H, W) input. returns the input itself when there is no padding """
    (pad_top, pad_bottom), (pad_left, pad_right) = padding
    if pad_top == pad_bottom == pad_left == pad_right == 0:
        return x

    N, C, H, W = x.shape
    x_padded   = np.zeros((N, C, H + pad_top + pad_bottom, W + pad_left + pad_right), dtype = x.dtype)
    x_padded[:, :, pad_top:pad_top + H, pad_left:pad_left + W] = x

    return x_padded

def im2col(x, field_height, field_width, padding = ((0, 0), (0, 0)), strides = (1, 1)):

    """
    **im2col using one slice copy per kernel offset**

    Copies the  input into columns  with  field_height * field_width  contiguous
    slice copies  instead of fancy indexing. The rows are ordered  (channel, row
    offset, column offset) which is the same order as reference.im2col_indices so
    that the reshaped weights can be used unchanged. The columns are ordered
    (sample, output row, output column) while im2col_indices orders them (output
    row, output column, sample).

    Args:
        x       (numpy.array): inputs of shape (N, C, H, W)
        padding (tuple): ((pad_top, pad_bottom), (pad_left, pad_right))
        strides (tuple): (stride_height, stride_width)

    Returns:
        numpy.array: columns of shape (C * field_height * field_width, N * out_height * out_width)
    """

    N, C, H, W                  = x.shape
    (pad_top, _), (pad_left, _) = padding
    stride_height, stride_width = strides
    out_height, out_width       = get_window_dims(H, W, field_height, field_width, padding, strides)

    # channels first so that every slice copy below is over contiguous memory
    x_padded = np.zeros((C, N, H + int(_py.sum(padding[0])), W + int(_py.sum(padding[1]))), dtype = x.dtype)
    x_padded[:, :, pad_top:pad_top + H, pad_left:pad_left + W] = x.transpose(1, 0, 2, 3)

    cols = np.empty((C, field_height, field_width, N, out_height, out_width), dtype = x.dtype)
    for i in range(field_height):
        for j in range(field_width):
            cols[:, i, j] = x_padded[:,
                                     :,
                                     i:i + stride_height * out_height:stride_height,
                                     j:j + stride_width  * out_width:stride_width]

    return cols.reshape(C * field_height * field_width, N * out_height * out_width)

def col2im(cols, x_shape, field_height, field_width, padding = ((0, 0), (0, 0)), strides = (1, 1)):

    """
    **col2im using one slice add per kernel offset**

    The inverse of im2col: adds  every column  back into  the position  it  was
    copied from, with field_height * field_width slice adds.

    Args:
        cols    (numpy.array): columns of shape (C * field_height * field_width, N * out_height * out_width)
        x_shape (tuple): the (N, C, H, W) shape of the inputs given to im2col

    Returns:
        numpy.array: array of shape (N, C, H, W)
    """

    N, C, H, W                  = x_shape
    (pad_top, _), (pad_left, _) = padding
    stride_height, stride_width = strides
    out_height, out_width       = get_window_dims(H, W, field_height, field_width, padding, strides)

    cols     = cols.reshape(C, field_height, field_width, N, out_height, out_width)
    x_padded = np.zeros((C, N, H + int(_py.sum(padding[0])), W + int(_py.sum(padding[1]))), dtype = cols.dtype)

    for i in range(field_height):
        for j in range(field_width):
            x_padded[:,
                     :,
                     i:i + stride_height * out_height:stride_height,
                     j:j + stride_width  * out_width:stride_width] += cols[:, i, j]

    return np.ascontiguousarray(x_padded[:, :, pad_top:pad_top + H, pad_left:pad_left + W].transpose(1, 0, 2, 3))


#-----------------------------------------------------------------------------#
#                              CONVOLUTION                                    #
#-----------------------------------------------------------------------------#

def conv2d_forward(x, weights, bias, strides, padding):
    """
    2D convolution of (N, C, H, W) inputs with (F, C, kh, kw) weights and (F, 1) bias

    Returns:
        tuple: the (N, F, H_out, W_out) output and an opaque cache for conv2d_backward
    """

    input_num, _, input_height, input_width = x.shape
    filter_num, _, kernel_height, kernel_width = weights.shape

    pad = get_pad(padding, input_height, input_width, strides[0], strides[1], kernel_height, kernel_width)
    pad_height, pad_width = pad

    # confirm dimensions
    assert (input_height + _py.sum(pad_height) - kernel_height) % strides[0] == 0, 'height does not work'
    assert (input_width  + _py.sum(pad_width)  - kernel_width)  % strides[1] == 0, 'width does not work'

    output_height, output_width = get_window_dims(input_height, input_width, kernel_height, kernel_width, pad, strides)

    # columns: (input_depth * kernel_height * kernel_width, input_num * output_height * output_width)
    input_col  = im2col(x, kernel_height, kernel_width, padding = pad, strides = strides)
    weight_col = weights.reshape(filter_num, -1).copy()  # own copy: later in-place weight updates must not change the cache

    output = weight_col @ input_col + bias
    output = output.reshape(filter_num, input_num, output_height, output_width)

    cache = (x.shape, weights.shape, input_col, weight_col, pad, strides)

    return np.ascontiguousarray(output.transpose(1, 0, 2, 3)), cache

def conv2d_backward(grad, cache):
    """ gradients (dx, dweights, dbias) of conv2d_forward given the gradient of its output and its cache """

    x_shape, weights_shape, input_col, weight_col, pad, strides = cache
    filter_num                                                  = weights_shape[0]

    doutput_reshaped = grad.transpose(1, 0, 2, 3).reshape(filter_num, -1)

    dbias    = np.sum(grad, axis = (0, 2, 3)).reshape(filter_num, 1)
    dweights = (doutput_reshaped @ input_col.T).reshape(weights_shape)

    dinput_col = weight_col.T @ doutput_reshaped
    dx         = col2im(dinput_col, x_shape, weights_shape[2], weights_shape[3], padding = pad, strides = strides)

    return dx, dweights, dbias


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
    return np.ascontiguousarray(d_inputs_padded[:, :, pad_top:pad_top + x_shape[2], pad_left:pad_left + x_shape[3]])

def max_pool2d_forward(x, pool_size, strides, padding):
    """ max pooling of (N, C, H, W) inputs. returns the output and an opaque cache for max_pool2d_backward """
    pad, x_padded, out_height, out_width = _pool_setup(x, pool_size, strides, padding)

    output = None
    for rows, cols in _window_slices(pool_size, strides, out_height, out_width):
        window_elems = x_padded[:, :, rows, cols]
        if output is None:
            output = window_elems.copy()
        else:
            np.maximum(output, window_elems, out = output)

    # the cache keeps its own copies of the output, and of the input when no padding made a fresh array
    x_cached = x_padded.copy() if x_padded is x else x_padded

    return output, (x.shape, x_cached, output.copy(), pad, pool_size, strides)

def max_pool2d_backward(grad, cache):
    """ the gradient of each window goes to its first maximum, in row then column order """
    x_shape, x_padded, output, pad, pool_size, strides = cache

    d_inputs_padded = np.zeros_like(x_padded)
    routed          = np.zeros(grad.shape, dtype = bool)
    for rows, cols in _window_slices(pool_size, strides, grad.shape[2], grad.shape[3]):
        is_max  = x_padded[:, :, rows, cols] == output
        is_max &= ~routed
        routed |= is_max

        d_inputs_padded[:, :, rows, cols] += is_max * grad

    return _unpad(d_inputs_padded, pad, x_shape)

def avg_pool2d_forward(x, pool_size, strides, padding):
    """ average pooling of (N, C, H, W) inputs. returns the output and an opaque cache for avg_pool2d_backward """
    pad, x_padded, out_height, out_width = _pool_setup(x, pool_size, strides, padding)

    output = None
    for rows, cols in _window_slices(pool_size, strides, out_height, out_width):
        window_elems = x_padded[:, :, rows, cols]
        if output is None:
            output = window_elems.copy()
        else:
            output += window_elems

    output /= (pool_size[0] * pool_size[1])

    return output, (x.shape, x_padded.shape, pad, pool_size, strides)

def avg_pool2d_backward(grad, cache):
    x_shape, padded_shape, pad, pool_size, strides = cache

    grad_share      = grad / (pool_size[0] * pool_size[1])
    d_inputs_padded = np.zeros(padded_shape, dtype = grad.dtype)
    for rows, cols in _window_slices(pool_size, strides, grad.shape[2], grad.shape[3]):
        d_inputs_padded[:, :, rows, cols] += grad_share

    return _unpad(d_inputs_padded, pad, x_shape)


#-----------------------------------------------------------------------------#
#                                EMBEDDING                                    #
#-----------------------------------------------------------------------------#

def embedding_lookup(weights, indices):
    """ rows of weights (num_embeddings, D) for an integer index array of any shape: indices.shape + (D,) """
    return np.ascontiguousarray(weights[indices])

def embedding_backward(grad, indices, num_embeddings):
    """ gradient of the weights: a row used several times receives the sum of its gradient rows """
    grad_rows = grad.reshape(-1, grad.shape[-1])
    flat      = indices.reshape(-1)
    dweights  = np.zeros((num_embeddings, grad_rows.shape[1]), dtype = grad.dtype)

    if flat.size == 0:
        return dweights

    # sort the rows by index, sum each run of equal indices, and write one row per index used
    order      = np.argsort(flat, kind = 'stable')
    sorted_ids = flat[order]
    run_starts = np.flatnonzero(np.concatenate(([True], sorted_ids[1:] != sorted_ids[:-1])))

    dweights[sorted_ids[run_starts]] = np.add.reduceat(grad_rows[order], run_starts, axis = 0)

    return dweights
