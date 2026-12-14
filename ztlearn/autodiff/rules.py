# -*- coding: utf-8 -*-

"""
The vector-Jacobian products of the backend functions: one entry in ``RULES`` per function.

A rule is ``fn(v)`` where ``v`` is a dict from argument name to the plain value of the argument. It returns
``(result, vjp)``: the result of the backend function and ``vjp(grad, names)``, which returns a dict from argument
name to the gradient for the names asked for. The argument names are those of the backend function. ``diff`` lists
the arguments that are differentiated, ``const`` those that are used as plain values (a condition, an index). A
traced value given for any other argument raises NotImplementedError.
"""

import collections

from ztlearn import backend as B

Rule = collections.namedtuple('Rule', 'fn diff const')

RULES = {}

# functions whose result does not depend on the values of their array arguments in a differentiable way
INFO = frozenset(['shape', 'dtype', 'ndim', 'size', 'argmax', 'argmin', 'any', 'all', 'count_nonzero', 'nonzero', 'sign',
                  'zeros_like', 'ones_like', 'to_numpy', 'tolist', 'array_str', 'detach', 'argsort'])

# functions that write into one of their arguments
INPLACE = frozenset(['iadd', 'isub', 'imul', 'idiv', 'iaddscaled', 'add_into', 'subtract_into', 'multiply_into',
                     'divide_into', 'square_into', 'sqrt_into', 'abs_into', 'maximum_into'])


#-----------------------------------------------------------------------------#
#                                 HELPERS                                     #
#-----------------------------------------------------------------------------#

def _register(name, diff, const = ()):
    def add(fn):
        RULES[name] = Rule(fn, tuple(diff), tuple(const))
        return fn
    return add

def unbroadcast(grad, shape):
    """ sum grad over the axes that broadcasting added to an argument of the given shape """
    grad_shape = B.shape(grad)
    if grad_shape == shape:
        return grad

    extra = len(grad_shape) - len(shape)
    if extra > 0:
        grad = B.sum(grad, axis = tuple(range(extra)))

    axes = tuple(i for i, n in enumerate(shape) if n == 1 and B.shape(grad)[i] != 1)
    if axes:
        grad = B.sum(grad, axis = axes, keepdims = True)

    return grad

def _like(mask, grad):
    """ a boolean mask as an array of the dtype of grad """
    return B.astype(mask, B.dtype(grad))

def _is_float(dtype):
    return B.dtype(B.zeros((), dtype = dtype)).startswith('float')

def _axes(axis, ndim):
    """ the axes of a reduction as a tuple of non-negative ints """
    if ndim == 0:
        return ()
    if axis is None:
        return tuple(range(ndim))
    if isinstance(axis, int):
        return (axis % ndim,)
    return tuple(a % ndim for a in axis)

def _kept_shape(shape, axes):
    """ the shape of a reduction result with the reduced axes kept as ones """
    return tuple(1 if i in axes else n for i, n in enumerate(shape))

def _expand(grad, shape, axes):
    """ the gradient of a reduction result, broadcast back to the shape of the reduced array """
    grad = B.reshape(grad, _kept_shape(shape, axes))
    return B.add(B.zeros(shape, dtype = B.dtype(grad)), grad)

def _count(shape, axes):
    n = 1
    for i in axes:
        n *= shape[i]
    return n

def _swap_last_two(x):
    perm       = list(range(B.ndim(x)))
    perm[-1], perm[-2] = perm[-2], perm[-1]
    return B.transpose(x, tuple(perm))

def _inverse(permutation):
    inverse = [0] * len(permutation)
    for position, axis in enumerate(permutation):
        inverse[axis] = position
    return tuple(inverse)

def _slices(axis, start, stop):
    return (slice(None),) * axis + (slice(start, stop),)


#-----------------------------------------------------------------------------#
#                           ELEMENTWISE, TWO ARGUMENTS                        #
#-----------------------------------------------------------------------------#

def _binary(name, grad_x1, grad_x2):
    """ register a function of (x1, x2) with grad_x1(g, x1, x2, out) and grad_x2(g, x1, x2, out) """
    def fn(v):
        x1, x2 = v['x1'], v['x2']
        out    = getattr(B, name)(x1, x2)

        def vjp(grad, names):
            grads = {}
            if 'x1' in names:
                grads['x1'] = unbroadcast(grad_x1(grad, x1, x2, out), B.shape(x1))
            if 'x2' in names:
                grads['x2'] = unbroadcast(grad_x2(grad, x1, x2, out), B.shape(x2))
            return grads

        return out, vjp

    RULES[name] = Rule(fn, ('x1', 'x2'), ())

def _negative(x):
    return B.multiply(x, -1.0)

def _prefer(a, b, grad):
    """ 1 where a > b, 0.5 at a tie, 0 elsewhere (a valid subgradient of maximum), as the dtype of grad """
    return B.add(_like(a > b, grad), B.multiply(_like(a == b, grad), 0.5))

def _power_grad_x2(grad, x1, x2, out):
    safe_base = B.where(x1 > 0, x1, 1.0)
    return B.multiply(B.multiply(grad, out), B.log(safe_base))

_binary('add',        lambda g, x1, x2, out: g,
                      lambda g, x1, x2, out: g)
_binary('subtract',   lambda g, x1, x2, out: g,
                      lambda g, x1, x2, out: _negative(g))
_binary('multiply',   lambda g, x1, x2, out: B.multiply(g, x2),
                      lambda g, x1, x2, out: B.multiply(g, x1))
_binary('divide',     lambda g, x1, x2, out: B.divide(g, x2),
                      lambda g, x1, x2, out: _negative(B.divide(B.multiply(g, out), x2)))
_binary('maximum',    lambda g, x1, x2, out: B.multiply(g, _prefer(x1, x2, g)),
                      lambda g, x1, x2, out: B.multiply(g, _prefer(x2, x1, g)))
_binary('minimum',    lambda g, x1, x2, out: B.multiply(g, _prefer(x2, x1, g)),
                      lambda g, x1, x2, out: B.multiply(g, _prefer(x1, x2, g)))
_binary('power',      lambda g, x1, x2, out: B.multiply(g, B.multiply(x2, B.power(x1, B.subtract(x2, 1)))),
                      _power_grad_x2)
_binary('logaddexp',  lambda g, x1, x2, out: B.multiply(g, B.exp(B.subtract(x1, out))),
                      lambda g, x1, x2, out: B.multiply(g, B.exp(B.subtract(x2, out))))


#-----------------------------------------------------------------------------#
#                           ELEMENTWISE, ONE ARGUMENT                         #
#-----------------------------------------------------------------------------#

def _unary(name, grad_x):
    """ register a function of (x) with grad_x(g, x, out) """
    def fn(v):
        x   = v['x']
        out = getattr(B, name)(x)
        return out, lambda grad, names: {'x': grad_x(grad, x, out)}

    RULES[name] = Rule(fn, ('x',), ())

_unary('exp',        lambda g, x, out: B.multiply(g, out))
_unary('log',        lambda g, x, out: B.divide(g, x))
_unary('sqrt',       lambda g, x, out: B.divide(g, B.multiply(out, 2.0)))
_unary('square',     lambda g, x, out: B.multiply(g, B.multiply(x, 2.0)))
_unary('abs',        lambda g, x, out: B.multiply(g, B.sign(x)))
_unary('tanh',       lambda g, x, out: B.multiply(g, B.subtract(1.0, B.multiply(out, out))))
_unary('reciprocal', lambda g, x, out: _negative(B.multiply(g, B.multiply(out, out))))
_unary('expm1',      lambda g, x, out: B.multiply(g, B.add(out, 1.0)))
_unary('sin',        lambda g, x, out: B.multiply(g, B.cos(x)))
_unary('cos',        lambda g, x, out: _negative(B.multiply(g, B.sin(x))))
_unary('erf',        lambda g, x, out: B.multiply(g, B.multiply(B.exp(_negative(B.square(x))), 1.1283791670955126)))

@_register('clip', ('x',))
def _clip(v):
    x, low, high = v['x'], v['min'], v['max']
    out          = B.clip(x, low, high)

    def vjp(grad, names):
        keep = None
        if low is not None:
            keep = x >= low
        if high is not None:
            keep = (x <= high) if keep is None else (keep & (x <= high))
        return {'x': grad if keep is None else B.where(keep, grad, 0.0)}

    return out, vjp

@_register('where', ('x1', 'x2'), ('condition',))
def _where(v):
    condition, x1, x2 = v['condition'], v['x1'], v['x2']
    out               = B.where(condition, x1, x2)

    def vjp(grad, names):
        return {'x1': unbroadcast(B.where(condition, grad, 0.0), B.shape(x1)),
                'x2': unbroadcast(B.where(condition, 0.0, grad), B.shape(x2))}

    return out, vjp


#-----------------------------------------------------------------------------#
#                                REDUCTIONS                                   #
#-----------------------------------------------------------------------------#

def _reduction(name, grad_x):
    """ register a reduction of (x, axis, keepdims) with grad_x(g_expanded, x, out, axes, n) """
    def fn(v):
        x, axis, keepdims = v['x'], v['axis'], v['keepdims']
        out               = getattr(B, name)(x, axis = axis, keepdims = keepdims)
        shape             = B.shape(x)
        axes              = _axes(axis, len(shape))

        def vjp(grad, names):
            return {'x': grad_x(_expand(grad, shape, axes), x, out, axes, _count(shape, axes))}

        return out, vjp

    RULES[name] = Rule(fn, ('x',), ())

def _centered(x, axes):
    return B.subtract(x, B.mean(x, axis = axes, keepdims = True))

def _std_grad(g, x, out, axes, n):
    expanded_out = _expand(out, B.shape(x), axes)
    safe_out     = B.where(expanded_out == 0, 1.0, expanded_out)
    return B.divide(B.multiply(g, _centered(x, axes)), B.multiply(safe_out, float(n)))

def _extreme_grad(g, x, out, axes, n):
    mask  = _like(x == B.reshape(out, _kept_shape(B.shape(x), axes)), g)
    count = B.sum(mask, axis = axes, keepdims = True)
    return B.divide(B.multiply(g, mask), count)

_reduction('sum',  lambda g, x, out, axes, n: g)
_reduction('mean', lambda g, x, out, axes, n: B.divide(g, float(n)))
_reduction('var',  lambda g, x, out, axes, n: B.multiply(B.multiply(g, _centered(x, axes)), 2.0 / n))
_reduction('std',  _std_grad)
_reduction('max',  _extreme_grad)
_reduction('min',  _extreme_grad)


#-----------------------------------------------------------------------------#
#                              LINEAR ALGEBRA                                 #
#-----------------------------------------------------------------------------#

@_register('matmul', ('x1', 'x2'))
def _matmul(v):
    a, b   = v['x1'], v['x2']
    out    = B.matmul(a, b)
    a_dims = B.ndim(a)
    b_dims = B.ndim(b)
    shape  = B.shape(out)

    # a vector is a matrix with one row (first argument) or one column (second argument)
    if a_dims == 1 and b_dims == 1:
        full = (1, 1)
    elif a_dims == 1:
        full = shape[:-1] + (1,) + shape[-1:]
    elif b_dims == 1:
        full = shape + (1,)
    else:
        full = shape

    a2 = B.reshape(a, (1,) + B.shape(a)) if a_dims == 1 else a
    b2 = B.reshape(b, B.shape(b) + (1,)) if b_dims == 1 else b

    def vjp(grad, names):
        grad2 = B.reshape(grad, full)
        grads = {}
        if 'x1' in names:
            grads['x1'] = B.reshape(unbroadcast(B.matmul(grad2, _swap_last_two(b2)), B.shape(a2)), B.shape(a))
        if 'x2' in names:
            grads['x2'] = B.reshape(unbroadcast(B.matmul(_swap_last_two(a2), grad2), B.shape(b2)), B.shape(b))
        return grads

    return out, vjp

@_register('transpose', ('x',))
def _transpose(v):
    x, axes = v['x'], v['axes']
    out     = B.transpose(x, axes)
    inverse = None if axes is None else _inverse([a % B.ndim(x) for a in axes])
    return out, lambda grad, names: {'x': B.transpose(grad, inverse)}

def _tensordot_axes(axes, ndim1, ndim2):
    """ the contracted axes of the two arguments as two lists of non-negative ints, paired by position """
    if isinstance(axes, int):
        return list(range(ndim1 - axes, ndim1)), list(range(axes))
    first, second = axes
    first         = [first]  if isinstance(first, int)  else list(first)
    second        = [second] if isinstance(second, int) else list(second)
    return [a % ndim1 for a in first], [a % ndim2 for a in second]

@_register('tensordot', ('x1', 'x2'))
def _tensordot(v):
    x1, x2 = v['x1'], v['x2']
    out    = B.tensordot(x1, x2, axes = v['axes'])
    nd1    = B.ndim(x1)
    nd2    = B.ndim(x2)

    contracted1, contracted2 = _tensordot_axes(v['axes'], nd1, nd2)
    free1                    = [i for i in range(nd1) if i not in contracted1]
    free2                    = [i for i in range(nd2) if i not in contracted2]
    first_to_second          = dict(zip(contracted1, contracted2))
    second_to_first          = dict(zip(contracted2, contracted1))

    def vjp(grad, names):
        grads = {}
        if 'x1' in names:
            # axes of the result: the free axes of x1, then the contracted axes of x2 in ascending order
            result      = B.tensordot(grad, x2, axes = (list(range(len(free1), len(free1) + len(free2))), free2))
            grads['x1'] = B.transpose(result, _inverse(free1 + [second_to_first[k] for k in sorted(contracted2)]))
        if 'x2' in names:
            # axes of the result: the contracted axes of x1 in ascending order, then the free axes of x2
            result      = B.tensordot(x1, grad, axes = (free1, list(range(len(free1)))))
            grads['x2'] = B.transpose(result, _inverse([first_to_second[k] for k in sorted(contracted1)] + free2))
        return grads

    return out, vjp


#-----------------------------------------------------------------------------#
#                          SHAPE AND INDEXING                                 #
#-----------------------------------------------------------------------------#

def _shape_only(name, diff):
    """ register a function that rearranges its argument: the gradient is the incoming gradient in the shape of x """
    def fn(v):
        x   = v[diff]
        out = getattr(B, name)(*[v[k] for k in _SHAPE_ARGS[name]])
        return out, lambda grad, names: {diff: B.reshape(grad, B.shape(x))}

    RULES[name] = Rule(fn, (diff,), ())

_SHAPE_ARGS = {'reshape': ('x', 'shape'), 'expand_dims': ('x', 'axis'), 'squeeze': ('x', 'axis')}

for _name in _SHAPE_ARGS:
    _shape_only(_name, 'x')

@_register('concatenate', ('arrays',))
def _concatenate(v):
    arrays, axis = v['arrays'], v['axis']
    out          = B.concatenate(arrays, axis = axis)
    ax           = axis % B.ndim(out)

    def vjp(grad, names):
        pieces, start = [], 0
        for array in arrays:
            stop = start + B.shape(array)[ax]
            pieces.append(grad[_slices(ax, start, stop)])
            start = stop
        return {'arrays': pieces}

    return out, vjp

@_register('stack', ('arrays',))
def _stack(v):
    arrays, axis = v['arrays'], v['axis']
    out          = B.stack(arrays, axis = axis)
    ax           = axis % B.ndim(out)

    return out, lambda grad, names: {'arrays': [grad[(slice(None),) * ax + (i,)] for i in range(len(arrays))]}

@_register('repeat', ('x',))
def _repeat(v):
    x, repeats, axis = v['x'], v['repeats'], v['axis']
    out              = B.repeat(x, repeats, axis = axis)
    shape            = B.shape(x)

    def vjp(grad, names):
        dtype = B.dtype(grad)
        if axis is None:
            source = B.repeat(B.arange(B.size(x)), repeats)
            return {'x': B.reshape(B.index_add(B.zeros((B.size(x),), dtype = dtype), source, grad), shape)}
        ax     = axis % len(shape)
        source = B.repeat(B.arange(shape[ax]), repeats)
        return {'x': B.index_add(B.zeros(shape, dtype = dtype), (slice(None),) * ax + (source,), grad)}

    return out, vjp

def _pad_pairs(pad_width, ndim):
    """ numpy's forms of pad_width as one (before, after) pair per axis """
    if isinstance(pad_width, int):
        return [(pad_width, pad_width)] * ndim

    items = list(pad_width)
    if all(isinstance(i, int) for i in items):
        pairs = [(items[0], items[0]) if len(items) == 1 else tuple(items)]
    else:
        pairs = [(tuple(i)[0], tuple(i)[0]) if len(tuple(i)) == 1 else tuple(i) for i in items]

    return pairs * ndim if len(pairs) == 1 else pairs

@_register('pad', ('x',))
def _pad(v):
    x, pad_width, mode = v['x'], v['pad_width'], v['mode']
    if mode != 'constant':
        raise NotImplementedError("backend function 'pad' has no gradient rule for mode {!r}".format(mode))

    out   = B.pad(x, pad_width, mode = mode, constant_values = v['constant_values'])
    pairs = _pad_pairs(pad_width, B.ndim(x))
    shape = B.shape(out)

    return out, lambda grad, names: {'x': grad[tuple(slice(before, n - after) for (before, after), n in zip(pairs, shape))]}

@_register('index_update', ('x', 'values'), ('indices',))
def _index_update(v):
    x, indices, values = v['x'], v['indices'], v['values']
    out                = B.index_update(x, indices, values)

    def vjp(grad, names):
        return {'x'     : B.index_update(grad, indices, 0.0),
                'values': unbroadcast(grad[indices], B.shape(values))}

    return out, vjp

@_register('index_add', ('x', 'values'), ('indices',))
def _index_add(v):
    x, indices, values = v['x'], v['indices'], v['values']
    out                = B.index_add(x, indices, values)

    return out, lambda grad, names: {'x': grad, 'values': unbroadcast(grad[indices], B.shape(values))}

@_register('tril', ('x',), ('k',))
def _tril(v):
    x, k = v['x'], v['k']
    return B.tril(x, k), lambda grad, names: {'x': B.tril(grad, k)}

@_register('cumsum', ('x',), ('axis',))
def _cumsum(v):
    x, axis = v['x'], v['axis']
    out     = B.cumsum(x, axis = axis)

    def vjp(grad, names):
        # running sum taken from the end of the axis: reverse, accumulate, reverse
        ax      = 0 if axis is None else axis % B.ndim(x)
        reverse = B.arange(B.shape(grad)[ax] - 1, -1, -1)
        total   = B.cumsum(B.take(grad, reverse, axis = ax), axis = ax)
        return {'x': B.reshape(B.take(total, reverse, axis = ax), B.shape(x))}

    return out, vjp

@_register('take_along_axis', ('x',), ('indices', 'axis'))
def _take_along_axis(v):
    x, indices, axis = v['x'], v['indices'], v['axis']
    out              = B.take_along_axis(x, indices, axis)

    def vjp(grad, names):
        ax     = axis % B.ndim(x)
        shape  = list(B.shape(out))
        picked = B.asarray(indices)
        picked = B.add(B.where(picked < 0, B.add(picked, B.shape(x)[ax]), picked), B.zeros(tuple(shape), dtype = 'int64'))

        # an index array per axis: the picked positions along ax, a range along every other axis
        index = []
        for d, n in enumerate(shape):
            if d == ax:
                index.append(picked)
            else:
                index.append(B.reshape(B.arange(n), tuple(n if i == d else 1 for i in range(len(shape)))))

        shape[ax] = B.shape(x)[ax]
        scattered = B.index_add(B.zeros(tuple(shape), dtype = B.dtype(grad)), tuple(index), grad)
        return {'x': unbroadcast(scattered, B.shape(x))}

    return out, vjp

@_register('astype', ('x',))
def _astype(v):
    x, dtype = v['x'], v['dtype']
    if not _is_float(dtype):
        raise NotImplementedError("backend function 'astype' has no gradient rule for the non-float type {!r}".format(dtype))

    original = B.dtype(x)
    return B.astype(x, dtype), lambda grad, names: {'x': B.astype(grad, original)}

@_register('copy', ('x',))
def _copy(v):
    return B.copy(v['x']), lambda grad, names: {'x': grad}

@_register('asarray', ('obj',))
def _asarray(v):
    obj, dtype = v['obj'], v['dtype']
    original   = B.dtype(obj)
    return B.asarray(obj, dtype = dtype), lambda grad, names: {'obj': grad if dtype is None else B.astype(grad, original)}


#-----------------------------------------------------------------------------#
#                             NETWORK PRIMITIVES                              #
#-----------------------------------------------------------------------------#

@_register('conv2d_forward', ('x', 'weights', 'bias'))
def _conv2d_forward(v):
    result = B.conv2d_forward(v['x'], v['weights'], v['bias'], v['strides'], v['padding'])
    cache  = result[1]

    def vjp(grad, names):
        dx, dweights, dbias = B.conv2d_backward(grad, cache)
        return {'x': dx, 'weights': dweights, 'bias': dbias}

    return result, vjp

def _pool(name, backward_name):
    def fn(v):
        result = getattr(B, name)(v['x'], v['pool_size'], v['strides'], v['padding'])
        cache  = result[1]
        return result, lambda grad, names: {'x': getattr(B, backward_name)(grad, cache)}

    RULES[name] = Rule(fn, ('x',), ())

_pool('max_pool2d_forward', 'max_pool2d_backward')
_pool('avg_pool2d_forward', 'avg_pool2d_backward')

@_register('embedding_lookup', ('weights',), ('indices',))
def _embedding_lookup(v):
    weights, indices = v['weights'], v['indices']
    out              = B.embedding_lookup(weights, indices)

    return out, lambda grad, names: {'weights': B.embedding_backward(grad, indices, B.shape(weights)[0])}


#-----------------------------------------------------------------------------#
#                           READ INDEXING OF A VARIABLE                       #
#-----------------------------------------------------------------------------#

_BASIC_INDEX_TYPES = (int, slice, type(None), type(Ellipsis))

def index_gradient(x, index, grad):
    """ the gradient of ``x[index]``: zeros of the shape of x with grad written (basic index) or added (fancy index) at index """
    items = index if type(index) is tuple else (index,)
    zeros = B.zeros_like(x)
    if all(type(item) in _BASIC_INDEX_TYPES for item in items):
        return B.index_update(zeros, index, grad)
    return B.index_add(zeros, index, grad)
