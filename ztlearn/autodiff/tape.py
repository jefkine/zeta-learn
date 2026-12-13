# -*- coding: utf-8 -*-

import contextlib

from ztlearn import backend as B

from .variable import Variable


class Record(object):

    """ one tape: the Variables made while it was open, in order, and the Variables that stand for Parameters """

    def __init__(self):
        self.tape     = []
        self.traced   = {}     # id(Parameter) -> Variable that stood for its value inside the block
        self.open     = True
        self.released = False


class _State(object):
    open = None  # the record whose block is executing
    last = None  # the most recent record, open or closed


_state = _State()


def _release(rec):
    """ drop the history of a record: the Variables stay valid but no longer lead to their inputs """
    rec.released = True
    for variable in rec.tape:
        variable._node = None
    rec.tape   = []
    rec.traced = {}


def trace(result, flagged, vjp):
    """
    Wrap the result of a backend function in a Variable. While a record is open the Variable is put on its tape.

    Args:
        result : an array, or a tuple whose first element is the differentiable array (the rest is returned as it is)
        flagged: dict argument name -> Variable (or list of Variable and None) that the result depends on
        vjp    : vjp(grad, names) gives a dict argument name -> gradient for the names asked for
    """
    if type(result) is tuple:
        out    = Variable(result[0])
        result = (out,) + result[1:]
    else:
        out    = result = Variable(result)

    rec = _state.open
    if rec is not None:
        out._node   = (flagged, vjp, frozenset(flagged))
        out._record = rec
        rec.tape.append(out)

    return result


@contextlib.contextmanager
def record(parameters = None):
    """
    Open a record. Backend functions given a Variable record their vector-Jacobian products while it is open.

    Args:
        parameters (list): Parameter objects. Inside the block a trainable Parameter's ``value`` is a Variable so
                           that the code that reads it is traced; on leaving the block (also by an exception) it is
                           the plain array it was before.
    """
    _require_tape_backend()
    if B.get_differentiation() != 'auto':
        raise RuntimeError("autodiff.record() needs the 'auto' differentiation mode; choose it with "
                           "ztlearn.backend.set_differentiation('auto') or ZTLEARN_DIFF=auto")
    if _state.open is not None:
        raise RuntimeError('a record is already open; records do not nest')

    if _state.last is not None:
        _release(_state.last)

    rec         = Record()
    _state.open = _state.last = rec
    saved       = []

    try:
        for p in (parameters or []):
            if p.trainable and id(p) not in rec.traced:
                saved.append((p, p.value))
                rec.traced[id(p)] = p.value = Variable(p.value)
        yield rec
    except BaseException:
        _release(rec)
        raise
    finally:
        for p, value in saved:
            p.value = value
        rec.open    = False
        _state.open = None


def _require_tape_backend():
    """ the tape works on the backends that do not supply an engine of their own """
    if B.get_auto_engine() is not None:
        raise RuntimeError("the tape is not used with this backend: it supplies its own engine for the 'auto' "
                           "differentiation mode")

def _accumulate(grads, variable, grad):
    key        = id(variable)
    grads[key] = grad if key not in grads else B.add(grads[key], grad)

def _plain_gradient(grad, value):
    """ a fresh plain array with the dtype of value """
    grad = B.asarray(grad)
    return B.copy(grad) if B.dtype(grad) == B.dtype(value) else B.astype(grad, B.dtype(value))

def backward(output, targets):
    """
    Set ``grad`` of every target to the gradient of ``output`` and release the record.

    Args:
        output  (Variable): produced in the most recent record, holding exactly one element
        targets (list)    : Variable and/or Parameter objects. A Parameter that is not trainable is left as it is.
                            A target that ``output`` does not depend on gets zeros.
    """
    rec = _state.last

    if not isinstance(output, Variable) or output._record is None or output._record is not rec:
        raise ValueError('backward needs an output Variable that was produced in the most recent record')
    if B.size(output.value) != 1:
        raise ValueError('backward needs an output with exactly one element, got shape {}'.format(output.shape))
    if rec.released:
        raise RuntimeError('this record was already released by a backward call')
    if rec.open:
        raise RuntimeError('backward cannot run inside the record block; leave the block first')

    wanted = []  # (target, the Variable to read its gradient from, the array that gives dtype and shape)
    for target in targets:
        if isinstance(target, Variable):
            wanted.append((target, target, target.value))
        elif hasattr(target, 'trainable') and hasattr(target, 'value'):
            if target.trainable:
                wanted.append((target, rec.traced.get(id(target)), target.value))
        else:
            raise TypeError('backward targets must be Variable or Parameter objects, got {!r}'.format(type(target)))

    keep  = {id(variable) for _, variable, _ in wanted if variable is not None}
    grads = {id(output): B.ones_like(output.value)}

    try:
        for variable in reversed(rec.tape):
            grad = grads.get(id(variable))
            if grad is None or variable._node is None:
                continue
            if id(variable) not in keep:
                del grads[id(variable)]

            flagged, vjp, names = variable._node
            results             = vjp(grad, names)

            for name, argument in flagged.items():
                result = results.get(name)
                if result is None:
                    continue
                if isinstance(argument, list):
                    for item, item_grad in zip(argument, result):
                        if item is not None:
                            _accumulate(grads, item, item_grad)
                else:
                    _accumulate(grads, argument, result)

        for target, variable, value in wanted:
            grad        = grads.get(id(variable)) if variable is not None else None
            target.grad = B.zeros_like(value) if grad is None else _plain_gradient(grad, value)
    finally:
        _release(rec)

def gradient(fn):
    """
    The gradient of a scalar-valued function.

    Returns a function that, called with plain arrays, returns the gradient of ``fn`` with respect to each of them:
    one array for one argument, a tuple of arrays for several. ``fn`` must return a one-element result.
    """
    _require_tape_backend()

    def gradient_function(*arrays):
        variables = [Variable(array) for array in arrays]
        with record() as rec:
            result = fn(*variables)

        if not isinstance(result, Variable):
            _release(rec)
            if B.size(result) != 1:
                raise ValueError('fn must return a one-element result, got shape {}'.format(B.shape(result)))
            grads = [B.zeros_like(v.value) for v in variables]
        else:
            if B.size(result.value) != 1:
                _release(rec)
                raise ValueError('fn must return a one-element result, got shape {}'.format(result.shape))
            backward(result, variables)
            grads = [v.grad for v in variables]

        return grads[0] if len(grads) == 1 else tuple(grads)

    return gradient_function
