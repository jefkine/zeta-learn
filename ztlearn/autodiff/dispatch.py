# -*- coding: utf-8 -*-

"""
The functions that ``ztlearn.backend`` hands out in 'auto' mode. Each calls the backend function directly when no
argument is a Variable; otherwise it looks the function up in ``rules`` and records its vector-Jacobian product.
"""

import functools
import inspect

from .variable import Variable
from .tape     import trace
from .rules    import RULES, INFO, INPLACE, index_gradient


def _has_variable(args, kwargs):
    for argument in args:
        if isinstance(argument, Variable):
            return True
        if type(argument) in (list, tuple) and any(isinstance(item, Variable) for item in argument):
            return True

    for argument in kwargs.values():
        if isinstance(argument, Variable):
            return True
        if type(argument) in (list, tuple) and any(isinstance(item, Variable) for item in argument):
            return True

    return False

def _plain(argument):
    """ an argument with every Variable replaced by its value """
    if isinstance(argument, Variable):
        return argument.value
    if type(argument) in (list, tuple) and any(isinstance(item, Variable) for item in argument):
        return type(argument)(item.value if isinstance(item, Variable) else item for item in argument)
    return argument

def _flag(argument):
    """ the Variable of an argument, a list of Variable and None for a list of arguments, None when there is none """
    if isinstance(argument, Variable):
        return argument
    if type(argument) in (list, tuple) and any(isinstance(item, Variable) for item in argument):
        return [item if isinstance(item, Variable) else None for item in argument]
    return None


def wrap(name, raw):
    """ the function handed out for ``name`` in 'auto' mode; ``raw`` is the backend's own function """

    if name in INFO:
        @functools.wraps(raw)
        def information(*args, **kwargs):
            return raw(*[_plain(a) for a in args], **{k: _plain(v) for k, v in kwargs.items()})
        return information

    if name in INPLACE:
        @functools.wraps(raw)
        def in_place(*args, **kwargs):
            if _has_variable(args, kwargs):
                raise TypeError("backend function {!r} writes into its argument and cannot be given a traced Variable".format(name))
            return raw(*args, **kwargs)
        return in_place

    rule = RULES.get(name)

    if rule is None:
        @functools.wraps(raw)
        def unsupported(*args, **kwargs):
            if _has_variable(args, kwargs):
                raise NotImplementedError("backend function {!r} has no gradient rule and cannot be given a traced Variable".format(name))
            return raw(*args, **kwargs)
        return unsupported

    signature = inspect.signature(raw)

    @functools.wraps(raw)
    def traced(*args, **kwargs):
        if not _has_variable(args, kwargs):
            return raw(*args, **kwargs)

        bound = signature.bind(*args, **kwargs)
        bound.apply_defaults()

        values  = {}
        flagged = {}
        for key, argument in bound.arguments.items():
            variable = _flag(argument)
            if variable is not None:
                if key not in rule.diff and key not in rule.const:
                    raise NotImplementedError("backend function {!r} has no gradient rule for its argument {!r}".format(name, key))
                if key in rule.diff:
                    flagged[key] = variable
            values[key] = _plain(argument)

        result, vjp = rule.fn(values)

        return trace(result, flagged, vjp)

    return traced

def getitem(variable, index):
    """ ``variable[index]``: a Variable of the indexed value """
    value = variable.value

    def vjp(grad, names):
        return {'x': index_gradient(value, index, grad)}

    return trace(value[index], {'x': variable}, vjp)
