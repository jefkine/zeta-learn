# -*- coding: utf-8 -*-

"""
Array backend selection.

Library code imports the package as ``from ztlearn import backend as B`` and calls
``B.<function>`` at call time. Attribute access on the package resolves to the
active backend, which is chosen by the ``ZTLEARN_BACKEND`` environment variable
at import (unset or empty means 'numpy') and can be changed with ``set_backend``.

The differentiation mode is 'manual' (default) or 'auto'. It is chosen by the
``ZTLEARN_DIFF`` environment variable at import and can be changed with
``set_differentiation``. In 'manual' mode the attributes of this package are the
backend module's own functions. In 'auto' mode they are the dispatching functions
built by ``ztlearn.autodiff``, which record traced values and otherwise call the
backend function, unless the backend supplies its own engine (a function
``auto_engine`` in its module): then they are the backend module's own functions in
both modes. ``get_auto_engine`` gives that function, or None.
"""

import os
import importlib

from . import reference

# backend name -> module that implements it
_BACKENDS = {'numpy': 'ztlearn.backend.numpy_backend', 'torch': 'ztlearn.backend.torch_backend'}

# differentiation modes
_DIFF_MODES = ('manual', 'auto')

_active_name   = None
_active_module = None
_diff_mode     = 'manual'
_dispatching   = {}  # name -> dispatching function of the active backend, filled on use in 'auto' mode

def _load(name):
    if name not in _BACKENDS:
        raise ValueError("Unknown backend {!r}; available backends: {}".format(name, ', '.join(sorted(_BACKENDS))))
    try:
        return importlib.import_module(_BACKENDS[name])
    except ImportError as error:
        raise ImportError("The {!r} backend needs the package {!r}, which could not be imported ({})".format(name, name, error)) from error

def set_backend(name):
    """ make the named backend the active one. call before any model is built """
    global _active_name, _active_module
    module         = _load(name)
    _active_name   = name
    _active_module = module
    _dispatching.clear()

def get_backend():
    """ name of the active backend """
    return _active_name

def get_auto_engine():
    """ the ``auto_engine`` function of the active backend, or None when the backend supplies no engine of its own """
    return getattr(_active_module, 'auto_engine', None)

def set_differentiation(mode):
    """ choose the differentiation mode: 'manual' or 'auto'. call before any model is built """
    global _diff_mode
    if not isinstance(mode, str) or mode not in _DIFF_MODES:
        raise ValueError("Unknown differentiation mode {!r}; accepted values: {}".format(mode, ', '.join(_DIFF_MODES)))
    if mode == 'auto':
        importlib.import_module('ztlearn.autodiff')
    _diff_mode = mode

def get_differentiation():
    """ the active differentiation mode, 'manual' or 'auto' """
    return _diff_mode

def _dispatching_function(name):
    function = _dispatching.get(name)
    if function is None:
        from ztlearn.autodiff import dispatch
        function = _dispatching[name] = dispatch.wrap(name, getattr(_active_module, name))
    return function

def __getattr__(name):
    if _active_module is not None and not name.startswith('_') and name in _active_module.__all__:
        if _diff_mode == 'auto' and not hasattr(_active_module, 'auto_engine'):
            return _dispatching_function(name)
        return getattr(_active_module, name)
    raise AttributeError("module {!r} has no attribute {!r}".format(__name__, name))

def __dir__():
    return sorted(set(globals()) | set(_active_module.__all__))

set_backend(os.environ.get('ZTLEARN_BACKEND') or 'numpy')
set_differentiation(os.environ.get('ZTLEARN_DIFF') or 'manual')
