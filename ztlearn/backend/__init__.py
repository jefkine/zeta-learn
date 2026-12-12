# -*- coding: utf-8 -*-

"""
Array backend selection.

Library code imports the package as ``from ztlearn import backend as B`` and calls
``B.<function>`` at call time. Attribute access on the package resolves to the
active backend, which is chosen by the ``ZTLEARN_BACKEND`` environment variable
at import (unset or empty means 'numpy') and can be changed with ``set_backend``.
"""

import os
import importlib

from . import reference

# backend name -> module that implements it
_BACKENDS = {'numpy': 'ztlearn.backend.numpy_backend'}

_active_name   = None
_active_module = None

def _load(name):
    if name not in _BACKENDS:
        raise ValueError("Unknown backend {!r}; available backends: {}".format(name, ', '.join(sorted(_BACKENDS))))
    return importlib.import_module(_BACKENDS[name])

def set_backend(name):
    """ make the named backend the active one. call before any model is built """
    global _active_name, _active_module
    module         = _load(name)
    _active_name   = name
    _active_module = module

def get_backend():
    """ name of the active backend """
    return _active_name

def __getattr__(name):
    if _active_module is not None and not name.startswith('_') and name in _active_module.__all__:
        return getattr(_active_module, name)
    raise AttributeError("module {!r} has no attribute {!r}".format(__name__, name))

def __dir__():
    return sorted(set(globals()) | set(_active_module.__all__))

set_backend(os.environ.get('ZTLEARN_BACKEND') or 'numpy')
