# -*- coding: utf-8 -*-

"""
Differentiation engines.

An engine gets the gradients of a model's trainable parameters for one batch:
``engine.gradients(model, objective, batch_data, batch_label)`` returns ``(loss, acc)``
and ``engine.release(model)`` drops whatever the engine left in the model.
``get_engine`` chooses the engine from the differentiation mode.
"""

from ztlearn import backend as B

from .manual import ManualEngine
from .tape   import TapeEngine

__all__ = ['get_engine', 'ManualEngine', 'TapeEngine']


def get_engine():
    """ ManualEngine in 'manual' mode. in 'auto' mode the engine of the active backend when it supplies one
        (a function ``auto_engine`` in the backend module), otherwise TapeEngine """

    if B.get_differentiation() != 'auto':
        return ManualEngine()

    supplied = getattr(B._active_module, 'auto_engine', None)
    if supplied is not None:
        return supplied()

    return TapeEngine()
