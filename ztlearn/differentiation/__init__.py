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
        (its ``auto_engine`` function, reached with ``B.get_auto_engine``), otherwise TapeEngine """

    if B.get_differentiation() != 'auto':
        return ManualEngine()

    supplied = B.get_auto_engine()
    if supplied is not None:
        return supplied()

    return TapeEngine()
