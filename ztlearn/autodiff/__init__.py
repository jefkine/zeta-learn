# -*- coding: utf-8 -*-

"""
Reverse-mode automatic differentiation written against the backend.

``Variable`` wraps a backend array, ``record`` opens a tape on which the backend
functions record their vector-Jacobian products (the 'auto' differentiation mode),
``backward`` runs the tape and ``gradient`` wraps both for a scalar function.
"""

from .variable import Variable
from .tape     import record
from .tape     import backward
from .tape     import gradient

__all__ = ['Variable', 'record', 'backward', 'gradient']
