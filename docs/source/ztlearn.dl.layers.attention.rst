ztlearn.dl.layers.attention package
===================================

The package holds the self-attention layers ``Attention`` (one head) and ``MultiHeadAttention``.
Both take an input of shape ``(batch, time, features)`` and let every position build its output
from a weighted mix of all positions, with weights it computes itself. Three ``Dense`` sublayers
project the input into *queries*, *keys* and *values* (``MultiHeadAttention`` has a fourth, ``output``,
that mixes the heads): a query says what a position looks for, a key says what a position offers, and
the value is what is passed on. The scores ``Q K^T / sqrt(d)`` go through a softmax, and the weights
multiply the values.

With ``causal = True`` a position may attend only to itself and to earlier positions: the scores of
the later positions are left out of the softmax, so their weights are exactly 0 and the output at a
position does not depend on the input after it. This is the mask of a language model. After a forward
pass ``attention_weights`` holds the weights, as a plain array, for inspection.

``MultiHeadAttention(num_heads, causal = False, rotary = False)`` takes a third argument. With ``rotary = True`` the
query and key of every head are rotated by position before the scores are computed (rotary position embedding, RoFormer:
Jianlin Su et al., 2021, arXiv 2104.09864): feature pair ``(2i, 2i + 1)`` at position ``t`` is turned by the angle
``t * 10000^(-2i / d)``. The value is not rotated and no parameter is added. The score between two positions then depends
on their distance only. The head size must be even.

Submodules
----------

ztlearn.dl.layers.attention.attention module
--------------------------------------------

.. automodule:: ztlearn.dl.layers.attention.attention
    :members:
    :undoc-members:
    :show-inheritance:

ztlearn.dl.layers.attention.multihead module
--------------------------------------------

.. automodule:: ztlearn.dl.layers.attention.multihead
    :members:
    :undoc-members:
    :show-inheritance:

ztlearn.dl.layers.attention.functions module
--------------------------------------------

.. automodule:: ztlearn.dl.layers.attention.functions
    :members:
    :undoc-members:
    :show-inheritance:

Module contents
---------------

.. automodule:: ztlearn.dl.layers.attention
    :members:
    :undoc-members:
    :show-inheritance:
