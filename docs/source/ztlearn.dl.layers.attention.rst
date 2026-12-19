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

``MultiHeadAttention.forward(inputs, training = False, mask = None)`` takes an optional key mask ``mask`` of shape ``(batch, T)``
(non-zero: a real position, 0: padding). A key position with mask 0 gets the weight exactly 0 for every query, together with the
causal mask when ``causal = True``; the rows of ``attention_weights`` still sum to 1, and the output at a real position does not
depend on the input at a padded one. Every row needs one real position (``ValueError`` otherwise), only the keys are masked (the
query rows of padded positions are computed and ignored by the caller), and a ``mask`` given while the cache is on raises
``RuntimeError``. With ``mask = None`` nothing changes.

``MultiHeadAttention`` also has an incremental mode for generating text (inference only). ``start_cache()`` turns it on
with no position seen; ``cached_length`` is then the number of positions seen (``None`` when the mode is off) and
``stop_cache()`` turns it off. While it is on, each ``forward`` takes only the new positions: it appends their keys and
values (per head, as plain arrays) to the cached ones, and the queries of the new positions attend over every cached
position (a causal layer lets position ``L + i`` see ``0 .. L + i``), so the work for a step no longer repeats the
earlier positions. With ``rotary`` the new positions are rotated by their own angles. ``attention_weights`` is then
``(N, h, t, L + t)``, the batch size must stay the same, and ``backward`` raises ``RuntimeError`` while the mode is on.
The single-head ``Attention`` has no such mode.

``CrossAttention(num_heads)`` is the first two-input layer. It takes the pair ``[x, context]``, ``x`` of shape
``(batch, T, D)`` and ``context`` of shape ``(batch, S, C)`` (for example the output of an encoder, of another length and
feature size), and returns ``(batch, T, D)``. The queries come from ``x`` and the keys and values from ``context``, so every
position of ``x`` attends over all ``S`` positions of the context (no mask)::

    Q = query(x),  K = key(context),  V = value(context)
    A = softmax(Q K^T / sqrt(d)),  y = output(join(A V))

The sublayers are four ``Dense(D)``: ``query``, ``key``, ``value`` and ``output``; ``key`` and ``value`` map ``C`` to ``D``.
``build`` takes the pair of shapes ``[(T, D), (S, C)]``. ``attention_weights`` has shape ``(batch, num_heads, T, S)``. Its
hand-written ``backward`` returns the two gradients as the list ``[grad_x, grad_context]``. A two-input layer is used from the
``forward`` of a composite layer, or directly: ``Sequential``, ``Stack`` and ``Residual`` chain one array and do not take such a
layer (adding it fails at build with a ``ValueError``). It has no incremental cache mode. ``forward([x, context], training = False,
context_mask = None)`` takes an optional ``context_mask`` of shape ``(batch, S)`` (non-zero: real): the context positions with
mask 0 get the weight exactly 0, and every row needs one real position.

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

ztlearn.dl.layers.attention.cross module
----------------------------------------

.. automodule:: ztlearn.dl.layers.attention.cross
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
