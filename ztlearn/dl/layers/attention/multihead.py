# -*- coding: utf-8 -*-

import numbers

from ..base import Layer
from ..core import Dense
from ztlearn import backend as B
from .functions import attend, attend_backward, causal_mask
from .functions import rotary_tables, rotate_pairs, rotate_pairs_back


def padding_mask(name, mask, batch, length, dtype):
    """
    The key mask ``mask`` of shape ``(batch, length)`` (non-zero: a real position, 0: padding) as an untraced array of ones and zeros of
    the given dtype and shape ``(batch, 1, 1, length)``, ready to be multiplied with the other masks of the scores. ``name`` is the
    argument's name for the error message. ``ValueError`` when the shape is wrong or a row has no real position (the softmax would be 0/0).
    """

    mask = B.detach(B.asarray(mask))

    if B.ndim(mask) != 2 or tuple(B.shape(mask)) != (batch, length):
        raise ValueError('{} must have shape ({}, {}), got {}'.format(name, batch, length, tuple(B.shape(mask))))

    allowed = B.astype(mask != 0, dtype)

    if not bool(B.all(B.any(allowed != 0, axis = -1))):
        raise ValueError('every row of {} needs at least one non-zero entry (a real position)'.format(name))

    return B.reshape(allowed, (batch, 1, 1, length))


class MultiHeadAttention(Layer):

    """
    **Multi-Head Attention**

    Self-attention on an input of shape ``(N, T, D)`` run by ``h = num_heads`` heads side by side, each on
    its own slice of the features, with the results joined and mixed by an output projection. Four
    ``Dense(D)`` sublayers hold the weights: ``query``, ``key``, ``value`` and ``output``. The query says
    what a position looks for, the key says what a position offers, the value is what is passed on.

    Forward, with ``d = D / h`` (``h`` must divide ``D``):

    ``Q = query(x),  K = key(x),  V = value(x)``                each ``(N, T, D)``

    each is split on the last axis into ``h`` heads of size ``d``; head ``k`` uses the features ``k*d`` to ``(k+1)*d - 1``

    per head: ``S = Q_k K_k^T / sqrt(d),  A_k = softmax(S) over the last axis,  O_k = A_k V_k``

    ``y = output(O_0 ... O_(h-1))``                             the heads joined on the last axis, ``(N, T, D)``

    With ``causal = True`` position ``i`` may attend to position ``j`` only when ``j <= i``. The scores of
    the other pairs are left out of the softmax, so their weights are exactly 0 and the output at a
    position does not depend on later positions. The mask is made for the sequence length at hand, so any
    length from 1 is accepted. After a forward pass ``attention_weights`` holds the weights of every head
    as a plain array of shape ``(N, h, T, T)`` (``None`` before the first pass).

    With ``rotary = True`` the query and key of every head are rotated by their position before the scores are
    computed (rotary position embedding, RoPE). The ``d`` features of a head are taken in pairs ``(2i, 2i + 1)``
    and pair ``i`` at position ``t`` is turned by the angle ``t * 10000^(-2i / d)``, with ``c = cos(angle)`` and
    ``s = sin(angle)``:

    ``x'[t, 2i] = x[t, 2i] c - x[t, 2i + 1] s,  x'[t, 2i + 1] = x[t, 2i] s + x[t, 2i + 1] c``

    The value is not rotated and no parameter is added. The score of a query at position ``i`` and a key at
    position ``j`` then depends on the two vectors and on ``i - j`` only. The head size ``d`` must be even.
    Positions count from 0 at the first position of the sequence. Backward turns the gradients of ``Q'`` and
    ``K'`` by the opposite angle before they go to ``query`` and ``key``.

    After ``start_cache()`` the layer is in incremental mode (inference only, for the causal layers of a language
    model). ``cached_length`` is the number of positions seen since ``start_cache()`` (``None`` when the mode is off).
    Each ``forward`` of ``t`` new positions ``(N, t, D)`` stands for the positions ``L .. L + t - 1``, with ``L`` the
    ``cached_length`` before the call: the keys and values of the new positions (the keys rotated by the angles of
    their positions when ``rotary``) are appended per head to the cached ones, kept as plain arrays, and the queries of the new
    positions attend over all ``L + t`` positions (a causal layer lets position ``L + i`` see ``0 .. L + i``).
    ``attention_weights`` is then ``(N, h, t, L + t)``. The batch size must stay the same until ``stop_cache()``
    (``ValueError``), and ``backward`` raises ``RuntimeError`` while the mode is on. ``stop_cache()`` turns the mode off
    and drops the cached arrays; building the layer again does the same.

    ``forward(inputs, training = False, mask = None)`` takes an optional key mask ``mask`` of shape ``(N, T)``, any dtype: 1 (non-zero)
    marks a real position and 0 padding. A key position with mask 0 gets the weight exactly 0 for every query, also when ``causal = True``
    (both masks hold) and when ``rotary = True``; the rows of ``attention_weights`` still sum to 1. Every row of ``mask`` needs at least one
    real position (``ValueError`` otherwise, as for a mask of the wrong shape). Only the keys are masked: the query rows of padded positions
    are computed like the others and are to be ignored by the caller, and the outputs at real positions do not depend on the inputs at padded
    positions. The mask gets no gradient and is not kept. Padding is expected on the right. A ``mask`` given while the cache is on raises
    ``RuntimeError`` (incremental decoding does not pad). With ``mask = None`` nothing changes.

    Backward, per head, for the upstream gradient ``g`` of ``O_k`` (which is the gradient that
    ``output.backward`` returns, split into heads):

    ``dV = A^T g,  dA = g V^T,  dS = A * (dA - sum(dA * A, last axis))``

    ``dQ = dS K / sqrt(d),  dK = dS^T Q / sqrt(d)``

    the heads' gradients are joined, and the gradient for ``x`` is the sum of ``query.backward(dQ)``,
    ``key.backward(dK)`` and ``value.backward(dV)``.

    References:
        [1] Attention Is All You Need
            * [Ashish Vaswani et al., 2017] https://arxiv.org/abs/1706.03762
            * [PDF] https://arxiv.org/pdf/1706.03762.pdf
        [2] RoFormer: Enhanced Transformer with Rotary Position Embedding
            * [Jianlin Su et al., 2021] https://arxiv.org/abs/2104.09864
    """

    cached_length = None # None when the incremental mode is off (see start_cache)
    cached_key    = None
    cached_value  = None

    def __init__(self, num_heads, causal = False, rotary = False):
        if isinstance(num_heads, bool) or not isinstance(num_heads, numbers.Integral) or num_heads < 1:
            raise ValueError('num_heads must be an integer of at least 1, got {!r}'.format(num_heads))

        if not isinstance(causal, bool):
            raise ValueError('causal must be a bool, got {!r}'.format(causal))

        if not isinstance(rotary, bool):
            raise ValueError('rotary must be a bool, got {!r}'.format(rotary))

        self.num_heads = int(num_heads)
        self.causal    = causal
        self.rotary    = rotary

        self.attention_weights = None
        self.cached_length     = None

    def create_parameters(self):
        if len(self.input_shape) != 2:
            raise ValueError('input_shape must have length 2 (time, features), got {!r}'.format(self.input_shape))

        features = self.input_shape[-1]
        if features % self.num_heads != 0:
            raise ValueError('num_heads ({}) must divide the number of features ({})'.format(self.num_heads, features))

        if self.rotary and (features // self.num_heads) % 2 != 0:
            raise ValueError('rotary needs an even head size, got {}'.format(features // self.num_heads))

        self.attention_weights = None
        self.stop_cache()

        self.query_layer  = self.build_sublayer('query',  Dense(features), self.input_shape)
        self.key_layer    = self.build_sublayer('key',    Dense(features), self.input_shape)
        self.value_layer  = self.build_sublayer('value',  Dense(features), self.input_shape)
        self.output_layer = self.build_sublayer('output', Dense(features), self.input_shape)

    def split_heads(self, x):
        """ (N, T, D) -> (N, h, T, d) """

        batch, length, features = x.shape
        return B.transpose(B.reshape(x, (batch, length, self.num_heads, features // self.num_heads)), (0, 2, 1, 3))

    def join_heads(self, x):
        """ (N, h, T, d) -> (N, T, D) """

        batch, heads, length, size = x.shape
        return B.reshape(B.transpose(x, (0, 2, 1, 3)), (batch, length, heads * size))

    def start_cache(self):
        """ turn the incremental mode on with no position seen, dropping anything cached before """

        self.cached_length = 0
        self.cached_key    = None
        self.cached_value  = None

    def stop_cache(self):
        """ turn the incremental mode off and drop the cached keys and values """

        self.cached_length = None
        self.cached_key    = None
        self.cached_value  = None

    def forward_cached(self, inputs, training):
        """ the incremental forward pass: the new positions attend over the cached keys and values plus their own """

        batch, length = inputs.shape[0], inputs.shape[1]
        seen          = self.cached_length

        if self.cached_key is not None and self.cached_key.shape[0] != batch:
            raise ValueError('batch size ({}) differs from the cached batch size ({}); call stop_cache() and start_cache() to change it'.format(batch, self.cached_key.shape[0]))

        query = self.split_heads(self.query_layer.forward(inputs, training))
        key   = self.split_heads(self.key_layer.forward(inputs, training))
        value = self.split_heads(self.value_layer.forward(inputs, training))

        if self.rotary:
            cos, sin = rotary_tables(seen + length, query.shape[-1], B.dtype(query))
            query    = rotate_pairs(query, cos[seen:], sin[seen:])
            key      = rotate_pairs(key, cos[seen:], sin[seen:])

        key   = B.detach(key)
        value = B.detach(value)
        if self.cached_key is not None:
            key   = B.concatenate([self.cached_key, key], axis = 2)
            value = B.concatenate([self.cached_value, value], axis = 2)

        # rows seen .. seen + length - 1 of the causal mask over the columns 0 .. seen + length - 1
        mask = causal_mask(seen + length, B.dtype(query))[seen:] if self.causal else None
        heads, weights = attend(query, key, value, mask)

        self.cached_key        = key
        self.cached_value      = value
        self.cached_length     = seen + length
        self.attention_weights = B.copy(B.detach(weights))

        return self.output_layer.forward(self.join_heads(heads), training)

    def forward(self, inputs, training = False, mask = None):
        if self.cached_length is not None:
            if mask is not None:
                raise RuntimeError('mask cannot be given while the cache is on (start_cache() was called): incremental decoding does not pad')

            return self.forward_cached(inputs, training)

        if mask is not None:
            padding = padding_mask('mask', mask, inputs.shape[0], inputs.shape[1], B.dtype(inputs))

        self.query = self.split_heads(self.query_layer.forward(inputs, training))
        self.key   = self.split_heads(self.key_layer.forward(inputs, training))
        self.value = self.split_heads(self.value_layer.forward(inputs, training))

        if self.rotary:
            self.cos, self.sin = rotary_tables(inputs.shape[1], self.query.shape[-1], B.dtype(self.query))
            self.query         = rotate_pairs(self.query, self.cos, self.sin)
            self.key           = rotate_pairs(self.key, self.cos, self.sin)

        allowed = causal_mask(inputs.shape[1], B.dtype(self.query)) if self.causal else None
        if mask is not None:
            allowed = padding if allowed is None else allowed * padding

        heads, self.weights = attend(self.query, self.key, self.value, allowed)

        self.attention_weights = B.copy(B.detach(self.weights))

        return self.output_layer.forward(self.join_heads(heads), training)

    def backward(self, grad):
        if self.cached_length is not None:
            raise RuntimeError('backward is not available while the cache is on (start_cache() was called): the incremental mode is for inference')

        grad_heads = self.split_heads(self.output_layer.backward(grad))
        grad_query, grad_key, grad_value = attend_backward(grad_heads, self.query, self.key, self.value, self.weights)

        if self.rotary:
            grad_query = rotate_pairs_back(grad_query, self.cos, self.sin)
            grad_key   = rotate_pairs_back(grad_key, self.cos, self.sin)

        return (self.query_layer.backward(self.join_heads(grad_query)) +
                self.key_layer.backward(self.join_heads(grad_key)) +
                self.value_layer.backward(self.join_heads(grad_value)))
