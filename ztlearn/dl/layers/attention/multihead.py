# -*- coding: utf-8 -*-

import numbers

from ..base import Layer
from ..core import Dense
from ztlearn import backend as B
from .functions import attend, attend_backward, causal_mask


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
    """

    def __init__(self, num_heads, causal = False):
        if isinstance(num_heads, bool) or not isinstance(num_heads, numbers.Integral) or num_heads < 1:
            raise ValueError('num_heads must be an integer of at least 1, got {!r}'.format(num_heads))

        if not isinstance(causal, bool):
            raise ValueError('causal must be a bool, got {!r}'.format(causal))

        self.num_heads = int(num_heads)
        self.causal    = causal

        self.attention_weights = None

    def create_parameters(self):
        if len(self.input_shape) != 2:
            raise ValueError('input_shape must have length 2 (time, features), got {!r}'.format(self.input_shape))

        features = self.input_shape[-1]
        if features % self.num_heads != 0:
            raise ValueError('num_heads ({}) must divide the number of features ({})'.format(self.num_heads, features))

        self.attention_weights = None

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

    def forward(self, inputs, training = False):
        self.query = self.split_heads(self.query_layer.forward(inputs, training))
        self.key   = self.split_heads(self.key_layer.forward(inputs, training))
        self.value = self.split_heads(self.value_layer.forward(inputs, training))

        mask = causal_mask(inputs.shape[1], B.dtype(self.query)) if self.causal else None
        heads, self.weights = attend(self.query, self.key, self.value, mask)

        self.attention_weights = B.copy(B.detach(self.weights))

        return self.output_layer.forward(self.join_heads(heads), training)

    def backward(self, grad):
        grad_heads = self.split_heads(self.output_layer.backward(grad))
        grad_query, grad_key, grad_value = attend_backward(grad_heads, self.query, self.key, self.value, self.weights)

        return (self.query_layer.backward(self.join_heads(grad_query)) +
                self.key_layer.backward(self.join_heads(grad_key)) +
                self.value_layer.backward(self.join_heads(grad_value)))
