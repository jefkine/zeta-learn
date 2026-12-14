# -*- coding: utf-8 -*-

import numbers

from ..base import Layer
from ..core import Dense
from ztlearn import backend as B
from .functions import attend, attend_backward, causal_mask


class Attention(Layer):

    """
    **Attention**

    Single head scaled dot-product self-attention on an input of shape ``(N, T, D)`` (batch, time,
    features). Every position builds its output from a weighted mix of all positions, with weights
    it computes itself. Three ``Dense`` sublayers (``query``, ``key``, ``value``) project the input:
    the query says what a position looks for, the key says what a position offers, and the value is
    what is passed on.

    Forward, with ``d = units`` (``D`` when ``units`` is None):

    ``Q = query(x),  K = key(x),  V = value(x)``                each ``(N, T, d)``

    ``S = Q K^T / sqrt(d)``                                     scores, ``(N, T, T)``

    ``A = softmax(S)`` over the last axis                       attention weights, ``(N, T, T)``

    ``y = A V``                                                 output, ``(N, T, d)``

    With ``causal = True`` position ``i`` may attend to position ``j`` only when ``j <= i``. The scores of
    the other pairs are left out of the softmax, so their weights are exactly 0 and the output at a
    position does not depend on later positions. The mask is made for the sequence length at hand, so any
    length from 1 is accepted. Row ``i`` of ``A`` holds the weights position ``i`` gives to each position;
    after a forward pass it is kept, as a plain array, in ``attention_weights`` (``None`` before).

    Backward, for the upstream gradient ``g`` of ``y``:

    ``dV = A^T g,  dA = g V^T,  dS = A * (dA - sum(dA * A, last axis))``

    ``dQ = dS K / sqrt(d),  dK = dS^T Q / sqrt(d)``

    and the gradient for ``x`` is the sum of ``query.backward(dQ)``, ``key.backward(dK)`` and
    ``value.backward(dV)``. All weights are in the sublayers, named ``<layer name>/query`` and so on.

    References:
        [1] Attention Is All You Need
            * [Ashish Vaswani et al., 2017] https://arxiv.org/abs/1706.03762
            * [PDF] https://arxiv.org/pdf/1706.03762.pdf
    """

    def __init__(self, units = None, causal = False):
        if units is not None and (isinstance(units, bool) or not isinstance(units, numbers.Integral) or units < 1):
            raise ValueError('units must be None or an integer of at least 1, got {!r}'.format(units))

        if not isinstance(causal, bool):
            raise ValueError('causal must be a bool, got {!r}'.format(causal))

        self.units  = units
        self.causal = causal

        self.attention_weights = None

    @property
    def head_size(self):
        return self.units if self.units is not None else self.input_shape[-1]

    @property
    def output_shape(self):
        if self.input_shape is None:
            return None

        return (self.input_shape[0], self.head_size)

    def create_parameters(self):
        if len(self.input_shape) != 2:
            raise ValueError('input_shape must have length 2 (time, features), got {!r}'.format(self.input_shape))

        self.attention_weights = None

        self.query_layer = self.build_sublayer('query', Dense(self.head_size), self.input_shape)
        self.key_layer   = self.build_sublayer('key',   Dense(self.head_size), self.input_shape)
        self.value_layer = self.build_sublayer('value', Dense(self.head_size), self.input_shape)

    def forward(self, inputs, training = False):
        self.query = self.query_layer.forward(inputs, training)
        self.key   = self.key_layer.forward(inputs, training)
        self.value = self.value_layer.forward(inputs, training)

        mask = causal_mask(inputs.shape[1], B.dtype(self.query)) if self.causal else None
        outputs, self.weights = attend(self.query, self.key, self.value, mask)

        self.attention_weights = B.copy(B.detach(self.weights))

        return outputs

    def backward(self, grad):
        grad_query, grad_key, grad_value = attend_backward(grad, self.query, self.key, self.value, self.weights)

        return (self.query_layer.backward(grad_query) +
                self.key_layer.backward(grad_key) +
                self.value_layer.backward(grad_value))
