# -*- coding: utf-8 -*-

import numbers

from ..base import Layer
from ..core import Dense
from ..core import Activation
from ztlearn.activations import ActivationFunction


def check_units(units):
    if units is None:
        return None

    if isinstance(units, bool) or not isinstance(units, numbers.Integral) or units < 1:
        raise ValueError('units must be None or an integer of at least 1, got {!r}'.format(units))

    return int(units)


def check_activation(activation):
    if not isinstance(activation, str) or activation not in ActivationFunction._functions:
        raise ValueError('activation must be one of {}, got {!r}'.format(', '.join(ActivationFunction._functions), activation))

    return activation


class FeedForward(Layer):

    """
    **Feed-Forward Network**

    The position-wise network that follows attention in a transformer. It acts on the last axis of an input
    of any rank from 2, so on ``(N, T, D)`` every position goes through the same two layers on its own.
    Three sublayers hold everything: ``hidden`` (``Dense(u)``), ``activation`` (an ``Activation`` layer) and
    ``output`` (``Dense(D)``). The layer has no parameter of its own.

    Forward, with ``u = units`` (``4 * D`` when ``units`` is ``None``):

    ``y = output(activation(hidden(x)))``                       ``hidden: (D, u)``, ``output: (u, D)``

    Backward chains the sublayers in reverse: ``hidden.backward(activation.backward(output.backward(g)))``.

    References:
        [1] Attention Is All You Need
            * [Ashish Vaswani et al., 2017] https://arxiv.org/abs/1706.03762
            * [PDF] https://arxiv.org/pdf/1706.03762.pdf
    """

    def __init__(self, units = None, activation = 'gelu'):
        self.units      = check_units(units)
        self.activation = check_activation(activation)

    def create_parameters(self):
        features = self.input_shape[-1]
        hidden   = self.units if self.units is not None else 4 * features

        self.hidden_layer     = self.build_sublayer('hidden', Dense(hidden), self.input_shape)
        self.activation_layer = self.build_sublayer('activation', Activation(self.activation), self.hidden_layer.output_shape)
        self.output_layer     = self.build_sublayer('output', Dense(features), self.hidden_layer.output_shape)

    def forward(self, inputs, training = False):
        hidden = self.hidden_layer.forward(inputs, training)
        hidden = self.activation_layer.forward(hidden, training)

        return self.output_layer.forward(hidden, training)

    def backward(self, grad):
        grad = self.output_layer.backward(grad)
        grad = self.activation_layer.backward(grad)

        return self.hidden_layer.backward(grad)
