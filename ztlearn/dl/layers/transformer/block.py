# -*- coding: utf-8 -*-

import numbers

from ..base import Layer
from ..core import Dropout
from ..normalization import LayerNormalization, RMSNorm
from ..attention import MultiHeadAttention
from .feedforward import FeedForward, check_units, check_activation


class TransformerBlock(Layer):

    """
    **Transformer Block**

    A *pre-norm* transformer block on an input of shape ``(N, T, D)``: each of the two sub-blocks
    normalises its input first, and its result is added back to the input (a residual connection).
    Sublayers: ``norm_1``, ``attention`` (``MultiHeadAttention``), ``norm_2``, ``feed_forward``
    (``FeedForward``, or the layer given as ``feed_forward``) and, only when ``dropout > 0``, ``dropout_1`` and ``dropout_2``. The block has no
    parameter of its own. ``normalization`` selects ``LayerNormalization`` (``'layer'``) or ``RMSNorm``
    (``'rms'``).

    Forward (``drop_1`` and ``drop_2`` are the identity when ``dropout = 0``; dropout acts only in training):

    ``a = x + drop_1(attention(norm_1(x)))``

    ``y = a + drop_2(feed_forward(norm_2(a)))``

    With ``causal = True`` the output at a position does not depend on the input after it.
    ``attention_weights`` is that of the ``attention`` sublayer (``None`` before the first forward pass).

    ``feed_forward`` may be a layer instance (not yet built and not part of another layer), for example
    ``MixtureOfExperts(8, top_k = 2)``. It becomes the sublayer ``feed_forward`` in place of the default
    ``FeedForward(units, activation)``, so ``units`` and ``activation`` must then be left at their defaults.
    Its ``output_shape`` must equal the block's input shape, and in ``manual`` mode it needs a ``backward``.

    ``rotary``: ``False`` (the default) or ``True`` (it must be a bool). It is passed to the ``attention``
    sublayer, ``MultiHeadAttention(num_heads, causal = causal, rotary = rotary)``, which then rotates the query and
    key of each head by position (RoPE); no parameter is added. The value is kept as the attribute ``rotary``.

    ``forward(inputs, training = False, mask = None)`` takes an optional key mask ``mask`` of shape ``(N, T)`` (non-zero: a real position,
    0: padding), given to the ``attention`` sublayer: padded positions get the attention weight exactly 0 (see ``MultiHeadAttention``).
    Every row needs a real position. With ``mask = None`` the sublayer is called as without the argument.

    Backward, for the upstream gradient ``g``:

    ``g_a = g + norm_2.backward(feed_forward.backward(drop_2.backward(g)))``

    ``dx  = g_a + norm_1.backward(attention.backward(drop_1.backward(g_a)))``

    References:
        [1] Attention Is All You Need
            * [Ashish Vaswani et al., 2017] https://arxiv.org/abs/1706.03762
            * [PDF] https://arxiv.org/pdf/1706.03762.pdf
        [2] RoFormer: Enhanced Transformer with Rotary Position Embedding
            * [Jianlin Su et al., 2021] https://arxiv.org/abs/2104.09864
    """

    def __init__(self, num_heads, units = None, activation = 'gelu', dropout = 0.0, causal = False, normalization = 'layer', feed_forward = None, rotary = False):
        if isinstance(num_heads, bool) or not isinstance(num_heads, numbers.Integral) or num_heads < 1:
            raise ValueError('num_heads must be an integer of at least 1, got {!r}'.format(num_heads))

        if isinstance(dropout, bool) or not isinstance(dropout, numbers.Real) or not 0 <= dropout < 1:
            raise ValueError('dropout must be a real number with 0 <= dropout < 1, got {!r}'.format(dropout))

        if not isinstance(causal, bool):
            raise ValueError('causal must be a bool, got {!r}'.format(causal))

        if not isinstance(normalization, str) or normalization not in ('layer', 'rms'):
            raise ValueError("normalization must be 'layer' or 'rms', got {!r}".format(normalization))

        if not isinstance(rotary, bool):
            raise ValueError('rotary must be a bool, got {!r}'.format(rotary))

        if feed_forward is not None:
            if not isinstance(feed_forward, Layer):
                raise ValueError('feed_forward must be None or a Layer instance, got {!r}'.format(feed_forward))

            if units is not None:
                raise ValueError('units must be None when feed_forward is given, got {!r}'.format(units))

            if activation != 'gelu':
                raise ValueError("activation must be 'gelu' when feed_forward is given, got {!r}".format(activation))

        self.num_heads     = int(num_heads)
        self.units         = check_units(units)
        self.activation    = check_activation(activation)
        self.dropout       = float(dropout)
        self.causal        = causal
        self.normalization = normalization
        self.feed_forward  = feed_forward
        self.rotary        = rotary

        self.dropout_1_layer = None
        self.dropout_2_layer = None
        self.attention_layer = None

    @property
    def attention_weights(self):
        return self.attention_layer.attention_weights if self.attention_layer is not None else None

    def create_parameters(self):
        if len(self.input_shape) != 2:
            raise ValueError('input_shape must have length 2 (time, features), got {!r}'.format(self.input_shape))

        if self.input_shape[-1] % self.num_heads != 0:
            raise ValueError('num_heads ({}) must divide the number of features ({})'.format(self.num_heads, self.input_shape[-1]))

        norm_class = LayerNormalization if self.normalization == 'layer' else RMSNorm

        self.dropout_1_layer = None
        self.dropout_2_layer = None

        self.norm_1_layer       = self.build_sublayer('norm_1', norm_class(), self.input_shape)
        self.attention_layer    = self.build_sublayer('attention', MultiHeadAttention(self.num_heads, causal = self.causal, rotary = self.rotary), self.input_shape)
        self.norm_2_layer       = self.build_sublayer('norm_2', norm_class(), self.input_shape)
        network                 = self.feed_forward if self.feed_forward is not None else FeedForward(self.units, self.activation)
        self.feed_forward_layer = self.build_sublayer('feed_forward', network, self.input_shape)

        if tuple(self.feed_forward_layer.output_shape) != tuple(self.input_shape):
            raise ValueError('feed_forward must keep the input shape {}, its output_shape is {}'.format(tuple(self.input_shape), tuple(self.feed_forward_layer.output_shape)))

        if self.dropout > 0:
            self.dropout_1_layer = self.build_sublayer('dropout_1', Dropout(self.dropout), self.input_shape)
            self.dropout_2_layer = self.build_sublayer('dropout_2', Dropout(self.dropout), self.input_shape)

    def forward(self, inputs, training = False, mask = None):
        normed = self.norm_1_layer.forward(inputs, training)
        if mask is None:
            branch = self.attention_layer.forward(normed, training)
        else:
            branch = self.attention_layer.forward(normed, training, mask = mask)

        if self.dropout_1_layer is not None:
            branch = self.dropout_1_layer.forward(branch, training)

        middle = inputs + branch

        branch = self.feed_forward_layer.forward(self.norm_2_layer.forward(middle, training), training)
        if self.dropout_2_layer is not None:
            branch = self.dropout_2_layer.forward(branch, training)

        return middle + branch

    def backward(self, grad):
        branch = grad
        if self.dropout_2_layer is not None:
            branch = self.dropout_2_layer.backward(branch)

        grad_middle = grad + self.norm_2_layer.backward(self.feed_forward_layer.backward(branch))

        branch = grad_middle
        if self.dropout_1_layer is not None:
            branch = self.dropout_1_layer.backward(branch)

        return grad_middle + self.norm_1_layer.backward(self.attention_layer.backward(branch))
