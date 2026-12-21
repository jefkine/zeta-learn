# -*- coding: utf-8 -*-

import numbers

from ..base import Layer
from ..core import Dropout
from ..normalization import LayerNormalization, RMSNorm
from ..attention import MultiHeadAttention
from ..attention.cross import CrossAttention, check_pair_shape, check_pair_inputs
from .feedforward import FeedForward, check_units, check_activation


class DecoderBlock(Layer):

    """
    **Decoder Block**

    A two-input *pre-norm* transformer decoder block: it takes the pair ``[x, context]``, ``x`` of shape ``(N, T, D)`` and
    ``context`` of shape ``(N, S, C)`` (the output of an encoder), and returns an array of shape ``(N, T, D)``.
    ``build`` takes the pair of per-sample shapes ``[(T, D), (S, C)]``; ``input_shape`` is then ``((T, D), (S, C))``
    and ``output_shape`` is ``(T, D)``. Sublayers, in this order: ``norm_1``, ``attention`` (``MultiHeadAttention``
    with ``causal = causal``), ``norm_2``, ``cross_attention`` (``CrossAttention``), ``norm_3``, ``feed_forward``
    (``FeedForward``) and, only when ``dropout > 0``, ``dropout_1``, ``dropout_2`` and ``dropout_3``. The block has no
    parameter of its own. ``normalization`` selects ``LayerNormalization`` (``'layer'``) or ``RMSNorm`` (``'rms'``).

    Forward (``drop_1``, ``drop_2`` and ``drop_3`` are the identity when ``dropout = 0``; dropout acts only in training):

    ``a = x + drop_1(attention(norm_1(x)))``

    ``b = a + drop_2(cross_attention([norm_2(a), context]))``

    ``y = b + drop_3(feed_forward(norm_3(b)))``

    The context is used as given: the block does not normalise it (in a pre-norm model the encoder ends with its own
    normalisation). With ``causal = True`` (the default) the output at a position does not depend on ``x`` after it, and
    every position sees the whole context. ``attention_weights`` is that of the ``attention`` sublayer and
    ``cross_attention_weights`` that of the ``cross_attention`` sublayer (both ``None`` before the first forward pass).

    ``forward([x, context], training = False, context_mask = None)`` takes an optional ``context_mask`` of shape ``(N, S)`` (non-zero: a real
    context position, 0: padding), given to the ``cross_attention`` sublayer: padded context positions get the weight exactly 0. Every row
    needs a real position. The block's own attention gets no padding mask: with the targets padded on the right the causal mask already keeps
    every real position from seeing later padding. With ``context_mask = None`` the sublayer is called as without the argument.

    Backward, for the upstream gradient ``g`` of ``y``, returns the list ``[grad_x, grad_context]``:

    ``g_b = g + norm_3.backward(feed_forward.backward(drop_3.backward(g)))``

    ``g_x_c, grad_context = cross_attention.backward(drop_2.backward(g_b)),  g_a = g_b + norm_2.backward(g_x_c)``

    ``grad_x = g_a + norm_1.backward(attention.backward(drop_1.backward(g_a)))``

    Several blocks may be given the same context array; the caller adds their context gradients. ``Sequential``,
    ``Stack`` and ``Residual`` chain one array and refuse this layer at build with a ``ValueError``.

    References:
        [1] Attention Is All You Need
            * [Ashish Vaswani et al., 2017] https://arxiv.org/abs/1706.03762
            * [PDF] https://arxiv.org/pdf/1706.03762.pdf
    """

    takes_context = True # forward takes the pair [x, context], backward returns [grad_x, grad_context]

    def __init__(self, num_heads, units = None, activation = 'gelu', dropout = 0.0, causal = True, normalization = 'layer'):
        if isinstance(num_heads, bool) or not isinstance(num_heads, numbers.Integral) or num_heads < 1:
            raise ValueError('num_heads must be an integer of at least 1, got {!r}'.format(num_heads))

        if isinstance(dropout, bool) or not isinstance(dropout, numbers.Real) or not 0 <= dropout < 1:
            raise ValueError('dropout must be a real number with 0 <= dropout < 1, got {!r}'.format(dropout))

        if not isinstance(causal, bool):
            raise ValueError('causal must be a bool, got {!r}'.format(causal))

        if not isinstance(normalization, str) or normalization not in ('layer', 'rms'):
            raise ValueError("normalization must be 'layer' or 'rms', got {!r}".format(normalization))

        self.num_heads     = int(num_heads)
        self.units         = check_units(units)
        self.activation    = check_activation(activation)
        self.dropout       = float(dropout)
        self.causal        = causal
        self.normalization = normalization

        self.dropout_1_layer         = None
        self.dropout_2_layer         = None
        self.dropout_3_layer         = None
        self.attention_layer         = None
        self.cross_attention_layer   = None

    @property
    def output_shape(self):
        return tuple(self.input_shape[0]) if self.input_shape is not None else None

    @property
    def attention_weights(self):
        return self.attention_layer.attention_weights if self.attention_layer is not None else None

    @property
    def cross_attention_weights(self):
        return self.cross_attention_layer.attention_weights if self.cross_attention_layer is not None else None

    def create_parameters(self):
        shape_x, shape_context = check_pair_shape(type(self).__name__, self.input_shape)
        self.input_shape       = (shape_x, shape_context)

        if shape_x[-1] % self.num_heads != 0:
            raise ValueError('num_heads ({}) must divide the number of features ({})'.format(self.num_heads, shape_x[-1]))

        norm_class = LayerNormalization if self.normalization == 'layer' else RMSNorm

        self.dropout_1_layer = None
        self.dropout_2_layer = None
        self.dropout_3_layer = None

        self.norm_1_layer           = self.build_sublayer('norm_1', norm_class(), shape_x)
        self.attention_layer        = self.build_sublayer('attention', MultiHeadAttention(self.num_heads, causal = self.causal), shape_x)
        self.norm_2_layer           = self.build_sublayer('norm_2', norm_class(), shape_x)
        self.cross_attention_layer  = self.build_sublayer('cross_attention', CrossAttention(self.num_heads), (shape_x, shape_context))
        self.norm_3_layer           = self.build_sublayer('norm_3', norm_class(), shape_x)
        self.feed_forward_layer     = self.build_sublayer('feed_forward', FeedForward(self.units, self.activation), shape_x)

        if self.dropout > 0:
            self.dropout_1_layer = self.build_sublayer('dropout_1', Dropout(self.dropout), shape_x)
            self.dropout_2_layer = self.build_sublayer('dropout_2', Dropout(self.dropout), shape_x)
            self.dropout_3_layer = self.build_sublayer('dropout_3', Dropout(self.dropout), shape_x)

    def forward(self, inputs, training = False, context_mask = None):
        x, context = check_pair_inputs(type(self).__name__, inputs)

        branch = self.attention_layer.forward(self.norm_1_layer.forward(x, training), training)
        if self.dropout_1_layer is not None:
            branch = self.dropout_1_layer.forward(branch, training)

        first = x + branch

        pair = [self.norm_2_layer.forward(first, training), context]
        if context_mask is None:
            branch = self.cross_attention_layer.forward(pair, training)
        else:
            branch = self.cross_attention_layer.forward(pair, training, context_mask = context_mask)
        if self.dropout_2_layer is not None:
            branch = self.dropout_2_layer.forward(branch, training)

        second = first + branch

        branch = self.feed_forward_layer.forward(self.norm_3_layer.forward(second, training), training)
        if self.dropout_3_layer is not None:
            branch = self.dropout_3_layer.forward(branch, training)

        return second + branch

    def backward(self, grad):
        branch = grad
        if self.dropout_3_layer is not None:
            branch = self.dropout_3_layer.backward(branch)

        grad_second = grad + self.norm_3_layer.backward(self.feed_forward_layer.backward(branch))

        branch = grad_second
        if self.dropout_2_layer is not None:
            branch = self.dropout_2_layer.backward(branch)

        grad_cross, grad_context = self.cross_attention_layer.backward(branch)
        grad_first               = grad_second + self.norm_2_layer.backward(grad_cross)

        branch = grad_first
        if self.dropout_1_layer is not None:
            branch = self.dropout_1_layer.backward(branch)

        return [grad_first + self.norm_1_layer.backward(self.attention_layer.backward(branch)), grad_context]
