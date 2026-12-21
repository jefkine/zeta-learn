# -*- coding: utf-8 -*-

import numbers

from ..base import Layer
from ..core import Dropout
from ..normalization import LayerNormalization, RMSNorm
from ..attention.cross import check_pair_shape, check_pair_inputs


class AddNorm(Layer):

    """
    **Add & Norm**

    The "Add & Norm" box of the transformer figure: a residual connection around another layer followed by a normalisation (the
    *post-norm* arrangement of the paper). The layer given to ``AddNorm`` is its ``sublayer``.

    Forward, with ``drop`` the identity when ``dropout = 0`` (dropout acts only in training):

    ``y = norm(x + drop(sublayer(x)))``

    The sublayers of the box are registered in this order: ``sublayer`` (the given layer), ``norm`` (``LayerNormalization`` for
    ``normalization = 'layer'``, ``RMSNorm`` for ``'rms'``) and, only when ``dropout > 0``, ``dropout``. The box has no parameter of its
    own, so a weight file holds keys such as ``<name>/sublayer/query/weights``. The given layer must keep the shape of its input
    (of ``x`` for a two-input layer), so that ``x`` can be added to its output; a layer with an ``activation`` argument is refused
    (wrap it in a ``Stack``). The box takes no ``input_shape``, so it is never the first layer of a model.

    Around a layer with ``takes_context = True`` (``CrossAttention``) the box is itself a ``takes_context`` layer: ``takes_context`` of an
    ``AddNorm`` is that of the given layer. It then takes the pair ``[x, context]`` and computes ``y = norm(x + drop(sublayer([x, context])))``,
    ``build`` takes the pair of per-sample shapes ``[(T, D), (S, C)]``, ``output_shape`` is the shape of ``x`` and ``backward`` returns the list
    ``[grad_x, grad_context]``. Such a box can be added to a ``Sequential`` that has a ``context`` model.

    Backward, with ``g`` the gradient of ``y``: ``g_1 = norm.backward(g)``, then ``grad_x = g_1 + sublayer.backward(drop.backward(g_1))``
    (for a two-input layer the sublayer returns ``[g_x, grad_context]`` and the box returns ``[g_1 + g_x, grad_context]``).

    The box has no ``start_cache``, ``stop_cache`` or ``cached_length``: the cache of a wrapped attention layer is reached through
    ``Sequential.all_layers()``.

    Example::

        model.add(AddNorm(MultiHeadAttention(4)))   # Multi-Head Attention, Add & Norm
        model.add(AddNorm(FeedForward(256)))        # Feed Forward, Add & Norm

    References:
        [1] Attention Is All You Need
            * [Ashish Vaswani et al., 2017] https://arxiv.org/abs/1706.03762
            * [PDF] https://arxiv.org/pdf/1706.03762.pdf
    """

    def __init__(self, layer, dropout = 0.0, normalization = 'layer'):
        if not isinstance(layer, Layer):
            raise ValueError('layer must be a Layer, got {!r}'.format(layer))

        if isinstance(dropout, bool) or not isinstance(dropout, numbers.Real) or not 0 <= dropout < 1:
            raise ValueError('dropout must be a real number with 0 <= dropout < 1, got {!r}'.format(dropout))

        if not isinstance(normalization, str) or normalization not in ('layer', 'rms'):
            raise ValueError("normalization must be 'layer' or 'rms', got {!r}".format(normalization))

        self.wrapped       = layer
        self.dropout       = float(dropout)
        self.normalization = normalization
        self.takes_context = layer.takes_context

        self.dropout_layer = None

    @property
    def output_shape(self):
        if self.input_shape is None:
            return None

        return tuple(self.input_shape[0]) if self.takes_context else tuple(self.input_shape)

    def create_parameters(self):
        if self.takes_context:
            shape_x, shape_context = check_pair_shape(type(self).__name__, self.input_shape)
            self.input_shape       = (shape_x, shape_context)
            sublayer_shape         = (shape_x, shape_context)
        else:
            shape_x        = tuple(self.input_shape)
            sublayer_shape = shape_x

        norm_class         = LayerNormalization if self.normalization == 'layer' else RMSNorm
        self.dropout_layer = None

        self.sublayer_layer = self.build_sublayer('sublayer', self.wrapped, sublayer_shape)

        wrapped_shape = tuple(self.wrapped.output_shape)
        if wrapped_shape != shape_x:
            raise ValueError('layer {}: the output shape of the wrapped {} {} differs from the input shape {}, so the input cannot be added to it'.format(
                              self.name, type(self.wrapped).__name__, wrapped_shape, shape_x))

        self.norm_layer = self.build_sublayer('norm', norm_class(), shape_x)

        if self.dropout > 0:
            self.dropout_layer = self.build_sublayer('dropout', Dropout(self.dropout), shape_x)

    def forward(self, inputs, training = False):
        if self.takes_context:
            x, context = check_pair_inputs(type(self).__name__, inputs)
            branch     = self.sublayer_layer.forward([x, context], training)
        else:
            if isinstance(inputs, (list, tuple)):
                raise ValueError('{} around {} takes one array, not the pair [x, context]'.format(type(self).__name__, type(self.wrapped).__name__))

            x      = inputs
            branch = self.sublayer_layer.forward(x, training)

        if self.dropout_layer is not None:
            branch = self.dropout_layer.forward(branch, training)

        return self.norm_layer.forward(x + branch, training)

    def backward(self, grad):
        grad_sum = self.norm_layer.backward(grad)

        branch = grad_sum
        if self.dropout_layer is not None:
            branch = self.dropout_layer.backward(branch)

        if self.takes_context:
            grad_branch, grad_context = self.sublayer_layer.backward(branch)

            return [grad_sum + grad_branch, grad_context]

        return grad_sum + self.sublayer_layer.backward(branch)
