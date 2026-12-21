# -*- coding: utf-8 -*-

import numbers

from ..base import Layer
from ..core import Dense
from ztlearn import backend as B
from .functions import attend, attend_backward
from .multihead import padding_mask


def check_pair_shape(layer_name, input_shape):
    """ the pair of per-sample shapes ((T, D), (S, C)) as tuples of integers; ValueError when input_shape is not two shapes of length 2 """

    message = '{} needs the two input shapes [(T, D), (S, C)] (x and context), got {!r}'.format(layer_name, input_shape)

    if not isinstance(input_shape, (list, tuple)) or len(input_shape) != 2:
        raise ValueError(message)

    for shape in input_shape:
        if not isinstance(shape, (list, tuple)) or len(shape) != 2:
            raise ValueError(message)

        if any(isinstance(size, bool) or not isinstance(size, numbers.Integral) for size in shape):
            raise ValueError(message)

    return tuple(int(size) for size in input_shape[0]), tuple(int(size) for size in input_shape[1])


def check_pair_inputs(layer_name, inputs):
    """ x and context of a forward pass given as the pair [x, context]; ValueError when it is not two arrays of shape (N, ., .) with the same N """

    message = '{} takes the pair [x, context] (a list or tuple of two arrays of shape (N, T, D) and (N, S, C)), got {}'.format(layer_name, type(inputs).__name__)

    if not isinstance(inputs, (list, tuple)) or len(inputs) != 2:
        raise ValueError(message)

    x, context = inputs
    for array in (x, context):
        if not hasattr(array, 'shape') or len(array.shape) != 3:
            raise ValueError(message)

    if x.shape[0] != context.shape[0]:
        raise ValueError('{}: x and context must have the same batch size, got {} for x and {} for context'.format(layer_name, x.shape[0], context.shape[0]))

    return x, context


class CrossAttention(Layer):

    """
    **Cross Attention**

    A two-input attention layer: the queries come from ``x`` of shape ``(N, T, D)`` and the keys and values from a
    second sequence ``context`` of shape ``(N, S, C)`` (the output of an encoder, for example), whose length ``S`` and
    feature size ``C`` may differ from ``T`` and ``D``. The layer takes the pair ``[x, context]`` (a list or tuple of two
    arrays) and returns an array of shape ``(N, T, D)``. ``build`` takes the pair of per-sample shapes ``[(T, D), (S, C)]``;
    ``input_shape`` is then ``((T, D), (S, C))`` and ``output_shape`` is ``(T, D)``. A pass may use any ``T`` and ``S`` of at least 1.

    Four ``Dense(D)`` sublayers hold the weights: ``query`` (applied to ``x``), ``key`` and ``value`` (applied to
    ``context``, so they map ``C`` to ``D``) and ``output``. The layer has no parameter of its own. ``h = num_heads`` must
    divide ``D``; the head size is ``d = D / h``.

    Forward, each split on the last axis into ``h`` heads of size ``d``:

    ``Q = query(x)  (N, h, T, d),  K = key(context)  (N, h, S, d),  V = value(context)  (N, h, S, d)``

    per head: ``scores = Q K^T / sqrt(d),  A = softmax(scores) over the last axis (the S context positions; masked by ``context_mask`` when given),  O = A V``

    ``y = output(O_0 ... O_(h-1))``                             the heads joined on the last axis, ``(N, T, D)``

    ``forward([x, context], training = False, context_mask = None)`` takes an optional ``context_mask`` of shape ``(N, S)``, any dtype: 1
    (non-zero) marks a real context position and 0 padding. A context position with mask 0 gets the weight exactly 0 for every query. Every
    row needs at least one real position (``ValueError`` naming ``context_mask`` otherwise, also for a wrong shape). The mask gets no gradient
    and is not kept; with ``context_mask = None`` nothing changes.

    After a forward pass ``attention_weights`` holds ``A`` as a plain array of shape ``(N, h, T, S)`` (``None`` before the
    first pass and after a build).

    Backward takes the gradient of the output and returns the list ``[grad_x, grad_context]``. ``grad_x`` is what
    ``query.backward`` returns; ``grad_context`` is the sum of what ``key.backward`` and ``value.backward`` return. The
    layer is used from the ``forward`` of a composite layer, or directly; ``Sequential``, ``Stack`` and ``Residual`` chain one
    array and refuse it at build with a ``ValueError``.

    References:
        [1] Attention Is All You Need
            * [Ashish Vaswani et al., 2017] https://arxiv.org/abs/1706.03762
            * [PDF] https://arxiv.org/pdf/1706.03762.pdf
    """

    takes_context = True # forward takes the pair [x, context], backward returns [grad_x, grad_context]

    def __init__(self, num_heads):
        if isinstance(num_heads, bool) or not isinstance(num_heads, numbers.Integral) or num_heads < 1:
            raise ValueError('num_heads must be an integer of at least 1, got {!r}'.format(num_heads))

        self.num_heads = int(num_heads)

        self.attention_weights = None

    @property
    def output_shape(self):
        return tuple(self.input_shape[0]) if self.input_shape is not None else None

    def create_parameters(self):
        self.attention_weights = None

        shape_x, shape_context = check_pair_shape(type(self).__name__, self.input_shape)
        self.input_shape       = (shape_x, shape_context)

        features = shape_x[-1]
        if features % self.num_heads != 0:
            raise ValueError('num_heads ({}) must divide the number of features ({})'.format(self.num_heads, features))

        self.query_layer  = self.build_sublayer('query',  Dense(features), shape_x)
        self.key_layer    = self.build_sublayer('key',    Dense(features), shape_context)
        self.value_layer  = self.build_sublayer('value',  Dense(features), shape_context)
        self.output_layer = self.build_sublayer('output', Dense(features), shape_x)

    def split_heads(self, x):
        """ (N, T, D) -> (N, h, T, d) """

        batch, length, features = x.shape
        return B.transpose(B.reshape(x, (batch, length, self.num_heads, features // self.num_heads)), (0, 2, 1, 3))

    def join_heads(self, x):
        """ (N, h, T, d) -> (N, T, D) """

        batch, heads, length, size = x.shape
        return B.reshape(B.transpose(x, (0, 2, 1, 3)), (batch, length, heads * size))

    def forward(self, inputs, training = False, context_mask = None):
        x, context = check_pair_inputs(type(self).__name__, inputs)

        allowed = None
        if context_mask is not None:
            allowed = padding_mask('context_mask', context_mask, context.shape[0], context.shape[1], B.dtype(x))

        self.query = self.split_heads(self.query_layer.forward(x, training))
        self.key   = self.split_heads(self.key_layer.forward(context, training))
        self.value = self.split_heads(self.value_layer.forward(context, training))

        heads, self.weights = attend(self.query, self.key, self.value, allowed)

        self.attention_weights = B.copy(B.detach(self.weights))

        return self.output_layer.forward(self.join_heads(heads), training)

    def backward(self, grad):
        grad_heads = self.split_heads(self.output_layer.backward(grad))
        grad_query, grad_key, grad_value = attend_backward(grad_heads, self.query, self.key, self.value, self.weights)

        grad_x       = self.query_layer.backward(self.join_heads(grad_query))
        grad_context = self.key_layer.backward(self.join_heads(grad_key)) + self.value_layer.backward(self.join_heads(grad_value))

        return [grad_x, grad_context]
