# -*- coding: utf-8 -*-

import numbers

from ..base import Layer
from ztlearn import backend as B


def check_shape(input_shape):
    if len(input_shape) != 2:
        raise ValueError('input_shape must have length 2 (time, features), got {!r}'.format(input_shape))


class IncrementalPositions(object):

    """ the incremental mode of a position layer: ``cached_length`` is None when it is off, else the number of positions seen """

    cached_length = None

    def start_cache(self):
        """ turn the incremental mode on with no position seen """

        self.cached_length = 0

    def stop_cache(self):
        """ turn the incremental mode off """

        self.cached_length = None

    def check_backward(self):
        if self.cached_length is not None:
            raise RuntimeError('backward is not available while the cache is on (start_cache() was called): the incremental mode is for inference')


class PositionalEmbedding(IncrementalPositions, Layer):

    """
    **Learned Positional Embedding**

    Adds a learned vector per position to an input of shape ``(N, T, D)``, so that layers that cannot tell
    the order of their inputs (attention) can. The one parameter ``weights`` has shape ``(L, D)``, with
    ``L = max_length`` (or ``T`` at build when ``max_length`` is ``None``), and is drawn by the model's
    initializer like the table of ``Embedding``. A pass may have any length ``T'`` from 1 to ``L``; a longer
    one raises ``ValueError``.

    After ``start_cache()`` the layer is in incremental mode (inference only): each ``forward`` of ``t`` positions
    adds the rows ``L .. L + t - 1`` of the table, where ``L`` is ``cached_length``, the number of positions seen since
    ``start_cache()`` (``None`` when the mode is off), and ``cached_length`` becomes ``L + t``. ``stop_cache()`` turns
    the mode off; ``backward`` raises ``RuntimeError`` while it is on.

    Forward:  ``y[n, t, :] = x[n, t, :] + weights[t, :]``

    Backward: ``weights.grad[t, :] = sum over n of g[n, t, :]`` for ``t < T'`` and 0 for the other rows;
    the gradient for ``x`` is ``g``.

    References:
        [1] Attention Is All You Need
            * [Ashish Vaswani et al., 2017] https://arxiv.org/abs/1706.03762
            * [PDF] https://arxiv.org/pdf/1706.03762.pdf
    """

    def __init__(self, max_length = None):
        if max_length is not None and (isinstance(max_length, bool) or not isinstance(max_length, numbers.Integral) or max_length < 1):
            raise ValueError('max_length must be None or an integer of at least 1, got {!r}'.format(max_length))

        self.max_length  = None if max_length is None else int(max_length)
        self.init_method = None

    @property
    def weight_initializer(self):
        return self.init_method

    @weight_initializer.setter
    def weight_initializer(self, init_method):
        self.init_method = init_method

    def create_parameters(self):
        check_shape(self.input_shape)

        length, features = self.input_shape
        table_length     = length if self.max_length is None else self.max_length
        if table_length < length:
            raise ValueError('max_length ({}) must not be smaller than the sequence length ({})'.format(table_length, length))

        self.cached_length = None
        self.table_length  = table_length
        self.add_parameter('weights', self.initial_weights((table_length, features)))

    def forward(self, inputs, training = False):
        length = inputs.shape[1]
        seen   = 0 if self.cached_length is None else self.cached_length
        if seen + length > self.table_length:
            raise ValueError('sequence length ({}) is longer than max_length ({})'.format(seen + length, self.table_length))

        # the rows seen .. seen + length - 1 of the table (0 .. length - 1 when the mode is off)
        self.positions = B.arange(seen + length, dtype = 'int64')[seen:]
        if self.cached_length is not None:
            self.cached_length = seen + length

        return inputs + B.embedding_lookup(self.weights.value, self.positions)

    def backward(self, grad):
        self.check_backward()

        if self.trainable:
            self.weights.grad = B.embedding_backward(B.sum(grad, axis = 0), self.positions, self.table_length)

        return grad


class PositionalEncoding(IncrementalPositions, Layer):

    """
    **Sinusoidal Positional Encoding**

    Adds a fixed encoding of the position to an input of shape ``(N, T, D)``. The layer has no parameters
    and no buffers; the table is computed in the float type of the input for the length at hand (any
    length from 1) and is not part of any gradient.

    After ``start_cache()`` the layer is in incremental mode (inference only): each ``forward`` of ``t`` positions
    adds the rows ``L .. L + t - 1`` of the table, where ``L`` is ``cached_length``, the number of positions seen since
    ``start_cache()`` (``None`` when the mode is off), and ``cached_length`` becomes ``L + t``. ``stop_cache()`` turns
    the mode off; ``backward`` raises ``RuntimeError`` while it is on.

    ``P[t, 2i]     = sin(t / 10000^(2i / D))``

    ``P[t, 2i + 1] = cos(t / 10000^(2i / D))``                  for odd ``D`` the last column is a sine

    Forward:  ``y[n, t, :] = x[n, t, :] + P[t, :]``

    Backward: the gradient for ``x`` is ``g``.

    References:
        [1] Attention Is All You Need
            * [Ashish Vaswani et al., 2017] https://arxiv.org/abs/1706.03762
            * [PDF] https://arxiv.org/pdf/1706.03762.pdf
    """

    def __init__(self):
        pass

    def create_parameters(self):
        check_shape(self.input_shape)
        self.cached_length = None

    def table(self, length, features, dtype):
        """ the (length, features) table P, computed in float64 and cast to dtype """

        odd      = [float(c % 2) for c in range(features)]
        divisors = [10000.0 ** ((c - c % 2) / features) for c in range(features)]

        angles = B.reshape(B.arange(length, dtype = 'float64'), (length, 1)) / B.reshape(B.asarray(divisors, dtype = 'float64'), (1, features))
        odd    = B.reshape(B.asarray(odd, dtype = 'float64'), (1, features))
        table  = B.sin(angles) * (1.0 - odd) + B.cos(angles) * odd

        return B.astype(B.detach(table), dtype)

    def forward(self, inputs, training = False):
        length = inputs.shape[1]
        seen   = 0 if self.cached_length is None else self.cached_length
        table  = self.table(seen + length, inputs.shape[2], B.dtype(inputs))[seen:]
        if self.cached_length is not None:
            self.cached_length = seen + length

        return inputs + table

    def backward(self, grad):
        self.check_backward()

        return grad
