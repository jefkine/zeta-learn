# -*- coding: utf-8 -*-

import numbers

from .base import Layer
from ztlearn import backend as B


class BatchNormalization(Layer):

    """
    **Batch Normalization**

    Batch  Normalization seeks to reduce internal  covariate  shift by computing
    the mean  and variance  used to be for  normalization from all of the summed
    inputs to  the  neurons  in a  mini-batch on  a single training  case. Batch
    Normalization enables  higher learning rates and also regularizes the model.

    References:
        [1] Layer Normalization
            * [Sergey Ioffe, 2015] https://arxiv.org/abs/1502.03167
            * [PDF] https://arxiv.org/pdf/1502.03167.pdf
    """

    def __init__(self, eps = 0.01, momentum = 0.99):
        self.eps      = eps
        self.momentum = momentum

        self.running_var  = None
        self.running_mean = None

    @property
    def output_shape(self):
        return self.input_shape

    def create_parameters(self):
        # one gamma and beta per feature (rank 1 input) or per channel (rank 3 input)
        feature_shape = (self.input_shape[0],)

        self.add_parameter('gamma', B.ones(feature_shape))
        self.add_parameter('beta',  B.zeros(feature_shape))

        self.running_var  = None
        self.running_mean = None

    def buffers(self):
        return {'running_mean': self.running_mean, 'running_var': self.running_var}

    def reduce_axes(self, inputs):
        return (0,) if B.ndim(inputs) == 2 else (0, 2, 3)

    def broadcast(self, vector, inputs):
        """ reshape a per feature (channel) vector so that it broadcasts against inputs """
        return vector if B.ndim(inputs) == 2 else B.reshape(vector, (1, -1, 1, 1))

    def forward(self, inputs, training = False):
        axes = self.reduce_axes(inputs)

        if self.running_var is None:
            self.running_var = B.var(B.detach(inputs), axis = axes)

        if self.running_mean is None:
            self.running_mean = B.mean(B.detach(inputs), axis = axes)

        self.batch_stats = bool(training and self.trainable)
        if self.batch_stats:
            self.var  = B.var(inputs, axis = axes)
            self.mean = B.mean(inputs, axis = axes)

            # the running statistics are plain arrays: they carry no history
            self.running_var  = self.momentum * self.running_var  + (1 - self.momentum) * B.detach(self.var)
            self.running_mean = self.momentum * self.running_mean + (1 - self.momentum) * B.detach(self.mean)
        else:
            self.var  = self.running_var
            self.mean = self.running_mean

        self.input_mean = inputs - self.broadcast(self.mean, inputs)
        self.inv_stddev = self.broadcast(B.reciprocal(B.sqrt(self.var + self.eps)), inputs)
        self.input_norm = self.input_mean * self.inv_stddev

        return self.broadcast(self.gamma.value, inputs) * self.input_norm + self.broadcast(self.beta.value, inputs)

    def backward(self, grad):
        axes        = self.reduce_axes(grad)
        dinput_norm = grad * self.broadcast(self.gamma.value, grad)

        if self.trainable:
            self.beta.grad  = B.sum(grad, axis = axes)
            self.gamma.grad = B.sum(grad * self.input_norm, axis = axes)

        if not self.batch_stats:
            # inference statistics are constants
            return dinput_norm * self.inv_stddev

        count = B.size(grad) // B.size(self.gamma.value)

        return self.inv_stddev * (dinput_norm - B.sum(dinput_norm, axis = axes, keepdims = True) / count
                                              - self.input_norm * B.sum(dinput_norm * self.input_norm, axis = axes, keepdims = True) / count)


class LayerNormalization1D(Layer):

    """
    **Layer Normalization**

    The Layer Normalization is a transpose of Batch Normalization which computes
    the mean and variance used  for normalization from  all of the summed inputs
    to the neurons in a layer on a single training case. Layer  normalization is
    very effective at stabilizing the hidden state dynamics in recurrent networks

    References:
        [1] Layer Normalization
            * [Jimmy Lei Ba, 2016] https://arxiv.org/abs/1607.06450
            * [PDF] https://arxiv.org/pdf/1607.06450.pdf

    """

    def __init__(self, eps = 1e-5):
        self.eps = eps

    @property
    def output_shape(self):
        return self.input_shape

    def create_parameters(self):
        self.add_parameter('gamma', B.ones(self.input_shape)) # * 0.2 (reduce gamma to 0.2 incase of NaNs)
        self.add_parameter('beta',  B.zeros(self.input_shape))

    def forward(self, inputs, training = False):
        self.mean = B.mean(inputs, axis = -1, keepdims = True)
        self.std  = B.std(inputs,  axis = -1, keepdims = True)

        self.input_mean = inputs - self.mean
        self.inv_stddev = B.reciprocal(self.std + self.eps)
        self.input_norm = self.input_mean * self.inv_stddev

        return self.input_norm * self.gamma.value + self.beta.value

    def backward(self, grad):
        dinput_norm = grad * self.gamma.value

        if self.trainable:
            self.beta.grad  = B.sum(grad, axis = 0)
            self.gamma.grad = B.sum(grad * self.input_norm, axis = 0)

        # norm = (x - mean) / (std + eps): differentiate through the mean and through the std
        dmean_term = dinput_norm - B.mean(dinput_norm, axis = -1, keepdims = True)
        dstd_term  = self.input_mean * B.mean(dinput_norm * self.input_mean, axis = -1, keepdims = True) * self.inv_stddev / self.std

        return self.inv_stddev * (dmean_term - dstd_term)


def check_eps(eps):
    # eps must be a finite real number greater than 0. Python and numpy real scalars are accepted;
    # a bool (Python or numpy) is not a numbers.Real, so it is refused with the other non-numbers.
    # The value is stored as a Python float so that it never changes the dtype of the result.
    if isinstance(eps, bool) or not isinstance(eps, numbers.Real):
        raise ValueError('eps must be a number greater than 0, got {!r}'.format(eps))

    try:
        value = float(eps)
    except OverflowError:
        value = float('inf')

    if not (0 < value < float('inf')):
        raise ValueError('eps must be a number greater than 0, got {!r}'.format(eps))

    return value


class LayerNormalization(Layer):

    """
    **Layer Normalization (last axis)**

    Normalizes every vector along the last axis of an input of rank 2 or more,
    with one gain gamma and one bias beta per feature:

        mu = mean(x),  v = mean((x - mu)^2),  n = (x - mu) / sqrt(v + eps)
        y  = gamma * n + beta

    eps is inside the square root. Unlike LayerNormalization1D, gamma and beta
    have shape (features,), so the layer works on (batch, time, features).

    References:
        [1] Layer Normalization
            * [Jimmy Lei Ba, et. al., 2016] https://arxiv.org/abs/1607.06450
            * [PDF] https://arxiv.org/pdf/1607.06450.pdf
    """

    def __init__(self, eps = 1e-5):
        self.eps = check_eps(eps)

    @property
    def output_shape(self):
        return self.input_shape

    def create_parameters(self):
        feature_shape = (self.input_shape[-1],)

        self.add_parameter('gamma', B.ones(feature_shape))
        self.add_parameter('beta',  B.zeros(feature_shape))

    def forward(self, inputs, training = False):
        mean            = B.mean(inputs, axis = -1, keepdims = True)
        self.input_mean = inputs - mean
        variance        = B.mean(self.input_mean * self.input_mean, axis = -1, keepdims = True)
        self.stddev     = B.sqrt(variance + self.eps)
        self.input_norm = self.input_mean / self.stddev

        return self.gamma.value * self.input_norm + self.beta.value

    def backward(self, grad):
        dinput_norm = grad * self.gamma.value

        if self.trainable:
            axes = tuple(range(B.ndim(grad) - 1))

            self.beta.grad  = B.sum(grad, axis = axes)
            self.gamma.grad = B.sum(grad * self.input_norm, axis = axes)

        return (dinput_norm - B.mean(dinput_norm, axis = -1, keepdims = True)
                            - self.input_norm * B.mean(dinput_norm * self.input_norm, axis = -1, keepdims = True)) / self.stddev


class RMSNorm(Layer):

    """
    **Root Mean Square Layer Normalization**

    Scales every vector along the last axis of an input of rank 2 or more by its
    root mean square, with one gain gamma per feature and no bias:

        r = sqrt(mean(x^2) + eps),  n = x / r,  y = gamma * n

    eps is inside the square root.

    References:
        [1] Root Mean Square Layer Normalization
            * [Biao Zhang, Rico Sennrich, 2019] https://arxiv.org/abs/1910.07467
            * [PDF] https://arxiv.org/pdf/1910.07467.pdf
    """

    def __init__(self, eps = 1e-6):
        self.eps = check_eps(eps)

    @property
    def output_shape(self):
        return self.input_shape

    def create_parameters(self):
        self.add_parameter('gamma', B.ones((self.input_shape[-1],)))

    def forward(self, inputs, training = False):
        self.rms        = B.sqrt(B.mean(inputs * inputs, axis = -1, keepdims = True) + self.eps)
        self.input_norm = inputs / self.rms

        return self.gamma.value * self.input_norm

    def backward(self, grad):
        dinput_norm = grad * self.gamma.value

        if self.trainable:
            axes = tuple(range(B.ndim(grad) - 1))

            self.gamma.grad = B.sum(grad * self.input_norm, axis = axes)

        return (dinput_norm - self.input_norm * B.mean(dinput_norm * self.input_norm, axis = -1, keepdims = True)) / self.rms
