# -*- coding: utf-8 -*-

import numpy as np

from .base import Layer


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

        self.add_parameter('gamma', np.ones(feature_shape))
        self.add_parameter('beta',  np.zeros(feature_shape))

        self.running_var  = None
        self.running_mean = None

    def reduce_axes(self, inputs):
        return (0,) if inputs.ndim == 2 else (0, 2, 3)

    def broadcast(self, vector, inputs):
        """ reshape a per feature (channel) vector so that it broadcasts against inputs """
        return vector if inputs.ndim == 2 else vector.reshape(1, -1, 1, 1)

    def forward(self, inputs, training = False):
        axes = self.reduce_axes(inputs)

        if self.running_var is None:
            self.running_var = np.var(inputs, axis = axes)

        if self.running_mean is None:
            self.running_mean = np.mean(inputs, axis = axes)

        self.batch_stats = bool(training and self.trainable)
        if self.batch_stats:
            self.var  = np.var(inputs, axis = axes)
            self.mean = np.mean(inputs, axis = axes)

            self.running_var  = self.momentum * self.running_var  + (1 - self.momentum) * self.var
            self.running_mean = self.momentum * self.running_mean + (1 - self.momentum) * self.mean
        else:
            self.var  = self.running_var
            self.mean = self.running_mean

        self.input_mean = inputs - self.broadcast(self.mean, inputs)
        self.inv_stddev = self.broadcast(np.reciprocal(np.sqrt(self.var + self.eps)), inputs)
        self.input_norm = self.input_mean * self.inv_stddev

        return self.broadcast(self.gamma.value, inputs) * self.input_norm + self.broadcast(self.beta.value, inputs)

    def backward(self, grad):
        axes        = self.reduce_axes(grad)
        dinput_norm = grad * self.broadcast(self.gamma.value, grad)

        if self.trainable:
            self.beta.grad  = np.sum(grad, axis = axes)
            self.gamma.grad = np.sum(grad * self.input_norm, axis = axes)

        if not self.batch_stats:
            # inference statistics are constants
            return dinput_norm * self.inv_stddev

        count = grad.size // self.gamma.value.size

        return self.inv_stddev * (dinput_norm - np.sum(dinput_norm, axis = axes, keepdims = True) / count
                                              - self.input_norm * np.sum(dinput_norm * self.input_norm, axis = axes, keepdims = True) / count)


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
        self.add_parameter('gamma', np.ones(self.input_shape)) # * 0.2 (reduce gamma to 0.2 incase of NaNs)
        self.add_parameter('beta',  np.zeros(self.input_shape))

    def forward(self, inputs, training = False):
        self.mean = np.mean(inputs, axis = -1, keepdims = True)
        self.std  = np.std(inputs,  axis = -1, keepdims = True)

        self.input_mean = inputs - self.mean
        self.inv_stddev = np.reciprocal(self.std + self.eps)
        self.input_norm = self.input_mean * self.inv_stddev

        return self.input_norm * self.gamma.value + self.beta.value

    def backward(self, grad):
        dinput_norm = grad * self.gamma.value

        if self.trainable:
            self.beta.grad  = np.sum(grad, axis = 0)
            self.gamma.grad = np.sum(grad * self.input_norm, axis = 0)

        # norm = (x - mean) / (std + eps): differentiate through the mean and through the std
        dmean_term = dinput_norm - np.mean(dinput_norm, axis = -1, keepdims = True)
        dstd_term  = self.input_mean * np.mean(dinput_norm * self.input_mean, axis = -1, keepdims = True) * self.inv_stddev / self.std

        return self.inv_stddev * (dmean_term - dstd_term)
