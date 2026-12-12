# -*- coding: utf-8 -*-

import numpy as np

from .base import Layer
from ztlearn.activations import ActivationFunction as activation


class Activation(Layer):

    def __init__(self, function_name, input_shape = None, **kwargs):
        self.input_shape     = input_shape
        self.activation_name = function_name

        allowed_kwargs = {'alpha'}
        for kwrd in kwargs:
            if kwrd not in allowed_kwargs:
                raise TypeError('Unexpected keyword argument passed to activation: ' + str(kwrd))

        self.activation_func = activation(self.activation_name, kwargs)

    @property
    def layer_name(self):
        return "Activation: {}".format(" ".join(self.activation_name.upper().split("_")))

    def forward(self, input_signal, training = False):
        self.input_signal = input_signal
        return self.activation_func.forward(input_signal)

    def backward(self, grad):
        return self.activation_func.backward(self.input_signal, grad)


class Dense(Layer):

    def __init__(self, units, activation = None, input_shape = None):
        self.units       = units
        self.activation  = activation
        self.input_shape = input_shape

        self.init_method = None

    @property
    def weight_initializer(self):
        return self.init_method

    @weight_initializer.setter
    def weight_initializer(self, init_method):
        self.init_method = init_method

    @property
    def layer_activation(self):
        return self.activation

    @layer_activation.setter
    def layer_activation(self, activation):
        self.activation = activation

    @property
    def output_shape(self):
        return (self.units,)

    def create_parameters(self):
        self.kernel_shape = (self.input_shape[0], self.units)
        self.add_parameter('weights', self.initial_weights(self.kernel_shape))
        self.add_parameter('bias', np.zeros((1, self.units)))

    def forward(self, inputs, training = False):
        self.inputs = inputs

        return inputs @ self.weights.value + self.bias.value

    def backward(self, grad):
        if self.trainable:
            self.weights.grad = self.inputs.T @ grad
            self.bias.grad    = np.sum(grad, axis = 0, keepdims = True)

        return grad @ self.weights.value.T


class Dropout(Layer):

    def __init__(self, drop = 0.5):
        self.drop = drop
        self.mask = None

    def forward(self, inputs, training = False):
        self.mask = None

        if training and 0. < self.drop < 1.:
            keep_prob = (1 - self.drop)
            # a uniform draw compared to keep_prob is the same bernoulli mask as np.random.binomial, drawn faster
            self.mask = (np.random.random(inputs.shape) < keep_prob).astype(inputs.dtype) / keep_prob
            return inputs * self.mask

        return inputs

    def backward(self, grad):
        if self.mask is None:
            return grad

        return grad * self.mask


class Flatten(Layer):

    def __init__(self, input_shape = None):
        self.input_shape = input_shape
        self.prev_shape  = None

    @property
    def output_shape(self):
        return (int(np.prod(self.input_shape)),)

    def forward(self, inputs, training = False):
        self.prev_shape = inputs.shape
        return np.reshape(inputs, (inputs.shape[0], -1))

    def backward(self, grad):
        return np.reshape(grad, self.prev_shape)


class UpSampling2D(Layer):

    def __init__(self, size = (2, 2), input_shape = None):
        self.h_scale, self.w_scale = size[0], size[1]
        self.input_shape           = input_shape
        self.prev_shape            = None

    @property
    def output_shape(self):
        input_depth, input_height, input_width = self.input_shape
        return input_depth, self.h_scale * input_height, self.w_scale * input_width

    def forward(self, inputs, training = False):
        self.prev_shape = inputs.shape
        return np.repeat(np.repeat(inputs, self.h_scale, axis = 2), self.w_scale, axis = 3)

    def backward(self, grad):
        batch, depth, height, width = self.prev_shape
        blocks = grad.reshape(batch, depth, height, self.h_scale, width, self.w_scale)

        # every input element feeds an h_scale x w_scale block of the output: sum its gradient
        return blocks.sum(axis = (3, 5))


class Reshape(Layer):

    def __init__(self, target_shape, input_shape = None):
        self.target_shape = target_shape
        self.input_shape  = input_shape
        self.prev_shape   = None

    @property
    def output_shape(self):
        return self.target_shape

    def forward(self, inputs, training = False):
        self.prev_shape = inputs.shape
        return np.reshape(inputs, (inputs.shape[0],) + self.target_shape)

    def backward(self, grad):
        return np.reshape(grad, self.prev_shape)
