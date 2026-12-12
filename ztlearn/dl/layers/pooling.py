# -*- coding: utf-8 -*-

from .base import Layer
from ztlearn import backend as B
from ztlearn.utils import get_output_dims


class Pool(Layer):

    def __init__(self, pool_size = (2, 2), strides = (1, 1), padding = 'valid'):
        self.pool_size = pool_size
        self.strides   = strides
        self.padding   = padding

    @property
    def output_shape(self):
        input_channels, input_height, input_width = self.input_shape

        output_height, output_width = get_output_dims(input_height, input_width, self.pool_size, self.strides, self.padding)

        assert output_height % 1 == 0
        assert output_width % 1  == 0

        return input_channels, int(output_height), int(output_width)


class MaxPooling2D(Pool):

    def __init__(self, pool_size = (2, 2), strides = (1, 1), padding = 'valid'):
        super(MaxPooling2D, self).__init__(pool_size, strides, padding)

    def forward(self, inputs, training = False):
        # the gradient of each window goes to its first maximum, in row then column order
        output, self.cache = B.max_pool2d_forward(inputs, self.pool_size, self.strides, self.padding)

        return output

    def backward(self, grad):
        return B.max_pool2d_backward(grad, self.cache)


class AveragePool2D(Pool):

    def __init__(self, pool_size = (2, 2), strides = (1, 1), padding = 'valid'):
        super(AveragePool2D, self).__init__(pool_size, strides, padding)

    def forward(self, inputs, training = False):
        output, self.cache = B.avg_pool2d_forward(inputs, self.pool_size, self.strides, self.padding)

        return output

    def backward(self, grad):
        return B.avg_pool2d_backward(grad, self.cache)
