# -*- coding: utf-8 -*-

import numpy as np

from .base import Layer
from ztlearn.utils import get_pad
from ztlearn.utils import pad_inputs
from ztlearn.utils import get_window_dims
from ztlearn.utils import get_output_dims


class Pool(Layer):

    def __init__(self, pool_size = (2, 2), strides = (1, 1), padding = 'valid'):
        self.pool_size = pool_size
        self.strides   = strides
        self.padding   = padding

        self.is_trainable = True

    @property
    def trainable(self):
        return self.is_trainable

    @trainable.setter
    def trainable(self, is_trainable):
        self.is_trainable = is_trainable

    @property
    def output_shape(self):
        input_channels, input_height, input_width = self.input_shape

        self.pad_height, self.pad_width = get_pad(self.padding,
                                                                input_height,
                                                                input_width,
                                                                self.strides[0],
                                                                self.strides[1],
                                                                self.pool_size[0],
                                                                self.pool_size[1])

        output_height, output_width = get_output_dims(input_height, input_width, self.pool_size, self.strides, self.padding)

        assert output_height % 1 == 0
        assert output_width % 1  == 0

        return input_channels, int(output_height), int(output_width)

    def prep_layer(self): pass

    def window_slices(self):
        """ one (row, column) slice pair per pool offset. each pair selects the element at that offset in every window """
        stride_height, stride_width = self.strides

        for i in range(self.pool_size[0]):
            for j in range(self.pool_size[1]):
                yield (slice(i, i + stride_height * self.output_height, stride_height),
                       slice(j, j + stride_width  * self.output_width,  stride_width))

    def pass_forward(self, inputs, train_mode = True, **kwargs):
        input_num, input_depth, input_height, input_width = inputs.shape
        self.inputs = inputs

        self.pad = get_pad(self.padding,
                                         input_height,
                                         input_width,
                                         self.strides[0],
                                         self.strides[1],
                                         self.pool_size[0],
                                         self.pool_size[1])

        pad_height, pad_width = self.pad

        assert (input_height + np.sum(pad_height) - self.pool_size[0]) % self.strides[0] == 0, 'Invalid height'
        assert (input_width  + np.sum(pad_width)  - self.pool_size[1]) % self.strides[1] == 0, 'Invalid width'

        self.output_height, self.output_width = get_window_dims(input_height,
                                                                              input_width,
                                                                              self.pool_size[0],
                                                                              self.pool_size[1],
                                                                              self.pad,
                                                                              self.strides)

        self.inputs_padded = pad_inputs(inputs, self.pad)

        return self.pool_forward(self.inputs_padded)

    def pass_backward(self, grad, epoch_num, batch_num, batch_size):
        input_num, input_depth, input_height, input_width = self.inputs.shape
        (pad_top, _), (pad_left, _)                       = self.pad

        d_inputs_padded = self.pool_backward(np.zeros_like(self.inputs_padded), grad)

        return d_inputs_padded[:, :, pad_top:pad_top + input_height, pad_left:pad_left + input_width]


class MaxPooling2D(Pool):

    def __init__(self, pool_size = (2, 2), strides = (1, 1), padding = 'valid'):
        super(MaxPooling2D, self).__init__(pool_size, strides, padding)

    def pool_forward(self, inputs_padded):
        self.output = None
        for rows, cols in self.window_slices():
            window_elems = inputs_padded[:, :, rows, cols]
            if self.output is None:
                self.output = window_elems.copy()
            else:
                np.maximum(self.output, window_elems, out = self.output)

        return self.output

    def pool_backward(self, d_inputs_padded, grad):
        # the gradient of each window goes to its first maximum, in row then column order
        routed = np.zeros(grad.shape, dtype = bool)
        for rows, cols in self.window_slices():
            is_max  = self.inputs_padded[:, :, rows, cols] == self.output
            is_max &= ~routed
            routed |= is_max

            d_inputs_padded[:, :, rows, cols] += is_max * grad

        return d_inputs_padded


class AveragePool2D(Pool):

    def __init__(self, pool_size = (2, 2), strides = (1, 1), padding = 'valid'):
        super(AveragePool2D, self).__init__(pool_size, strides, padding)

    def pool_forward(self, inputs_padded):
        output = None
        for rows, cols in self.window_slices():
            window_elems = inputs_padded[:, :, rows, cols]
            if output is None:
                output = window_elems.copy()
            else:
                output += window_elems

        output /= (self.pool_size[0] * self.pool_size[1])

        return output

    def pool_backward(self, d_inputs_padded, grad):
        grad_share = grad / (self.pool_size[0] * self.pool_size[1])
        for rows, cols in self.window_slices():
            d_inputs_padded[:, :, rows, cols] += grad_share

        return d_inputs_padded
