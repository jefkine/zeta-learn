# -*- coding: utf-8 -*-

import numpy as np

from .base import Layer
from ztlearn.utils import get_pad
from ztlearn.utils import im2col
from ztlearn.utils import col2im
from ztlearn.utils import get_window_dims
from ztlearn.utils import unroll_inputs
from ztlearn.utils import im2col_indices
from ztlearn.utils import col2im_indices
from ztlearn.utils import get_output_dims


class Conv(Layer):

    def __init__(self,
                       filters     = 32,
                       kernel_size = (3, 3),
                       activation  = None,
                       input_shape = (1, 8, 8),
                       strides     = (1, 1),
                       padding     = 'valid'):

        self.filters     = filters
        self.strides     = strides
        self.padding     = padding
        self.activation  = activation
        self.kernel_size = kernel_size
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
        output_height, output_width = get_output_dims(self.input_shape[1],
                                                      self.input_shape[2],
                                                      self.kernel_size,
                                                      self.strides,
                                                      self.padding)

        return self.filters, int(output_height), int(output_width)

    def create_parameters(self):
        self.kernel_shape = (self.filters, self.input_shape[0], self.kernel_size[0], self.kernel_size[1])
        self.add_parameter('weights', self.initial_weights(self.kernel_shape))
        self.add_parameter('bias', np.zeros((self.kernel_shape[0], 1)))


class Conv2D(Conv):

    def __init__(self,
                       filters     = 32,
                       kernel_size = (3, 3),
                       activation  = None,
                       input_shape = (1, 8, 8),
                       strides     = (1, 1),
                       padding     = 'valid'):

        super(Conv2D, self).__init__(filters, kernel_size, activation, input_shape, strides, padding)

    def forward(self, inputs, training = False):
        self.filter_num, _, _, _  = self.weights.value.shape
        self.inputs               = inputs
        self.inputs_shape         = inputs.shape

        input_num, input_depth, input_height, input_width = inputs.shape

        self.pad = get_pad(self.padding,
                                         input_height,
                                         input_width,
                                         self.strides[0],
                                         self.strides[1],
                                         self.kernel_size[0],
                                         self.kernel_size[1])

        pad_height, pad_width = self.pad

        # confirm dimensions
        assert (input_height + np.sum(pad_height) - self.kernel_size[0]) % self.strides[0] == 0, 'height does not work'
        assert (input_width  + np.sum(pad_width)  - self.kernel_size[1]) % self.strides[1] == 0, 'width does not work'

        # compute output_height and output_width
        output_height, output_width = get_window_dims(input_height,
                                                                    input_width,
                                                                    self.kernel_size[0],
                                                                    self.kernel_size[1],
                                                                    self.pad,
                                                                    self.strides)

        # convert to columns: (input_depth * kernel_height * kernel_width, input_num * output_height * output_width)
        self.input_col = im2col(inputs,
                                        self.kernel_size[0],
                                        self.kernel_size[1],
                                        padding = self.pad,
                                        strides = self.strides)

        self.weight_col = self.weights.value.reshape(self.filter_num, -1)

        # calculate ouput
        output = self.weight_col @ self.input_col + self.bias.value
        output = output.reshape(self.filter_num, input_num, output_height, output_width)

        return np.ascontiguousarray(output.transpose(1, 0, 2, 3))

    def backward(self, grad):
        doutput_reshaped = grad.transpose(1, 0, 2, 3).reshape(self.filter_num, -1)

        if self.trainable:
            dbias = np.sum(grad, axis = (0, 2, 3))
            self.bias.grad = dbias.reshape(self.filter_num, -1)

            dweights = doutput_reshaped @ self.input_col.T
            self.weights.grad = dweights.reshape(self.weights.value.shape)

        dinput_col = self.weight_col.T @ doutput_reshaped

        dinputs = col2im(dinput_col,
                                     self.inputs_shape,
                                     self.kernel_size[0],
                                     self.kernel_size[1],
                                     padding = self.pad,
                                     strides = self.strides)

        return dinputs


class ConvLoop2D(Conv):

    def __init__(self,
                       filters     = 32,
                       kernel_size = (3, 3),
                       activation  = None,
                       input_shape = (1, 8, 8),
                       strides     = (1, 1),
                       padding     = 'valid'):

        super(ConvLoop2D, self).__init__(filters, kernel_size, activation, input_shape, strides, padding)

    def forward(self, inputs, training = False):
        self.filter_num, _, _, _ = self.weights.value.shape
        self.inputs              = inputs

        input_num, input_depth, input_height, input_width = inputs.shape

        self.pad = get_pad(self.padding,
                                         input_height,
                                         input_width,
                                         self.strides[0],
                                         self.strides[1],
                                         self.kernel_size[0],
                                         self.kernel_size[1])

        pad_height, pad_width = self.pad

        x_padded = np.pad(self.inputs, ((0, 0), (0, 0), pad_height, pad_width), mode = 'constant')

        # confirm dimensions
        assert (input_height + np.sum(pad_height) - self.kernel_size[0]) % self.strides[0]  == 0, 'height does not work'
        assert (input_width  + np.sum(pad_width)  - self.kernel_size[1]) % self.strides[1]  == 0, 'width does not work'

        # compute output_height and output_width
        output_height, output_width = get_window_dims(input_height,
                                                      input_width,
                                                      self.kernel_size[0],
                                                      self.kernel_size[1],
                                                      self.pad,
                                                      self.strides)

        output = np.zeros((input_num, self.filter_num, output_height, output_width))

        # convolutions
        for b in np.arange(input_num): # batch number
            for f in np.arange(self.filter_num): # filter number
                for h in np.arange(output_height): # output height
                    for w in np.arange(output_width): # output width
                        h_stride, w_stride = h * self.strides[0], w * self.strides[1]
                        x_patch            = x_padded[b, :, h_stride: h_stride + self.kernel_size[0],
                                                            w_stride: w_stride + self.kernel_size[1]]
                        output[b, f, h, w] = np.sum(x_patch * self.weights.value[f]) + self.bias.value[f, 0]

        self.x_padded = x_padded

        return output

    def backward(self, grad):
        input_num, input_depth, input_height, input_width = self.inputs.shape
        _, _, output_height, output_width                 = grad.shape

        pad_height, pad_width = self.pad

        if self.trainable:
            dweights = np.zeros(self.weights.value.shape)
            dbias    = np.zeros(self.bias.value.shape)

            # dweights and dbias, summed over the batch and the output positions
            for f in np.arange(self.filter_num): # filter number
                dbias[f, 0] = np.sum(grad[:, f])
                for h in np.arange(output_height): # output height
                    for w in np.arange(output_width): # output width
                        h_stride, w_stride = h * self.strides[0], w * self.strides[1]
                        x_patch            = self.x_padded[:, :, h_stride: h_stride + self.kernel_size[0],
                                                                 w_stride: w_stride + self.kernel_size[1]]
                        dweights[f]       += np.tensordot(grad[:, f, h, w], x_patch, axes = (0, 0))

            self.weights.grad = dweights
            self.bias.grad    = dbias

        # dinputs, accumulated on the padded input and cropped afterwards
        dpadded = np.zeros(self.x_padded.shape)
        for b in np.arange(input_num): # batch number
            for f in np.arange(self.filter_num): # filter number
                for h in np.arange(output_height): # output height
                    for w in np.arange(output_width): # output width
                        h_stride, w_stride = h * self.strides[0], w * self.strides[1]
                        dpadded[b,
                                :,
                                h_stride: h_stride + self.kernel_size[0],
                                w_stride: w_stride + self.kernel_size[1]] += self.weights.value[f] * grad[b, f, h, w]

        return dpadded[:, :, pad_height[0]: pad_height[0] + input_height, pad_width[0]: pad_width[0] + input_width]


class ConvToeplitzMat(Conv):

    def __init__(self,
                       filters     = 32,
                       kernel_size = (3, 3),
                       activation  = None,
                       input_shape = (1, 8, 8),
                       strides     = (1, 1),
                       padding     = 'valid'):

        super(ConvToeplitzMat, self).__init__(filters, kernel_size, activation, input_shape, strides, padding)

    def forward(self, inputs, training = False):
        self.filter_num, _, _, _ = self.weights.value.shape
        self.inputs              = inputs

        input_num, input_depth, input_height, input_width = inputs.shape

        pad_height, pad_width = get_pad(self.padding,
                                                      input_height,
                                                      input_width,
                                                      self.strides[0],
                                                      self.strides[1],
                                                      self.kernel_size[0],
                                                      self.kernel_size[1])

        x_padded = np.pad(self.inputs, ((0, 0), (0, 0), pad_height, pad_width), mode = 'constant')

        # confirm dimensions
        assert (input_height + np.sum(pad_height) - self.kernel_size[0]) % self.strides[0]  == 0, 'height does not work'
        assert (input_width  + np.sum(pad_width)  - self.kernel_size[1]) % self.strides[1]  == 0, 'width does not work'

        # compute output_height and output_width
        output_height, output_width = get_output_dims(input_height, input_width, self.kernel_size, self.strides, self.padding)

        output = np.zeros((input_num, self.filter_num, output_height, output_width))

        self.input_col = unroll_inputs(x_padded,
                                                 x_padded.shape[0],
                                                 x_padded.shape[1],
                                                 output_height,
                                                 output_width,
                                                 self.kernel_size[0])

        # TODO: weights need to be rearraged in a way to have a matrix
        #       multiplication with the generated toeplitz matrix
        self.weight_col = self.weights.value.reshape(self.filter_num, -1)

        # calculate ouput
        output = self.weight_col @ self.input_col + self.bias.value
        # output = np.matmul(self.weight_col, self.input_col) + self.bias.value
        output = output.reshape(self.filter_num, int(output_height), int(output_width), input_num)

        return output.transpose(3, 0, 1, 2)

    def backward(self, grad):
        raise NotImplementedError('ConvToeplitzMat has no backward pass')
