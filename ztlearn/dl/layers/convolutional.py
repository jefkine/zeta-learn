# -*- coding: utf-8 -*-

from .base import Layer
from ztlearn import backend as B
from ztlearn.utils import get_pad
from ztlearn.utils import get_window_dims
from ztlearn.utils import unroll_inputs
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
        self.add_parameter('bias', B.zeros((self.kernel_shape[0], 1)))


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
        output, self.cache = B.conv2d_forward(inputs, self.weights.value, self.bias.value, self.strides, self.padding)

        return output

    def backward(self, grad):
        dinputs, dweights, dbias = B.conv2d_backward(grad, self.cache)

        if self.trainable:
            self.weights.grad = dweights
            self.bias.grad    = dbias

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

        x_padded = B.pad(self.inputs, ((0, 0), (0, 0), pad_height, pad_width), mode = 'constant')

        # confirm dimensions
        assert (input_height + sum(pad_height) - self.kernel_size[0]) % self.strides[0]  == 0, 'height does not work'
        assert (input_width  + sum(pad_width)  - self.kernel_size[1]) % self.strides[1]  == 0, 'width does not work'

        # compute output_height and output_width
        output_height, output_width = get_window_dims(input_height,
                                                      input_width,
                                                      self.kernel_size[0],
                                                      self.kernel_size[1],
                                                      self.pad,
                                                      self.strides)

        # convolutions: one value per (batch, filter, height, width), collected in this order
        output = []
        for b in range(int(input_num)): # batch number
            for f in range(int(self.filter_num)): # filter number
                for h in range(int(output_height)): # output height
                    for w in range(int(output_width)): # output width
                        h_stride, w_stride = h * self.strides[0], w * self.strides[1]
                        x_patch            = x_padded[b, :, h_stride: h_stride + self.kernel_size[0],
                                                            w_stride: w_stride + self.kernel_size[1]]
                        output.append(B.sum(x_patch * self.weights.value[f]) + self.bias.value[f, 0])

        self.x_padded = x_padded

        return B.reshape(B.stack(output), (input_num, self.filter_num, int(output_height), int(output_width)))

    def backward(self, grad):
        input_num, input_depth, input_height, input_width = self.inputs.shape
        _, _, output_height, output_width                 = grad.shape

        pad_height, pad_width = self.pad

        if self.trainable:
            dweights = []
            dbias    = []

            # dweights and dbias, summed over the batch and the output positions
            for f in range(int(self.filter_num)): # filter number
                dbias.append(B.sum(grad[:, f]))
                dweight = None
                for h in range(int(output_height)): # output height
                    for w in range(int(output_width)): # output width
                        h_stride, w_stride = h * self.strides[0], w * self.strides[1]
                        x_patch            = self.x_padded[:, :, h_stride: h_stride + self.kernel_size[0],
                                                                 w_stride: w_stride + self.kernel_size[1]]
                        term               = B.tensordot(grad[:, f, h, w], x_patch, axes = (0, 0))
                        dweight            = term if dweight is None else dweight + term
                dweights.append(dweight)

            self.weights.grad = B.stack(dweights)
            self.bias.grad    = B.copy(B.reshape(B.stack(dbias), self.bias.value.shape))

        # dinputs, accumulated on the padded input and cropped afterwards
        padded_shape = self.x_padded.shape
        dpadded      = B.zeros(padded_shape)
        for h in range(int(output_height)): # output height
            for w in range(int(output_width)): # output width
                h_stride, w_stride = h * self.strides[0], w * self.strides[1]

                # every filter adds its weights, scaled by its gradient, to the window at (h, w)
                window  = B.tensordot(grad[:, :, h, w], self.weights.value, axes = (1, 0))
                dpadded = dpadded + B.pad(window, ((0, 0),
                                                   (0, 0),
                                                   (h_stride, padded_shape[2] - h_stride - self.kernel_size[0]),
                                                   (w_stride, padded_shape[3] - w_stride - self.kernel_size[1])))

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

        x_padded = B.pad(self.inputs, ((0, 0), (0, 0), pad_height, pad_width), mode = 'constant')

        # confirm dimensions
        assert (input_height + sum(pad_height) - self.kernel_size[0]) % self.strides[0]  == 0, 'height does not work'
        assert (input_width  + sum(pad_width)  - self.kernel_size[1]) % self.strides[1]  == 0, 'width does not work'

        # compute output_height and output_width
        output_height, output_width = get_output_dims(input_height, input_width, self.kernel_size, self.strides, self.padding)

        self.input_col = unroll_inputs(x_padded,
                                                 x_padded.shape[0],
                                                 x_padded.shape[1],
                                                 output_height,
                                                 output_width,
                                                 self.kernel_size[0])

        # TODO: weights need to be rearraged in a way to have a matrix
        #       multiplication with the generated toeplitz matrix
        self.weight_col = B.reshape(self.weights.value, (self.filter_num, -1))

        # calculate ouput
        output = self.weight_col @ self.input_col + self.bias.value
        output = B.reshape(output, (self.filter_num, int(output_height), int(output_width), input_num))

        return B.transpose(output, (3, 0, 1, 2))

    def backward(self, grad):
        raise NotImplementedError('ConvToeplitzMat has no backward pass')
