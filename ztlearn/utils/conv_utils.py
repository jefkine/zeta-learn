# -*- coding: utf-8 -*-

import math as mt

from ztlearn import backend as B

def alt_get_output_dims(input_height, input_width, kernel_size, strides, pad_height, pad_width):

    """
    FORMULA: [((W - Kernel_W + 2P) / S_W) + 1] and [((H - Kernel_H + 2P) / S_H) + 1]
    FORMULA: [((W - Pool_W + 2P)   / S_W) + 1] and [((H - Pool_H + 2P)   / S_H) + 1]
    """

    output_height = ((input_height - kernel_size[0] + sum(pad_height)) / strides[0]) + 1
    output_width  = ((input_width  - kernel_size[1] + sum(pad_width))  / strides[1]) + 1

    return output_height, output_width

def get_output_dims(input_height, input_width, kernel_size, strides, padding_type = 'valid'):

    """
    **SAME and VALID Padding**

    VALID: No padding is applied.  Assume that all  dimensions are valid so that input image
           gets fully covered by filter and stride you specified.

    SAME:  Padding is applied to input (if needed) so that input image gets fully covered by
           filter and stride you specified. For stride 1, this will ensure that output image
           size is same as input.

    References:
        [1] SAME and VALID Padding: http://bit.ly/2MtGgBM
    """

    if padding_type == 'same':
        output_height = mt.ceil(float(input_height) / float(strides[0]))
        output_width  = mt.ceil(float(input_width)  / float(strides[1]))

    if padding_type == 'valid':
        output_height = mt.ceil(float(input_height - kernel_size[0] + 1) / float(strides[0]))
        output_width  = mt.ceil(float(input_width  - kernel_size[1] + 1) / float(strides[1]))

    return output_height, output_width

# unroll for toeplitz
def unroll_inputs(padded_inputs,
                                 batch_num,
                                 filter_num,
                                 output_height,
                                 output_width,
                                 kernel_size):

    # one (batch_num, filter_num, kernel_size**2) block per window position, in (row, column) order
    unrolled_inputs = []
    for h in range(int(output_height)): # output height
        for w in range(int(output_width)): # output width
            window = padded_inputs[:batch_num, :filter_num, h:h+kernel_size, w:w+kernel_size]
            unrolled_inputs.append(B.reshape(window, (batch_num, filter_num, kernel_size**2)))

    unrolled_inputs = B.stack(unrolled_inputs, axis = 2)

    return B.reshape(unrolled_inputs, (filter_num * kernel_size**2, -1))
