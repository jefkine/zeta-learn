# -*- coding: utf-8 -*-

"""
Window geometry helpers for convolution and pooling. Plain Python on integers,
shared by every backend so that padding and output sizes are computed once.
"""

def get_pad(padding, input_height, input_width, stride_height, stride_width, kernel_height, kernel_width):
    """ ((pad_top, pad_bottom), (pad_left, pad_right)) for the padding type 'valid' or 'same' """
    if padding == 'valid':
        return (0, 0), (0, 0)

    elif padding == 'same':

        if (input_height % stride_height == 0):
          pad_along_height = max(kernel_height - stride_height, 0)
        else:
          pad_along_height = max(kernel_height - (input_height % stride_height), 0)

        if (input_width % stride_width == 0):
          pad_along_width = max(kernel_width - stride_width, 0)
        else:
          pad_along_width = max(kernel_width - (input_width % stride_width), 0)

        pad_top    = pad_along_height // 2
        pad_bottom = pad_along_height - pad_top
        pad_left   = pad_along_width // 2
        pad_right  = pad_along_width - pad_left

        return (pad_top, pad_bottom), (pad_left, pad_right)

def get_window_dims(input_height, input_width, field_height, field_width, padding, strides):
    """ number of window positions along the height and width of a padded input """
    pad_height, pad_width = padding

    out_height = (input_height + int(sum(pad_height)) - field_height) // strides[0] + 1
    out_width  = (input_width  + int(sum(pad_width))  - field_width)  // strides[1] + 1

    return out_height, out_width
