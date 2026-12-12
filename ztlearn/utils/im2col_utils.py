# -*- coding: utf-8 -*-

from ztlearn import backend as B
from ztlearn.backend import reference

# the fancy indexing versions live in the backend test reference
get_im2col_indices = reference.get_im2col_indices
im2col_indices     = reference.im2col_indices
col2im_indices     = reference.col2im_indices

def get_pad(padding, input_height, input_width, stride_height, stride_width, kernel_height, kernel_width):
    """ ((pad_top, pad_bottom), (pad_left, pad_right)) for the padding type 'valid' or 'same' """
    return B.get_pad(padding, input_height, input_width, stride_height, stride_width, kernel_height, kernel_width)

def get_window_dims(input_height, input_width, field_height, field_width, padding, strides):
    """ number of window positions along the height and width of a padded input """
    return B.get_window_dims(input_height, input_width, field_height, field_width, padding, strides)

def pad_inputs(x, padding):
    """ zero pad the height and width of a (N, C, H, W) input. returns the input itself when there is no padding """
    (pad_top, pad_bottom), (pad_left, pad_right) = padding
    if pad_top == pad_bottom == pad_left == pad_right == 0:
        return x

    return B.pad(x, ((0, 0), (0, 0), (pad_top, pad_bottom), (pad_left, pad_right)))

def im2col(x, field_height, field_width, padding = ((0, 0), (0, 0)), strides = (1, 1)):
    """ slice based im2col of the backend: columns of shape (C * field_height * field_width, N * out_height * out_width) """
    return B.im2col(x, field_height, field_width, padding = padding, strides = strides)

def col2im(cols, x_shape, field_height, field_width, padding = ((0, 0), (0, 0)), strides = (1, 1)):
    """ slice based col2im of the backend: the inverse of im2col, array of shape (N, C, H, W) """
    return B.col2im(cols, x_shape, field_height, field_width, padding = padding, strides = strides)
