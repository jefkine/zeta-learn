# -*- coding: utf-8 -*-

import numpy as np

def get_pad(padding, input_height, input_width, stride_height, stride_width, kernel_height, kernel_width):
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

def get_im2col_indices(x_shape, field_height = 3, field_width = 3, padding = ((0, 0), (0, 0)), stride = 1):

    """
    func: get_im2col_indices adapted from CS231n Stanford: http://cs231n.github.io/assignments2017/assignment2/
    copyright held by Stanford, 2017 as part of CS231n Convolutional Neural Networks for Visual Recognition
    """

    # first figure out what the size of the output should be
    N, C, H, W            = x_shape
    pad_height, pad_width = padding

    assert (H + np.sum(pad_height) - field_height) % stride == 0
    assert (W + np.sum(pad_width)  - field_height) % stride == 0

    out_height = (H + np.sum(pad_height) - field_height) / stride + 1
    out_width  = (W + np.sum(pad_width)  - field_width)  / stride + 1

    i0 = np.repeat(np.arange(field_height, dtype = 'int32'), field_width)
    i0 = np.tile(i0, C)
    i1 = stride * np.repeat(np.arange(out_height, dtype = 'int32'), out_width)
    j0 = np.tile(np.arange(field_width), field_height * C)
    j1 = stride * np.tile(np.arange(out_width, dtype = 'int32'), int(out_height))
    i  = i0.reshape(-1, 1) + i1.reshape(1, -1)
    j  = j0.reshape(-1, 1) + j1.reshape(1, -1)

    k = np.repeat(np.arange(C, dtype='int32'), field_height * field_width).reshape(-1, 1)

    return (k, i, j)

def im2col_indices(x, field_height, field_width, padding, stride = 1):

    """
    func: im2col_indices adapted from CS231n Stanford: http://cs231n.github.io/assignments2017/assignment2/
    copyright held by Stanford, 2017 as part of CS231n Convolutional Neural Networks for Visual Recognition
    """

    """ An implementation of im2col based on some fancy indexing """
    pad_height, pad_width = padding

    x_padded = np.pad(x, ((0, 0), (0, 0), pad_height, pad_width), mode = 'constant')
    k, i, j  = get_im2col_indices(x.shape, field_height, field_width, padding, stride)
    cols     = x_padded[:, k, i, j]
    C        = x.shape[1]
    cols     = cols.transpose(1, 2, 0).reshape(field_height * field_width * C, -1)

    return cols

def col2im_indices(cols, x_shape, field_height = 3, field_width = 3, padding = ((0, 0), (0, 0)), stride = 1):

    """
    func: col2im_indices adapted from CS231n Stanford: http://cs231n.github.io/assignments2017/assignment2/
    copyright held by Stanford, 2017 as part of CS231n Convolutional Neural Networks for Visual Recognition
    """

    """ An implementation of col2im based on fancy indexing and np.add.at """
    N, C, H, W            = x_shape
    pad_height, pad_width = padding
    H_padded, W_padded    = H + np.sum(pad_height), W + np.sum(pad_width)

    x_padded = np.zeros((N, C, H_padded, W_padded), dtype = cols.dtype)
    k, i, j  = get_im2col_indices(x_shape, field_height, field_width, padding, stride)

    cols_reshaped = cols.reshape(C * field_height * field_width, -1, N)
    cols_reshaped = cols_reshaped.transpose(2, 0, 1)

    np.add.at(x_padded, (slice(None), k, i, j), cols_reshaped)

    pad_size = (np.sum(pad_height)/2).astype(int)
    if pad_size == 0:
        return x_padded
    return x_padded[:, :, pad_size:-pad_size, pad_size:-pad_size]

pass


#-----------------------------------------------------------------------------#
#                 IM2COL AND COL2IM USING KERNEL OFFSET SLICES                #
#-----------------------------------------------------------------------------#

def get_window_dims(input_height, input_width, field_height, field_width, padding, strides):
    """ number of window positions along the height and width of a padded input """
    pad_height, pad_width = padding

    out_height = (input_height + int(np.sum(pad_height)) - field_height) // strides[0] + 1
    out_width  = (input_width  + int(np.sum(pad_width))  - field_width)  // strides[1] + 1

    return out_height, out_width

def pad_inputs(x, padding):
    """ zero pad the height and width of a (N, C, H, W) input. returns the input itself when there is no padding """
    (pad_top, pad_bottom), (pad_left, pad_right) = padding
    if pad_top == pad_bottom == pad_left == pad_right == 0:
        return x

    N, C, H, W = x.shape
    x_padded   = np.zeros((N, C, H + pad_top + pad_bottom, W + pad_left + pad_right), dtype = x.dtype)
    x_padded[:, :, pad_top:pad_top + H, pad_left:pad_left + W] = x

    return x_padded

def im2col(x, field_height, field_width, padding = ((0, 0), (0, 0)), strides = (1, 1)):

    """
    **im2col using one slice copy per kernel offset**

    Copies the  input into columns  with  field_height * field_width  contiguous
    slice copies  instead of fancy indexing. The rows are ordered  (channel, row
    offset, column offset) which is the same order as im2col_indices so that the
    reshaped weights can be used unchanged. The columns are ordered (sample,
    output row, output column) while im2col_indices orders them (output row,
    output column, sample).

    Args:
        x       (numpy.array): inputs of shape (N, C, H, W)
        padding (tuple): ((pad_top, pad_bottom), (pad_left, pad_right))
        strides (tuple): (stride_height, stride_width)

    Returns:
        numpy.array: columns of shape (C * field_height * field_width, N * out_height * out_width)
    """

    N, C, H, W                  = x.shape
    (pad_top, _), (pad_left, _) = padding
    stride_height, stride_width = strides
    out_height, out_width       = get_window_dims(H, W, field_height, field_width, padding, strides)

    # channels first so that every slice copy below is over contiguous memory
    x_padded = np.zeros((C, N, H + int(np.sum(padding[0])), W + int(np.sum(padding[1]))), dtype = x.dtype)
    x_padded[:, :, pad_top:pad_top + H, pad_left:pad_left + W] = x.transpose(1, 0, 2, 3)

    cols = np.empty((C, field_height, field_width, N, out_height, out_width), dtype = x.dtype)
    for i in range(field_height):
        for j in range(field_width):
            cols[:, i, j] = x_padded[:,
                                     :,
                                     i:i + stride_height * out_height:stride_height,
                                     j:j + stride_width  * out_width:stride_width]

    return cols.reshape(C * field_height * field_width, N * out_height * out_width)

def col2im(cols, x_shape, field_height, field_width, padding = ((0, 0), (0, 0)), strides = (1, 1)):

    """
    **col2im using one slice add per kernel offset**

    The inverse of im2col: adds  every column  back into  the position  it  was
    copied from. Uses field_height * field_width slice adds instead of np.add.at

    Args:
        cols    (numpy.array): columns of shape (C * field_height * field_width, N * out_height * out_width)
        x_shape (tuple): the (N, C, H, W) shape of the inputs given to im2col

    Returns:
        numpy.array: array of shape (N, C, H, W)
    """

    N, C, H, W                  = x_shape
    (pad_top, _), (pad_left, _) = padding
    stride_height, stride_width = strides
    out_height, out_width       = get_window_dims(H, W, field_height, field_width, padding, strides)

    cols     = cols.reshape(C, field_height, field_width, N, out_height, out_width)
    x_padded = np.zeros((C, N, H + int(np.sum(padding[0])), W + int(np.sum(padding[1]))), dtype = cols.dtype)

    for i in range(field_height):
        for j in range(field_width):
            x_padded[:,
                     :,
                     i:i + stride_height * out_height:stride_height,
                     j:j + stride_width  * out_width:stride_width] += cols[:, i, j]

    return np.ascontiguousarray(x_padded[:, :, pad_top:pad_top + H, pad_left:pad_left + W].transpose(1, 0, 2, 3))
