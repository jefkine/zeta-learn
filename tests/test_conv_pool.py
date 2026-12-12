# -*- coding: utf-8 -*-

"""
Tests for the slice based im2col, col2im, Conv2D and pooling code.

The fancy indexing helpers im2col_indices and col2im_indices are kept in the
library and are used here as the reference implementation. Gradients are also
checked against central finite differences.

Run with: .venv/bin/python -m pytest tests
"""

import numpy as np
import pytest

from ztlearn.optimizers import SGD
from ztlearn.utils import get_pad
from ztlearn.utils import im2col, col2im
from ztlearn.utils import im2col_indices, col2im_indices
from ztlearn.dl.layers import Conv2D, MaxPooling2D, AveragePool2D, Dropout


def reorder_cols(cols, num, out_height, out_width):
    """ im2col_indices columns ordered (row, column, sample) to the im2col order (sample, row, column) """
    return cols.reshape(-1, out_height, out_width, num).transpose(0, 3, 1, 2).reshape(cols.shape[0], -1)


def numerical_grad(func, x, eps = 1e-6):
    grad = np.zeros_like(x)
    flat, flat_grad = x.reshape(-1), grad.reshape(-1)
    for idx in range(flat.size):
        keep = flat[idx]
        flat[idx] = keep + eps; plus  = func()
        flat[idx] = keep - eps; minus = func()
        flat[idx] = keep
        flat_grad[idx] = (plus - minus) / (2 * eps)
    return grad


def make_conv(filters, kernel_size, input_shape, strides, padding, trainable = False):
    layer = Conv2D(filters = filters, kernel_size = kernel_size, input_shape = input_shape, strides = strides, padding = padding)
    layer.weight_initializer = 'he_uniform'
    layer.weight_optimizer   = SGD(lr = 1., decay_lr = False)
    layer.prep_layer()
    layer.bias      = np.random.default_rng(1).standard_normal(layer.bias.shape)
    layer.trainable = trainable
    return layer


#-----------------------------------------------------------------------------#
#                             IM2COL AND COL2IM                               #
#-----------------------------------------------------------------------------#

@pytest.mark.parametrize('shape, kernel, padding', [
    ((3, 2, 6, 6), (3, 3), 'valid'),
    ((3, 2, 6, 6), (3, 3), 'same'),
    ((2, 3, 8, 7), (5, 5), 'same'),
    ((4, 1, 5, 5), (1, 1), 'valid'),
])
def test_im2col_and_col2im_match_the_fancy_indexing_reference(shape, kernel, padding):
    rng = np.random.default_rng(0)
    x   = rng.standard_normal(shape)
    pad = get_pad(padding, shape[2], shape[3], 1, 1, kernel[0], kernel[1])

    out_height = shape[2] + sum(pad[0]) - kernel[0] + 1
    out_width  = shape[3] + sum(pad[1]) - kernel[1] + 1

    reference = im2col_indices(x, kernel[0], kernel[1], padding = pad, stride = 1)
    cols      = im2col(x, kernel[0], kernel[1], padding = pad, strides = (1, 1))
    assert np.array_equal(cols, reorder_cols(reference, shape[0], out_height, out_width))

    dcols_ref = rng.standard_normal(reference.shape)
    dcols     = reorder_cols(dcols_ref, shape[0], out_height, out_width)
    assert np.allclose(col2im(dcols, shape, kernel[0], kernel[1], padding = pad, strides = (1, 1)),
                       col2im_indices(dcols_ref, shape, kernel[0], kernel[1], padding = pad, stride = 1))


@pytest.mark.parametrize('strides', [(1, 1), (2, 2), (2, 1), (3, 2)])
def test_col2im_is_the_adjoint_of_im2col(strides):
    rng   = np.random.default_rng(0)
    shape = (2, 3, 9, 8)
    pad   = ((1, 2), (0, 1))
    x     = rng.standard_normal(shape)
    cols  = im2col(x, 3, 2, padding = pad, strides = strides)
    y     = rng.standard_normal(cols.shape)

    # <im2col(x), y> == <x, col2im(y)> holds only when col2im adds every column back where im2col read it
    assert np.isclose(np.sum(cols * y), np.sum(x * col2im(y, shape, 3, 2, padding = pad, strides = strides)))


def test_im2col_and_col2im_keep_the_input_dtype():
    x    = np.ones((2, 3, 6, 6), dtype = np.float32)
    cols = im2col(x, 3, 3, padding = ((1, 1), (1, 1)))
    assert cols.dtype == np.float32
    assert col2im(cols, x.shape, 3, 3, padding = ((1, 1), (1, 1))).dtype == np.float32


#-----------------------------------------------------------------------------#
#                                  CONV2D                                     #
#-----------------------------------------------------------------------------#

@pytest.mark.parametrize('padding', ['valid', 'same'])
def test_conv2d_matches_the_fancy_indexing_reference(padding):
    rng   = np.random.default_rng(0)
    x     = rng.standard_normal((4, 3, 8, 8))
    layer = make_conv(5, (3, 3), (3, 8, 8), (1, 1), padding)
    pad   = get_pad(padding, 8, 8, 1, 1, 3, 3)

    output = layer.pass_forward(x)
    _, filters, out_height, out_width = output.shape

    weight_col = layer.weights.reshape(filters, -1)
    input_col  = im2col_indices(x, 3, 3, padding = pad, stride = 1)
    reference  = (weight_col @ input_col + layer.bias).reshape(filters, out_height, out_width, 4).transpose(3, 0, 1, 2)
    assert np.allclose(output, reference)

    grad       = rng.standard_normal(output.shape)
    dinput_col = weight_col.T @ grad.transpose(1, 2, 3, 0).reshape(filters, -1)
    assert np.allclose(layer.pass_backward(grad, 0, 1, 4), col2im_indices(dinput_col, x.shape, 3, 3, padding = pad, stride = 1))


@pytest.mark.parametrize('kernel, strides, padding, size', [
    ((3, 3), (1, 1), 'same',  6),
    ((3, 3), (1, 1), 'valid', 6),
    ((3, 3), (2, 2), 'valid', 7),
    ((2, 2), (2, 2), 'valid', 6),
    ((3, 3), (2, 2), 'same',  6),
])
def test_conv2d_gradients_match_finite_differences(kernel, strides, padding, size):
    rng   = np.random.default_rng(0)
    x     = rng.standard_normal((2, 2, size, size))
    layer = make_conv(3, kernel, (2, size, size), strides, padding, trainable = True)

    # read before the forward pass: Conv2D.pass_forward replaces input_shape with the batch shape
    output_shape = layer.output_shape

    output = layer.pass_forward(x)
    assert output.shape[1:] == output_shape

    probe = rng.standard_normal(output.shape)
    loss  = lambda: np.sum(layer.pass_forward(x) * probe)

    expected_dinputs  = numerical_grad(loss, x)
    expected_dweights = numerical_grad(loss, layer.weights)
    expected_dbias    = numerical_grad(loss, layer.bias)

    # SGD with lr = 1 and no decay: the weights move by exactly their gradient
    layer.pass_forward(x)
    weights, bias = layer.weights.copy(), layer.bias.copy()
    layer.pass_backward(probe, 0, 1, 2)
    assert np.allclose(weights - layer.weights, expected_dweights, atol = 1e-5)
    assert np.allclose(bias - layer.bias, expected_dbias, atol = 1e-5)

    # the gradient for the inputs, with the weights frozen
    layer.weights, layer.bias, layer.trainable = weights, bias, False
    layer.pass_forward(x)
    assert np.allclose(layer.pass_backward(probe, 0, 1, 2), expected_dinputs, atol = 1e-5)


#-----------------------------------------------------------------------------#
#                                  POOLING                                    #
#-----------------------------------------------------------------------------#

def reference_pool(x, grad, pool, stride, kind):
    """ the im2col based pooling this library used before the slice based version """
    num, depth, height, width = x.shape
    out_height = (height - pool) // stride + 1
    out_width  = (width  - pool) // stride + 1
    no_pad     = ((0, 0), (0, 0))

    input_col = im2col_indices(x.reshape(num * depth, 1, height, width), pool, pool, padding = no_pad, stride = stride)
    grad_col  = grad.transpose(2, 3, 0, 1).ravel()
    d_col     = np.zeros_like(input_col)

    if kind == 'max':
        max_id = np.argmax(input_col, axis = 0)
        output = input_col[max_id, range(max_id.size)]
        d_col[max_id, range(grad_col.size)] = grad_col
    else:
        output   = np.mean(input_col, axis = 0)
        d_col[:] = grad_col / d_col.shape[0]

    output  = output.reshape(out_height, out_width, num, depth).transpose(2, 3, 0, 1)
    dinputs = col2im_indices(d_col, (num * depth, 1, height, width), pool, pool, padding = no_pad, stride = stride)

    return output, dinputs.reshape(x.shape)


@pytest.mark.parametrize('layer_type, kind', [(MaxPooling2D, 'max'), (AveragePool2D, 'average')])
@pytest.mark.parametrize('pool, stride', [(2, 1), (2, 2), (3, 1), (3, 3), (3, 2)])
def test_pooling_matches_the_im2col_reference(layer_type, kind, pool, stride):
    rng  = np.random.default_rng(0)
    size = 9 if (pool, stride) != (2, 2) else 8
    x    = rng.standard_normal((3, 2, size, size))

    layer = layer_type(pool_size = (pool, pool), strides = (stride, stride))
    layer.input_shape = (2, size, size)

    output = layer.pass_forward(x)
    assert output.shape[1:] == layer.output_shape

    grad = rng.standard_normal(output.shape)
    expected_output, expected_dinputs = reference_pool(x, grad, pool, stride, kind)

    assert np.allclose(output, expected_output)
    assert np.allclose(layer.pass_backward(grad, 0, 1, 3), expected_dinputs)


def test_max_pooling_sends_a_tied_gradient_to_the_first_maximum_only():
    x     = np.ones((1, 1, 2, 2))
    layer = MaxPooling2D(pool_size = (2, 2), strides = (1, 1))
    layer.input_shape = (1, 2, 2)

    assert layer.pass_forward(x).tolist() == [[[[1.]]]]
    assert layer.pass_backward(np.full((1, 1, 1, 1), 5.), 0, 1, 1).tolist() == [[[[5., 0.], [0., 0.]]]]


@pytest.mark.parametrize('layer_type', [MaxPooling2D, AveragePool2D])
def test_pooling_with_same_padding_matches_finite_differences(layer_type):
    rng   = np.random.default_rng(0)
    x     = rng.standard_normal((2, 2, 6, 6))
    layer = layer_type(pool_size = (3, 3), strides = (1, 1), padding = 'same')
    layer.input_shape = (2, 6, 6)

    output = layer.pass_forward(x)
    assert output.shape == (2, 2, 6, 6)

    probe = rng.standard_normal(output.shape)
    assert np.allclose(layer.pass_backward(probe, 0, 1, 2),
                       numerical_grad(lambda: np.sum(layer.pass_forward(x) * probe), x),
                       atol = 1e-5)


@pytest.mark.parametrize('layer_type', [MaxPooling2D, AveragePool2D])
def test_pooling_keeps_the_input_dtype(layer_type):
    x     = np.random.default_rng(0).standard_normal((2, 2, 6, 6)).astype(np.float32)
    layer = layer_type(pool_size = (2, 2), strides = (2, 2))
    layer.input_shape = (2, 6, 6)

    output = layer.pass_forward(x)
    assert output.dtype == np.float32
    assert layer.pass_backward(np.ones_like(output), 0, 1, 2).dtype == np.float32


#-----------------------------------------------------------------------------#
#                                  DROPOUT                                    #
#-----------------------------------------------------------------------------#

def test_dropout_mask_keeps_the_expected_share_and_rescales():
    np.random.seed(0)
    x     = np.ones((200, 500), dtype = np.float32)
    layer = Dropout(0.25)

    output = layer.pass_forward(x, train_mode = True)
    assert output.dtype == np.float32
    assert set(np.unique(output).tolist()) == {0., np.float32(1 / 0.75).item()}
    assert abs(np.mean(output != 0) - 0.75) < 0.01
    assert np.array_equal(layer.pass_backward(x, 0, 1, 200), output)
