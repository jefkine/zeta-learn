import numpy as np
from ztlearn import backend as B
import pytest

from ztlearn.dl.layers import (Conv2D, ConvLoop2D, ConvToeplitzMat, MaxPooling2D, AveragePool2D, Embedding,
                               Dense, Dropout, Flatten, Reshape, UpSampling2D, BatchNormalization,
                               LayerNormalization1D)


def built(layer, shape):
    layer.build(shape)
    return layer


@pytest.mark.parametrize('padding, strides', [('valid', (1, 1)), ('same', (1, 1)), ('valid', (2, 2))])
def test_conv_loop_matches_conv2d(padding, strides):
    """ the loop version and the column version are two ways to compute the same convolution """
    rng  = np.random.RandomState(0)
    x    = rng.randn(2, 2, 7, 7)
    grad = None
    conv = built(Conv2D(filters = 3, kernel_size = (3, 3), padding = padding, strides = strides), (2, 7, 7))
    loop = built(ConvLoop2D(filters = 3, kernel_size = (3, 3), padding = padding, strides = strides), (2, 7, 7))
    loop.weights.value = conv.weights.value
    loop.bias.value    = conv.bias.value = rng.randn(3, 1)

    out_conv, out_loop = conv.forward(x), loop.forward(x)
    assert out_conv.shape == out_loop.shape
    assert np.allclose(out_conv, out_loop, atol = 1e-12)

    grad = rng.randn(*out_conv.shape)
    dx_conv, dx_loop = conv.backward(grad), loop.backward(grad)
    assert dx_conv.shape == dx_loop.shape == x.shape
    assert np.allclose(dx_conv, dx_loop, atol = 1e-12)
    assert np.allclose(conv.weights.grad, loop.weights.grad, atol = 1e-12)
    assert np.allclose(conv.bias.grad,    loop.bias.grad,    atol = 1e-12)


def test_conv_toeplitz_forward_is_weight_matrix_times_unrolled_inputs():
    """ the teaching layer multiplies the flattened weights with the unrolled inputs (its own layout, not conv2d's) """
    from ztlearn.utils import unroll_inputs
    x    = np.random.RandomState(1).randn(2, 1, 5, 5)
    toep = built(ConvToeplitzMat(filters = 2, kernel_size = (3, 3), input_shape = (1, 5, 5)), (1, 5, 5))
    out  = toep.forward(x)
    assert out.shape == (2, 2, 3, 3)

    cols     = unroll_inputs(x, 2, 1, 3, 3, 3)
    expected = (toep.weights.value.reshape(2, -1) @ cols + toep.bias.value).reshape(2, 3, 3, 2).transpose(3, 0, 1, 2)
    assert np.allclose(out, expected, atol = 1e-12)


def test_frozen_conv_sets_no_gradients():
    layer = built(Conv2D(filters = 2, kernel_size = (3, 3)), (1, 5, 5))
    layer.trainable = False
    out = layer.forward(np.ones((1, 1, 5, 5)))
    dx  = layer.backward(np.ones(out.shape))
    assert dx.shape == (1, 1, 5, 5)
    assert layer.weights.grad is None or not np.any(layer.weights.grad)


def test_pooling_layers_values_by_hand():
    x = np.arange(16, dtype = float).reshape(1, 1, 4, 4)
    mx = built(MaxPooling2D((2, 2), (2, 2)), (1, 4, 4))
    av = built(AveragePool2D((2, 2), (2, 2)), (1, 4, 4))
    assert mx.forward(x).tolist() == [[[[5., 7.], [13., 15.]]]]
    assert av.forward(x).tolist() == [[[[2.5, 4.5], [10.5, 12.5]]]]
    dx = mx.backward(np.ones((1, 1, 2, 2)))
    assert dx.sum() == 4 and dx[0, 0, 1, 1] == 1 and dx[0, 0, 0, 0] == 0
    assert np.allclose(av.backward(np.ones((1, 1, 2, 2))), 0.25)


def test_embedding_forward_backward():
    layer = built(Embedding(4, 2, input_length = 3), (3,))
    ids   = np.array([[0, 2, 2]])
    out   = layer.forward(ids)
    assert np.array_equal(out[0, 1], layer.weights.value[2])
    dx = layer.backward(np.ones((1, 3, 2)))
    assert layer.weights.grad.tolist() == [[1., 1.], [0., 0.], [2., 2.], [0., 0.]]
    assert dx.shape == (1, 3)


def test_embedding_accepts_float_indices():
    layer = built(Embedding(4, 2, input_length = 2), (2,))
    out   = layer.forward(np.array([[1.0, 3.0]]))
    assert np.array_equal(out[0, 1], layer.weights.value[3])


def test_dense_gradients_by_hand():
    layer = built(Dense(2, input_shape = (3,)), (3,))
    x = np.array([[1., 2., 3.], [4., 5., 6.]])
    layer.forward(x)
    g = np.array([[1., 0.], [0., 1.]])
    dx = layer.backward(g)
    assert np.allclose(layer.weights.grad, [[1., 4.], [2., 5.], [3., 6.]])
    assert np.allclose(layer.bias.grad, [[1., 1.]])
    assert np.allclose(dx, g @ layer.weights.value.T)


def test_dropout_keeps_dtype_and_scale():
    B.seed(0)
    layer = Dropout(0.5)
    x   = np.ones((50, 50), dtype = 'float32')
    out = layer.forward(x, True)
    assert out.dtype == np.float32
    assert set(np.unique(out).tolist()) <= {0.0, 2.0}
    assert np.array_equal(layer.backward(np.ones_like(x)), layer.mask)
    assert layer.forward(x, False) is x


def test_shape_layers_round_trip():
    x = np.arange(2 * 3 * 4 * 4, dtype = float).reshape(2, 3, 4, 4)
    flat = Flatten(input_shape = (3, 4, 4))
    assert flat.output_shape == (48,)
    assert flat.forward(x).shape == (2, 48)
    assert flat.backward(np.zeros((2, 48))).shape == x.shape
    rs = Reshape((3, 16), input_shape = (3, 4, 4))
    assert rs.forward(x).shape == (2, 3, 16)
    up = UpSampling2D((2, 2), input_shape = (3, 4, 4))
    out = up.forward(x)
    assert out.shape == (2, 3, 8, 8) and out[0, 0, 1, 1] == x[0, 0, 0, 0]
    assert np.allclose(up.backward(np.ones(out.shape)), 4.0)


def test_batch_norm_normalises_and_gradient_sums_to_zero():
    rng = np.random.RandomState(0)
    for shape, features in (((8, 3), 3), ((4, 3, 2, 2), 3)):
        layer = built(BatchNormalization(), (features,))
        x   = rng.randn(*shape) * 3 + 1
        out = layer.forward(x, True)
        axes = (0,) if x.ndim == 2 else (0, 2, 3)
        assert np.allclose(out.mean(axis = axes), 0, atol = 1e-12)
        dx = layer.backward(rng.randn(*shape))
        assert np.allclose(dx.sum(axis = axes), 0, atol = 1e-10)


def test_layer_norm_rows_are_standardised():
    layer = built(LayerNormalization1D(), (5,))
    x   = np.random.RandomState(2).randn(4, 5) * 2 + 3
    out = layer.forward(x, True)
    assert np.allclose(out.mean(axis = -1), 0, atol = 1e-12)
    assert layer.backward(np.ones_like(x)).shape == x.shape
