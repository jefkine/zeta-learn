import numpy as np
from ztlearn import backend as B
import pytest

from gradcheck import tensor, to_np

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
    loop.bias.value    = conv.bias.value = tensor(rng.randn(3, 1))

    out_conv, out_loop = to_np(conv.forward(tensor(x))), to_np(loop.forward(tensor(x)))
    assert out_conv.shape == out_loop.shape
    assert np.allclose(out_conv, out_loop, atol = 1e-12)

    grad = rng.randn(*out_conv.shape)
    dx_conv, dx_loop = to_np(conv.backward(tensor(grad))), to_np(loop.backward(tensor(grad)))
    assert dx_conv.shape == dx_loop.shape == x.shape
    assert np.allclose(dx_conv, dx_loop, atol = 1e-12)
    assert np.allclose(to_np(conv.weights.grad), to_np(loop.weights.grad), atol = 1e-12)
    assert np.allclose(to_np(conv.bias.grad),    to_np(loop.bias.grad),    atol = 1e-12)


def test_conv_toeplitz_forward_is_weight_matrix_times_unrolled_inputs():
    """ the teaching layer multiplies the flattened weights with the unrolled inputs (its own layout, not conv2d's) """
    from ztlearn.utils import unroll_inputs
    x    = np.random.RandomState(1).randn(2, 1, 5, 5)
    toep = built(ConvToeplitzMat(filters = 2, kernel_size = (3, 3), input_shape = (1, 5, 5)), (1, 5, 5))
    out  = to_np(toep.forward(tensor(x)))
    assert out.shape == (2, 2, 3, 3)

    cols     = to_np(unroll_inputs(tensor(x), 2, 1, 3, 3, 3))
    expected = (to_np(toep.weights.value).reshape(2, -1) @ cols + to_np(toep.bias.value)).reshape(2, 3, 3, 2).transpose(3, 0, 1, 2)
    assert np.allclose(out, expected, atol = 1e-12)


def test_frozen_conv_sets_no_gradients():
    layer = built(Conv2D(filters = 2, kernel_size = (3, 3)), (1, 5, 5))
    layer.trainable = False
    out = to_np(layer.forward(tensor(np.ones((1, 1, 5, 5)))))
    dx  = to_np(layer.backward(tensor(np.ones(out.shape))))
    assert dx.shape == (1, 1, 5, 5)
    assert layer.weights.grad is None or not np.any(to_np(layer.weights.grad))


def test_pooling_layers_values_by_hand():
    x = np.arange(16, dtype = float).reshape(1, 1, 4, 4)
    mx = built(MaxPooling2D((2, 2), (2, 2)), (1, 4, 4))
    av = built(AveragePool2D((2, 2), (2, 2)), (1, 4, 4))
    assert to_np(mx.forward(tensor(x))).tolist() == [[[[5., 7.], [13., 15.]]]]
    assert to_np(av.forward(tensor(x))).tolist() == [[[[2.5, 4.5], [10.5, 12.5]]]]
    dx = to_np(mx.backward(tensor(np.ones((1, 1, 2, 2)))))
    assert dx.sum() == 4 and dx[0, 0, 1, 1] == 1 and dx[0, 0, 0, 0] == 0
    assert np.allclose(to_np(av.backward(tensor(np.ones((1, 1, 2, 2))))), 0.25)


def test_embedding_forward_backward():
    layer = built(Embedding(4, 2, input_length = 3), (3,))
    ids   = np.array([[0, 2, 2]])
    out   = to_np(layer.forward(tensor(ids)))
    assert np.array_equal(out[0, 1], to_np(layer.weights.value)[2])
    dx = to_np(layer.backward(tensor(np.ones((1, 3, 2)))))
    assert to_np(layer.weights.grad).tolist() == [[1., 1.], [0., 0.], [2., 2.], [0., 0.]]
    assert dx.shape == (1, 3)


def test_embedding_accepts_float_indices():
    layer = built(Embedding(4, 2, input_length = 2), (2,))
    out   = to_np(layer.forward(tensor(np.array([[1.0, 3.0]]))))
    assert np.array_equal(out[0, 1], to_np(layer.weights.value)[3])


def test_dense_gradients_by_hand():
    layer = built(Dense(2, input_shape = (3,)), (3,))
    x = np.array([[1., 2., 3.], [4., 5., 6.]])
    layer.forward(tensor(x))
    g = np.array([[1., 0.], [0., 1.]])
    dx = to_np(layer.backward(tensor(g)))
    assert np.allclose(to_np(layer.weights.grad), [[1., 4.], [2., 5.], [3., 6.]])
    assert np.allclose(to_np(layer.bias.grad), [[1., 1.]])
    assert np.allclose(dx, g @ to_np(layer.weights.value).T)


def test_dropout_keeps_dtype_and_scale():
    B.seed(0)
    layer = Dropout(0.5)
    x_np = np.ones((50, 50), dtype = 'float32')
    x   = tensor(x_np)
    out = layer.forward(x, True)
    assert B.dtype(out) == 'float32'
    assert set(np.unique(to_np(out)).tolist()) <= {0.0, 2.0}
    assert np.array_equal(to_np(layer.backward(tensor(np.ones_like(x_np)))), to_np(layer.mask))
    assert layer.forward(x, False) is x


def test_shape_layers_round_trip():
    x_np = np.arange(2 * 3 * 4 * 4, dtype = float).reshape(2, 3, 4, 4)
    x = tensor(x_np)
    flat = Flatten(input_shape = (3, 4, 4))
    assert flat.output_shape == (48,)
    assert B.shape(flat.forward(x)) == (2, 48)
    assert B.shape(flat.backward(tensor(np.zeros((2, 48))))) == x_np.shape
    rs = Reshape((3, 16), input_shape = (3, 4, 4))
    assert B.shape(rs.forward(x)) == (2, 3, 16)
    up = UpSampling2D((2, 2), input_shape = (3, 4, 4))
    out = to_np(up.forward(x))
    assert out.shape == (2, 3, 8, 8) and out[0, 0, 1, 1] == x_np[0, 0, 0, 0]
    assert np.allclose(to_np(up.backward(tensor(np.ones(out.shape)))), 4.0)


def test_batch_norm_normalises_and_gradient_sums_to_zero():
    rng = np.random.RandomState(0)
    for shape, features in (((8, 3), 3), ((4, 3, 2, 2), 3)):
        layer = built(BatchNormalization(), (features,))
        x   = rng.randn(*shape) * 3 + 1
        out = to_np(layer.forward(tensor(x), True))
        axes = (0,) if x.ndim == 2 else (0, 2, 3)
        assert np.allclose(out.mean(axis = axes), 0, atol = 1e-12)
        dx = to_np(layer.backward(tensor(rng.randn(*shape))))
        assert np.allclose(dx.sum(axis = axes), 0, atol = 1e-10)


def test_layer_norm_rows_are_standardised():
    layer = built(LayerNormalization1D(), (5,))
    x   = np.random.RandomState(2).randn(4, 5) * 2 + 3
    out = to_np(layer.forward(tensor(x), True))
    assert np.allclose(out.mean(axis = -1), 0, atol = 1e-12)
    assert B.shape(layer.backward(tensor(np.ones_like(x)))) == x.shape
