import numpy as np
import pytest

torch = pytest.importorskip('torch')

from ztlearn import backend as B
from ztlearn.dl.layers import CrossAttention, DecoderBlock


@pytest.fixture(autouse = True)
def torch_backend():
    previous = (B.get_backend(), B.floatx(), B.get_differentiation())
    B.set_backend('torch')
    B.set_floatx('float64')
    yield
    B.set_backend(previous[0])
    B.set_floatx(previous[1])
    B.set_differentiation(previous[2])


def make(cls, shapes, **kwargs):
    layer = cls(2, **kwargs)
    layer.name = 'layer_1'
    layer.build(shapes)
    rng = np.random.RandomState(3)
    for p in layer.parameters():
        p.value = B.asarray(rng.uniform(-1, 1, tuple(B.shape(p.value))), dtype = 'float64')
    return layer


def numpy_run(cls, shapes, x, c, weight, **kwargs):
    """ the same layer on the numpy backend with the same weights: output, gradients of x and context, parameter gradients """
    layer = make(cls, shapes, **kwargs)
    B.set_backend('numpy')
    B.set_floatx('float64')
    other = make(cls, shapes, **kwargs)
    out   = other.forward([x, c])
    gx, gc = other.backward(weight)
    result = (out, gx, gc, {p.name: p.grad for p in other.parameters()})
    B.set_backend('torch')
    B.set_floatx('float64')
    return result


@pytest.mark.parametrize('cls, kwargs', [(CrossAttention, {}), (DecoderBlock, {}), (DecoderBlock, {'normalization': 'rms', 'causal': False})])
def test_torch_matches_numpy_and_autograd_matches_the_hand_written_backward(cls, kwargs):
    shapes = [(5, 8), (7, 6)]
    rng    = np.random.RandomState(1)
    x, c   = rng.randn(3, 5, 8), rng.randn(3, 7, 6)
    weight = rng.randn(3, 5, 8)

    want_out, want_gx, want_gc, want_grads = numpy_run(cls, shapes, x, c, weight, **kwargs)

    layer = make(cls, shapes, **kwargs)
    tx, tc = B.asarray(x, dtype = 'float64'), B.asarray(c, dtype = 'float64')
    out    = layer.forward([tx, tc])
    gx, gc = layer.backward(B.asarray(weight, dtype = 'float64'))
    assert isinstance(out, torch.Tensor) and isinstance(gx, torch.Tensor) and isinstance(gc, torch.Tensor)
    assert np.allclose(B.to_numpy(out), want_out, atol = 1e-10)
    assert np.allclose(B.to_numpy(gx), want_gx, atol = 1e-9) and np.allclose(B.to_numpy(gc), want_gc, atol = 1e-9)
    manual = {p.name: B.to_numpy(p.grad) for p in layer.parameters()}
    for name, grad in want_grads.items():
        assert np.allclose(manual[name], grad, atol = 1e-9), name

    # torch autograd through the same forward code
    tx.requires_grad_(True)
    tc.requires_grad_(True)
    for p in layer.parameters():
        p.value.requires_grad_(True)
    loss = (layer.forward([tx, tc]) * B.asarray(weight, dtype = 'float64')).sum()
    loss.backward()
    assert np.allclose(B.to_numpy(tx.grad), want_gx, atol = 1e-9) and np.allclose(B.to_numpy(tc.grad), want_gc, atol = 1e-9)
    for p in layer.parameters():
        assert np.allclose(B.to_numpy(p.value.grad), manual[p.name], atol = 1e-9), p.name


def test_torch_errors_name_the_pair_and_both_batch_sizes():
    layer = make(CrossAttention, [(5, 8), (7, 6)])
    with pytest.raises(ValueError, match = r'\[x, context\]'):
        layer.forward(B.zeros((3, 5, 8)))
    with pytest.raises(ValueError, match = '3.*4'):
        layer.forward([B.zeros((3, 5, 8)), B.zeros((4, 7, 6))])
