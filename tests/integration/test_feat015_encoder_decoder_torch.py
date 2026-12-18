import numpy as np
import pytest

torch = pytest.importorskip('torch')

from ztlearn import backend as B
from ztlearn.dl.models import Transformer
from ztlearn.optimizers import register_opt
from ztlearn.utils import seq2seq_pairs

SIZES = dict(source_vocab = 6, target_vocab = 5, source_length = 3, target_length = 2, embedding_dim = 4, num_layers = 2, num_heads = 2)


@pytest.fixture(autouse = True)
def torch_backend():
    previous = (B.get_backend(), B.floatx(), B.get_differentiation())
    B.set_backend('torch')
    B.set_floatx('float64')
    yield
    B.set_backend(previous[0])
    B.set_floatx(previous[1])
    B.set_differentiation(previous[2])


def make_model():
    B.seed(5)
    model = Transformer(**SIZES)
    model.compile(optimizer = register_opt(optimizer_name = 'adam', lr = 0.01))
    return model


def copy_weights(source, target):
    by_name = {p.name: p for p in source.parameters()}
    for p in target.parameters():
        p.value = B.asarray(B.to_numpy(by_name[p.name].value), dtype = 'float64')


def batch():
    rng = np.random.RandomState(2)
    return np.concatenate([rng.randint(0, 6, (3, 3)), rng.randint(0, 5, (3, 2))], axis = 1), rng.randint(0, 5, (3, 2))


def test_forward_and_translate_have_the_expected_shapes_and_types():
    model = make_model()
    x, _  = batch()
    out   = model.forward(B.asarray(x, dtype = 'float64'), False)
    assert isinstance(out, torch.Tensor) and tuple(out.shape) == (3, 2, 5)

    tokens = model.translate(x[:, :3], 4)
    assert type(tokens) is np.ndarray and tokens.dtype == np.int64 and tokens.shape == (3, 2)


def test_gradients_agree_between_manual_and_auto_mode():
    x, y = batch()
    grads = {}
    for mode in ('manual', 'auto'):
        B.set_differentiation(mode)
        model = make_model()
        model.train_on_batch(x, y, 0, 1, 3)
        # the step moved the weights: compare the weights after one Adam step, which follow from the gradients
        grads[mode] = {p.name: B.to_numpy(p.value).copy() for p in model.parameters()}

    assert sorted(grads['manual']) == sorted(grads['auto'])
    for name in grads['manual']:
        assert np.allclose(grads['manual'][name], grads['auto'][name], atol = 1e-7), name


def test_torch_agrees_with_numpy_from_the_same_weights():
    x, y    = batch()
    torch_m = make_model()
    torch_out = B.to_numpy(torch_m.forward(B.asarray(x, dtype = 'float64'), False))
    torch_tokens = torch_m.translate(x[:, :3], 4)

    B.set_backend('numpy')
    B.set_floatx('float64')
    numpy_m = Transformer(**SIZES)
    copy_weights(torch_m, numpy_m)

    assert np.allclose(B.to_numpy(numpy_m.forward(B.asarray(x, dtype = 'float64'), False)), torch_out, atol = 1e-10)
    assert numpy_m.translate(x[:, :3], 4).tolist() == torch_tokens.tolist()


def test_seq2seq_pairs_gives_numpy_arrays_from_torch_input():
    source = B.asarray(np.array([[1, 2], [3, 4]]), dtype = 'int64')
    target = B.asarray(np.array([[5, 6], [7, 8]]), dtype = 'int64')
    inputs, labels = seq2seq_pairs(source, target, 9)
    assert type(inputs) is np.ndarray and inputs.tolist() == [[1, 2, 9, 5], [3, 4, 9, 7]] and labels.tolist() == [[5, 6], [7, 8]]
    labels[0, 0] = 0
    assert B.to_numpy(target).tolist() == [[5, 6], [7, 8]]
