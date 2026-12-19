import numpy as np
import pytest

torch = pytest.importorskip('torch')

from ztlearn import backend as B
from ztlearn.dl.models import Transformer
from ztlearn.objectives import ObjectiveFunction

SIZES = dict(source_vocab = 6, target_vocab = 5, source_length = 4, target_length = 3, embedding_dim = 4, num_layers = 1, num_heads = 2, positional = 'sinusoidal')


@pytest.fixture(autouse = True)
def torch_backend():
    previous = (B.get_backend(), B.floatx(), B.get_differentiation())
    B.set_backend('torch')
    B.set_floatx('float64')
    yield
    B.set_backend(previous[0])
    B.set_floatx(previous[1])
    B.set_differentiation(previous[2])


def test_padded_source_gives_zero_weight_to_pad_positions_and_ignores_pad_values():
    B.seed(3)
    model  = Transformer(pad_token = 0, **SIZES)
    first  = np.array([[3, 1, 0, 0, 1, 2, 3]])
    logits = B.to_numpy(model.forward(B.asarray(first, dtype = 'float64'), False))
    weights = B.to_numpy(model.layers[0].encoder_layers[0].attention_weights)
    assert np.all(weights[..., 2:] == 0.0)
    # a different source of the same length 2 is the only thing the pad positions could change: they hold the pad token by definition,
    # so compare with the shorter model of the same weights
    short = Transformer(**dict(SIZES, source_length = 2), pad_token = 0)
    by_name = {p.name: p for p in model.parameters()}
    for p in short.parameters():
        p.value = B.asarray(B.to_numpy(by_name[p.name].value), dtype = 'float64')
    want = B.to_numpy(short.forward(B.asarray(np.array([[3, 1, 1, 2, 3]]), dtype = 'float64'), False))
    assert np.allclose(logits, want, atol = 1e-9)


def test_masked_loss_matches_the_numpy_formula_on_torch():
    logits = np.array([[0.0, 0.0], [2.0, 0.0], [1.0, 3.0]])
    labels = np.array([0, -1, 1])
    objective = ObjectiveFunction('masked_scce')
    loss = float(B.to_numpy(objective.forward(B.asarray(logits), B.asarray(labels, dtype = 'int64'))))
    assert loss == pytest.approx((np.log(2.0) + np.log(1.0 + np.exp(-2.0))) / 3, abs = 1e-12)
    grad = B.to_numpy(objective.backward(B.asarray(logits), B.asarray(labels, dtype = 'int64')))
    assert np.all(grad[1] == 0.0)


def test_translate_with_an_end_token_pads_after_it():
    B.seed(3)
    model  = Transformer(pad_token = 0, **SIZES)
    source = np.array([[3, 1, 0, 0], [2, 4, 1, 3]])
    free   = model.translate(source, 1)
    end    = int(free[0, 0])
    got    = model.translate(source, 1, end_token = end)
    assert got[0].tolist() == [end, 0, 0]
    assert got.shape == free.shape
