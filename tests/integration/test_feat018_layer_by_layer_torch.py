import numpy as np
import pytest

torch = pytest.importorskip('torch')

from ztlearn import backend as B
from ztlearn.dl.models import Sequential, Seq2Seq, translate
from ztlearn.dl.layers import AddNorm, Dense, Embedding, PositionalEncoding, MultiHeadAttention, CrossAttention, FeedForward
from ztlearn.optimizers import register_opt


@pytest.fixture(autouse = True)
def torch_backend():
    previous = (B.get_backend(), B.floatx(), B.get_differentiation())
    B.set_backend('torch')
    B.set_floatx('float64')
    yield
    B.set_backend(previous[0])
    B.set_floatx(previous[1])
    B.set_differentiation(previous[2])


def build():
    B.seed(3)
    encoder = Sequential(init_method = 'glorot_uniform', layer_prefix = 'e_')
    encoder.add(Embedding(6, 8, input_length = 4))
    encoder.add(PositionalEncoding())
    encoder.add(AddNorm(MultiHeadAttention(2)))
    decoder = Sequential(init_method = 'glorot_uniform', layer_prefix = 'd_', context = encoder)
    decoder.add(Embedding(7, 8, input_length = 3))
    decoder.add(AddNorm(CrossAttention(2)))
    decoder.add(AddNorm(FeedForward(16)))
    decoder.add(Dense(7))
    model = Seq2Seq(encoder, decoder)
    model.compile(optimizer = register_opt(optimizer_name = 'adam', lr = 0.01))
    return model


def batch():
    rng = np.random.RandomState(1)
    return np.concatenate([rng.randint(0, 6, (4, 4)), rng.randint(0, 7, (4, 3))], axis = 1), rng.randint(0, 7, (4, 3))


@pytest.mark.parametrize('mode', ['manual', 'auto'])
def test_training_step_changes_weights_and_loss_falls(mode):
    B.set_differentiation(mode)
    model = build()
    x, y = batch()
    losses = [model.train_on_batch(x, y)[0] for _ in range(10)]
    assert np.isfinite(losses).all() and losses[-1] < losses[0]


def test_manual_and_auto_first_loss_agree_and_translate_runs():
    out = []
    for mode in ('manual', 'auto'):
        B.set_differentiation(mode)
        model = build()
        x, y = batch()
        out.append(model.train_on_batch(x, y)[0])
    assert abs(out[0] - out[1]) < 1e-9
    tokens = translate(model, x[:, :4], 1)
    assert tokens.shape == (4, 3) and tokens.dtype == np.int64
