# -*- coding: utf-8 -*-
"""Unit tests of EncoderDecoder, Transformer (forward, translate, training) and seq2seq_pairs. Inputs go through the backend and results are read
with B.to_numpy. Expected values are written out by hand, come from loops written here, or are central differences of the loss."""

import numpy as np
import pytest

from ztlearn import backend as B
from ztlearn.dl.layers import EncoderDecoder
from ztlearn.dl.models import Transformer
from ztlearn.differentiation import get_engine
from ztlearn.optimizers import register_opt
from ztlearn.utils import seq2seq_pairs

SIZES = dict(source_vocab = 6, target_vocab = 5, source_length = 3, target_length = 2, embedding_dim = 4, num_layers = 2, num_heads = 2)


def val(x):
    return np.asarray(B.to_numpy(x))


def ints(a):
    return B.asarray(np.asarray(a), dtype = 'int64')


def small_model(compile_it = True, **overrides):
    B.seed(5)
    model = Transformer(**dict(SIZES, **overrides))
    if compile_it:
        model.compile(optimizer = register_opt(optimizer_name = 'adam', lr = 0.01))
    return model


def tokens(n = 3):
    rng = np.random.RandomState(2)
    return np.concatenate([rng.randint(0, 6, (n, 3)), rng.randint(0, 5, (n, 2))], axis = 1)


# ------------------------------------------------------------------ seq2seq_pairs

def test_pairs_example_of_the_spec():
    inputs, labels = seq2seq_pairs([[1, 2, 3]], [[3, 2, 1]], 9)
    assert inputs.tolist() == [[1, 2, 3, 9, 3, 2]] and labels.tolist() == [[3, 2, 1]]
    assert inputs.dtype == np.int64 and labels.dtype == np.int64


def test_pairs_with_one_target_column_and_no_shared_memory():
    target = np.array([[7], [8]])
    inputs, labels = seq2seq_pairs(np.array([[1, 2], [3, 4]]), target, 0)
    assert inputs.tolist() == [[1, 2, 0], [3, 4, 0]]
    labels[0, 0] = 99
    assert target.tolist() == [[7], [8]]


@pytest.mark.parametrize('source, target, start, word', [([1, 2], [[1]], 0, 'source'), ([[1.0]], [[1]], 0, 'source'), ([[1]], [[1]], -1, 'start_token'),
                                                         ([[1]], [[1]], True, 'start_token'), ([[1], [2]], [[1]], 0, 'rows'), ([[1]], np.zeros((1, 0), dtype = np.int64), 0, 'target')])
def test_pairs_errors_name_the_argument(source, target, start, word):
    with pytest.raises(ValueError, match = word):
        seq2seq_pairs(source, target, start)


# ------------------------------------------------------------------ the layer

def test_layer_shapes_and_sublayer_names():
    model = small_model(compile_it = False)
    layer = model.layers[0]
    assert [s.name.split('/')[-1] for s in layer.sublayers()] == (['source_embedding', 'source_positions', 'encoder_1', 'encoder_2', 'encoder_norm',
                                                                  'target_embedding', 'target_positions', 'decoder_1', 'decoder_2'])
    assert tuple(layer.output_shape) == (2, 4)
    assert val(model.forward(B.asarray(tokens(), dtype = B.floatx()), False)).shape == (3, 2, 5)
    assert val(model.forward(B.asarray(tokens()[:, :4], dtype = B.floatx()), False)).shape == (3, 1, 5)


def test_decoder_is_causal_and_depends_on_every_source_token():
    model = small_model(compile_it = False)
    x     = tokens()
    base  = val(model.forward(ints(x), False))

    other = x.copy()
    other[:, 4] = (other[:, 4] + 1) % 5 # the last decoder input: position 0 must not change
    assert np.allclose(val(model.forward(ints(other), False))[:, 0], base[:, 0], atol = 1e-12)
    assert not np.allclose(val(model.forward(ints(other), False))[:, 1], base[:, 1], atol = 1e-9)

    for column in range(3):
        other = x.copy()
        other[:, column] = (other[:, column] + 1) % 6
        assert not np.allclose(val(model.forward(ints(other), False))[:, 0], base[:, 0], atol = 1e-9), column


@pytest.mark.parametrize('overrides', [dict(), dict(positional = 'sinusoidal', normalization = 'rms', units = 6)])
def test_gradients_agree_with_finite_differences(overrides):
    model = small_model(**overrides)
    x     = B.asarray(tokens(), dtype = B.floatx())
    y     = B.asarray(np.random.RandomState(4).randint(0, 5, (3, 2)), dtype = 'int64')

    def loss():
        return float(B.mean(model.objective.forward(model.forward(x, False), y)))

    engine = get_engine()
    engine.gradients(model, model.objective, x, y)
    grads = {p.name: val(p.grad).copy() for p in model.parameters()}
    engine.release(model)

    for parameter in model.parameters():
        original = val(parameter.value).copy()
        for flat in sorted({0, original.size - 1, original.size // 2}):
            numbers = []
            for sign in (1.0, -1.0):
                moved = original.copy().reshape(-1)
                moved[flat] += sign * 1e-6
                parameter.value = B.asarray(moved.reshape(original.shape), dtype = 'float64')
                numbers.append(loss())
            parameter.value = B.asarray(original, dtype = 'float64')
            numeric = (numbers[0] - numbers[1]) / 2e-6
            assert abs(grads[parameter.name].reshape(-1)[flat] - numeric) <= 1e-6 * max(1.0, abs(numeric)), (parameter.name, flat)


# ------------------------------------------------------------------ translate

def test_translate_greedy_equals_a_loop_with_the_forward_pass():
    model  = small_model(compile_it = False)
    source = tokens()[:, :3]
    seen   = np.full((3, 1), 4, dtype = np.int64)
    for _ in range(2):
        logits = val(model.forward(ints(np.concatenate([source, seen], axis = 1)), False))[:, -1, :]
        seen   = np.concatenate([seen, np.argmax(logits, axis = 1)[:, None]], axis = 1)

    out = model.translate(source, 4)
    assert out.dtype == np.int64 and out.tolist() == seen[:, 1:].tolist()
    assert model.translate(source[0], 4).tolist() == out[0].tolist()


def test_translate_lengths_and_sampling_is_repeatable():
    model  = small_model(compile_it = False)
    source = tokens()[:, :3]
    assert model.translate(source, 0, max_new_tokens = 0).shape == (3, 0)
    assert model.translate(source[0], 0, max_new_tokens = 1).shape == (1,)
    B.seed(8)
    first = model.translate(source, 0, temperature = 1.0, top_k = 3)
    B.seed(8)
    assert first.tolist() == model.translate(source, 0, temperature = 1.0, top_k = 3).tolist()


@pytest.mark.parametrize('call', [dict(source = [[0, 1]], start_token = 0), dict(source = [[0, 1, 6]], start_token = 0), dict(source = [[0, 1, 2]], start_token = 5),
                                  dict(source = [[0, 1, 2]], start_token = 0, max_new_tokens = 3), dict(source = [[0, 1, 2]], start_token = 0, temperature = -1.0),
                                  dict(source = [[0, 1, 2]], start_token = 0, top_k = 0), dict(source = [[0.0, 1.0, 2.0]], start_token = 0)])
def test_translate_refuses_bad_arguments(call):
    with pytest.raises(ValueError):
        small_model(compile_it = False).translate(**call)


def test_constructor_errors_name_the_argument():
    for name, bad in (('source_length', '3'), ('target_length', 0), ('num_layers', None), ('embedding_dim', True)):
        with pytest.raises(ValueError, match = name):
            Transformer(**dict(SIZES, **{name: bad}))

    with pytest.raises(ValueError, match = 'num_heads'):
        Transformer(**dict(SIZES, num_heads = 3))


def test_forward_with_too_many_or_too_few_tokens_is_refused():
    layer = small_model(compile_it = False).layers[0]
    for width in (3, 6):
        with pytest.raises(ValueError, match = str(width)):
            layer.forward(ints(np.zeros((2, width))), False)


# ------------------------------------------------------------------ training

def test_a_tiny_reverse_task_is_learned():
    rng    = np.random.RandomState(0)
    source = rng.randint(0, 4, (400, 3))
    inputs, labels = seq2seq_pairs(source, source[:, ::-1], 4)

    B.seed(3)
    model = Transformer(4, 5, 3, 3, 16, 1, 2)
    model.compile(optimizer = register_opt(optimizer_name = 'adam', lr = 0.01))
    first = float(model.fit(inputs, labels, batch_size = 32, epochs = 1)['train_loss'][0])
    last  = first
    for _ in range(14):
        last = float(model.fit(inputs, labels, batch_size = 32, epochs = 1)['train_loss'][0])

    assert last < 0.5 * first
    assert all(p.grad is None for p in model.parameters())
