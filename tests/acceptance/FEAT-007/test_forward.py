# -*- coding: utf-8 -*-
"""FEAT-007 AC-02 (forward pass equals the hand-assembled Sequential with the same weights) and AC-03 (causality).

The reference is the model of section 4's table assembled by f7common.reference_model (a plain Sequential of the layers pinned by
FEAT-003, FEAT-005 and FEAT-006). Both models get the same seeded values keyed by parameter name."""

import numpy as np
import pytest

import f7common as common

# (label, constructor arguments, batch, sequence length)
CASES = [
    ('default',          dict(),                                                       3, 8),
    ('one-token',        dict(),                                                       2, 1),
    ('one-layer-one-head', dict(num_layers = 1, num_heads = 1),                        1, 5),
    ('three-layers-wide-heads', dict(num_layers = 3, num_heads = 16),                  2, 7),
    ('sinusoidal',       dict(positional = 'sinusoidal'),                              2, 8),
    ('rms',              dict(normalization = 'rms'),                                  2, 6),
    ('rms-sinusoidal-relu', dict(normalization = 'rms', positional = 'sinusoidal', activation = 'relu'), 2, 4),
    ('units',            dict(units = 24, activation = 'silu'),                        2, 8),
    ('dropout-eval',     dict(dropout = 0.3),                                          2, 8),
    ('dropout-rms-sinusoidal', dict(dropout = 0.2, normalization = 'rms', positional = 'sinusoidal'), 3, 3),
    ('prefix',           dict(layer_prefix = 'x_'),                                    2, 8),
]
CASE_IDS = [c[0] for c in CASES]


def build_pair(kwargs, seed = 5):
    sizes = dict(common.SMALL)
    sizes.update(kwargs)
    model = common.gpt_class()(**sizes)
    ref   = common.reference_model(**sizes)
    common.seed_random(model, seed)
    common.seed_random(ref, seed)
    return model, ref


@pytest.mark.parametrize('backend_name', common.BACKENDS)
@pytest.mark.parametrize('label, kwargs, batch, length', CASES, ids = CASE_IDS)
def test_ac02_logits_equal_the_hand_assembled_sequential_within_1e_12(backend_name, label, kwargs, batch, length):
    """AC-02: in float64, on each backend, for the cases of section 8 (num_layers 1 and 3, num_heads 1 and embedding_dim, both positional values, both normalizations, dropout 0 and above 0 in evaluation mode, lengths 1 and max_length, batch of 1, a prefix) the logits of GPT equal those of the layers assembled by hand in a Sequential with the same weights within 1e-12, for forward and predict, and have shape (N, T, vocab_size)."""
    common.setup(backend_name, 'manual', 'float64')
    model, ref = build_pair(kwargs)
    x = common.tokens_np(batch, length, common.SMALL['vocab_size'], seed = 9)
    want = common.to_np(ref.forward(x, training = False))
    assert want.shape == (batch, length, common.SMALL['vocab_size'])
    for got in (model.forward(x, training = False), model.predict(x)):
        common.assert_close(got, want, 1e-12, label)


@pytest.mark.parametrize('backend_name', common.BACKENDS)
@pytest.mark.parametrize('length', [1, 8])
def test_ac02_output_shape_for_lengths_1_and_max_length(backend_name, length):
    """AC-02 / section 5: the logits have shape (N, T, vocab_size) for T = 1 and T = max_length (and for a length in between)."""
    common.setup(backend_name, 'manual', 'float32')
    model = common.make_gpt()
    out = common.to_np(model.forward(common.tokens_np(4, length, 10), training = False))
    assert out.shape == (4, length, 10) and np.all(np.isfinite(out))
    mid = common.to_np(model.forward(common.tokens_np(2, 5, 10), training = False))
    assert mid.shape == (2, 5, 10)


@pytest.mark.parametrize('backend_name', common.BACKENDS)
def test_ac02_a_longer_sequence_raises_value_error_with_learned_positions(backend_name):
    """AC-02 / section 5: with positional = 'learned' a sequence of max_length + 1 tokens raises ValueError (that of PositionalEmbedding), both in forward and in predict."""
    common.setup(backend_name, 'manual', 'float32')
    model = common.make_gpt()
    x = common.tokens_np(2, 9, 10)
    with pytest.raises(ValueError):
        model.forward(x, training = False)
    with pytest.raises(ValueError):
        model.predict(x)


@pytest.mark.parametrize('backend_name', common.BACKENDS)
def test_ac02_parameters_and_logits_follow_the_float_type(backend_name):
    """AC-02 / section 3: under float32 every parameter and the logits are float32, under float64 float64 (the type of B.floatx() when the model is built)."""
    for floatx in ('float32', 'float64'):
        common.setup(backend_name, 'manual', floatx)
        model = common.make_gpt()
        assert {str(common.to_np(p.value).dtype) for p in model.parameters()} == {floatx}
        out = common.to_np(model.forward(common.tokens_np(2, 4, 10), training = False))
        assert str(out.dtype) == floatx


def test_ac02_logits_are_not_probabilities():
    """AC-02 / section 4: the output is logits: the vectors do not sum to 1 and have negative entries (the model does not end in a softmax)."""
    common.setup('numpy', 'manual', 'float64')
    model = common.make_gpt()
    common.seed_random(model, 5)
    out = common.to_np(model.forward(common.tokens_np(3, 6, 10), training = False))
    assert not np.allclose(out.sum(axis = -1), 1.0) and (out < 0).any()


def test_ac02_dropout_acts_only_in_training():
    """AC-02: with dropout > 0 two evaluation passes are identical and a training pass differs from them (the mask is drawn)."""
    common.setup('numpy', 'manual', 'float64')
    model = common.make_gpt(dropout = 0.5)
    common.seed_random(model, 5)
    x = common.tokens_np(4, 8, 10)
    a = common.to_np(model.forward(x, training = False))
    b = common.to_np(model.forward(x, training = False))
    t = common.to_np(model.forward(x, training = True))
    assert np.array_equal(a, b) and not np.array_equal(a, t)


# ------------------------------------------------------------------ AC-03

@pytest.mark.parametrize('backend_name, mode', common.CONFIGS, ids = common.CONFIG_IDS)
@pytest.mark.parametrize('positional', common.POSITIONALS)
def test_ac03_changing_tokens_after_t_leaves_the_logits_up_to_t_exactly_unchanged(backend_name, mode, positional):
    """AC-03 / FR-02: for each positional value and in each of the four configurations (numpy and torch, manual and auto), with random weights, replacing the tokens after position t by other tokens leaves the logits at positions 0 .. t bit-identical, for t = 0, 3, 6 (and t = 7, nothing changed)."""
    common.setup(backend_name, mode, 'float64')
    model = common.make_gpt(positional = positional)
    common.seed_random(model, 5)
    x = common.tokens_np(3, 8, 10, seed = 13)
    base = common.to_np(model.forward(x, training = False))
    for t in (0, 3, 6, 7):
        y = x.copy()
        y[:, t + 1:] = (x[:, t + 1:] + 1 + np.arange(x.shape[0])[:, None]) % 10
        assert (y[:, t + 1:] == x[:, t + 1:]).sum() == 0
        other = common.to_np(model.forward(y, training = False))
        assert np.array_equal(other[:, :t + 1], base[:, :t + 1]), 't = {}'.format(t)
        if t < 7:
            assert not np.array_equal(other[:, t + 1:], base[:, t + 1:]), 'the later logits should change (t = {})'.format(t)


@pytest.mark.parametrize('positional', common.POSITIONALS)
def test_ac03_control_changing_an_early_token_changes_later_logits(positional):
    """AC-03 (control): changing the token at position 0 changes the logits at the last position, so the model does use earlier tokens and the test above is not vacuous."""
    common.setup('numpy', 'manual', 'float64')
    model = common.make_gpt(positional = positional)
    common.seed_random(model, 5)
    x = common.tokens_np(3, 8, 10, seed = 13)
    y = x.copy()
    y[:, 0] = (x[:, 0] + 1) % 10
    a = common.to_np(model.forward(x, training = False))
    b = common.to_np(model.forward(y, training = False))
    assert not np.array_equal(a[:, -1], b[:, -1])


@pytest.mark.parametrize('normalization', common.NORMALIZATIONS)
def test_ac03_causality_holds_with_both_normalizations_and_with_dropout(normalization):
    """AC-03: the same property for normalization 'rms' and for a model with dropout > 0 (evaluation mode), numpy float64, t = 2."""
    common.setup('numpy', 'manual', 'float64')
    model = common.make_gpt(normalization = normalization, dropout = 0.2)
    common.seed_random(model, 6)
    x = common.tokens_np(2, 8, 10, seed = 17)
    y = x.copy()
    y[:, 3:] = (x[:, 3:] + 3) % 10
    a = common.to_np(model.forward(x, training = False))
    b = common.to_np(model.forward(y, training = False))
    assert np.array_equal(a[:, :3], b[:, :3])
