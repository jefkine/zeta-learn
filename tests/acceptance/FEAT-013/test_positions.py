# -*- coding: utf-8 -*-
"""FEAT-013 AC-03: incremental positions. For PositionalEmbedding and PositionalEncoding the incremental outputs equal the rows of the full pass
(1e-12, float64) on both backends; the learned layer raises ValueError at max_length + 1 positions and keeps cached_length. Expected rows of
the learned layer are also written here from the spec: x + weights[L .. L + t - 1]; those of the sinusoidal layer from its documented table
P[t, 2i] = sin(t / 10000^(2i / D)), P[t, 2i + 1] = cos(t / 10000^(2i / D)) (a sine in the last column for odd D)."""

import numpy as np
import pytest

import f13common as common

ATOL = 1e-12
MAXLEN = 6


def table_ref(length, features):
    """ the sinusoidal table of the layer's documentation (float64) """
    out = np.zeros((length, features))
    for t in range(length):
        for c in range(features):
            angle = t / 10000.0 ** ((c - c % 2) / features)
            out[t, c] = np.cos(angle) if c % 2 == 1 else np.sin(angle)
    return out


def table_of(layer, backend_name):
    """ the learned table (numpy) """
    return common.to_np(layer.weights.value)


@pytest.mark.parametrize('cut', ['whole', 'singles', 'uneven', 'first_one', 'two_three', 'three_one_three'])
@pytest.mark.parametrize('kind', ['learned', 'sinusoidal'])
@pytest.mark.parametrize('backend_name', common.BACKENDS)
def test_ac03_incremental_rows_equal_the_rows_of_the_full_pass(backend_name, kind, cut):
    """AC-03 / FR-02: for both layers and every cut of 6 positions into pieces (at once, one by one, 2+3+2 as 2+2+2, 1+5, ...), the
    incremental outputs equal the rows of the full pass within 1e-12 on both backends (float64), cached_length counts the positions."""
    sizes = {'whole': [6], 'singles': [1] * 6, 'uneven': [2, 1, 3], 'first_one': [1, 5], 'two_three': [2, 4], 'three_one_three': [3, 1, 2]}[cut]
    common.setup(backend_name, 'manual', 'float64')
    layer = common.make_pos(kind, 8, MAXLEN)
    x = common.arr(common.formula_input((3, 6, 8), 0.5, 1.5))
    want = common.to_np(layer.forward(x, False))
    layer.start_cache()
    seen = 0
    for piece in sizes:
        common.assert_close(layer.forward(x[:, seen:seen + piece], False), want[:, seen:seen + piece], ATOL, 'rows at {}'.format(seen))
        seen += piece
        assert layer.cached_length == seen
    layer.stop_cache()
    assert layer.cached_length is None
    common.assert_close(layer.forward(x, False), want, ATOL, 'the full pass after stop_cache')


@pytest.mark.parametrize('backend_name', common.BACKENDS)
def test_ac03_the_learned_rows_are_the_rows_of_the_table_starting_at_the_count(backend_name):
    """AC-03 / section 4: the output for t new positions after L seen ones is x + weights[L .. L + t - 1] (the table of the layer), written
    here independently of any full pass."""
    common.setup(backend_name, 'manual', 'float64')
    layer = common.make_pos('learned', 8, MAXLEN)
    table = table_of(layer, backend_name)
    x = common.formula_input((2, 6, 8), 0.1)
    layer.start_cache()
    seen = 0
    for piece in (2, 1, 3):
        got = layer.forward(common.arr(x[:, seen:seen + piece]), False)
        common.assert_close(got, x[:, seen:seen + piece] + table[seen:seen + piece][None], ATOL, 'rows')
        seen += piece


@pytest.mark.parametrize('features', [8, 7])
@pytest.mark.parametrize('backend_name', common.BACKENDS)
def test_ac03_the_sinusoidal_rows_are_the_rows_of_the_table_starting_at_the_count(backend_name, features):
    """AC-03 / section 4: on an input of zeros the output of the piece at positions L .. L + t - 1 is the rows L .. L + t - 1 of the
    sinusoidal table (even and odd feature count), also far beyond any learned max_length (positions up to 40)."""
    common.setup(backend_name, 'manual', 'float64')
    layer = common.make_pos('sinusoidal', features, MAXLEN)
    ref = table_ref(40, features)
    layer.start_cache()
    seen = 0
    for piece in (1, 7, 2, 30):
        got = layer.forward(common.arr(np.zeros((2, piece, features))), False)
        common.assert_close(got, np.broadcast_to(ref[seen:seen + piece], (2, piece, features)), ATOL, 'rows at {}'.format(seen))
        seen += piece
        assert layer.cached_length == seen


@pytest.mark.parametrize('backend_name', common.BACKENDS)
def test_ac03_the_learned_layer_reaches_exactly_max_length_and_one_more_raises(backend_name):
    """AC-03 / sections 8 and 9: after pieces of 4 and 2 positions (exactly max_length = 6) cached_length is 6 and the rows are right; one
    more position raises ValueError and leaves cached_length at 6; the layer is usable after stop_cache / start_cache."""
    common.setup(backend_name, 'manual', 'float64')
    layer = common.make_pos('learned', 8, MAXLEN)
    x = common.arr(common.formula_input((2, 7, 8), 0.2))
    want = common.to_np(layer.forward(x[:, :6], False))
    layer.start_cache()
    layer.forward(x[:, :4], False)
    common.assert_close(layer.forward(x[:, 4:6], False), want[:, 4:6], ATOL, 'rows 4 and 5')
    assert layer.cached_length == 6
    with pytest.raises(ValueError):
        layer.forward(x[:, 6:7], False)
    assert layer.cached_length == 6
    layer.stop_cache()
    layer.start_cache()
    common.assert_close(layer.forward(x[:, :3], False), want[:, :3], ATOL, 'rows 0 to 2')


@pytest.mark.parametrize('backend_name', common.BACKENDS)
def test_ac03_a_piece_that_crosses_max_length_raises_and_changes_nothing(backend_name):
    """AC-03 / section 4: with 4 positions seen, a piece of 3 (4 + 3 = 7 > 6) raises ValueError, cached_length stays 4 and a piece of 2
    afterwards gives rows 4 and 5 of the full pass; a first piece of 7 positions raises and leaves cached_length at 0."""
    common.setup(backend_name, 'manual', 'float64')
    layer = common.make_pos('learned', 8, MAXLEN)
    x = common.arr(common.formula_input((2, 7, 8), 0.8))
    want = common.to_np(layer.forward(x[:, :6], False))
    layer.start_cache()
    with pytest.raises(ValueError):
        layer.forward(x, False)
    assert layer.cached_length == 0
    layer.forward(x[:, :4], False)
    with pytest.raises(ValueError):
        layer.forward(x[:, 4:7], False)
    assert layer.cached_length == 4
    common.assert_close(layer.forward(x[:, 4:6], False), want[:, 4:6], ATOL, 'rows 4 and 5')
    assert layer.cached_length == 6


@pytest.mark.parametrize('backend_name', common.BACKENDS)
def test_ac03_the_error_is_the_existing_one_for_a_sequence_that_is_too_long(backend_name):
    """AC-03 / section 9: the ValueError of the incremental mode is that of the mode off (a sequence too long): its message names
    max_length."""
    common.setup(backend_name, 'manual', 'float64')
    layer = common.make_pos('learned', 8, MAXLEN)
    x = common.arr(common.formula_input((2, 7, 8), 0.3))
    with pytest.raises(ValueError) as off:
        layer.forward(x, False)
    layer.start_cache()
    layer.forward(x[:, :5], False)
    with pytest.raises(ValueError) as on:
        layer.forward(x[:, 5:7], False)
    assert 'max_length' in str(off.value) and 'max_length' in str(on.value)


@pytest.mark.parametrize('kind', ['learned', 'sinusoidal'])
def test_ac03_float32_keeps_the_dtype_and_matches_the_full_pass(kind):
    """AC-03: in float32 the incremental outputs are float32 and equal the full pass within 1e-6."""
    common.setup('numpy', 'manual', 'float32')
    layer = common.make_pos(kind, 8, MAXLEN)
    x = common.arr(common.formula_input((2, 6, 8), 0.4))
    want = common.to_np(layer.forward(x, False))
    layer.start_cache()
    seen = 0
    for piece in (2, 4):
        out = layer.forward(x[:, seen:seen + piece], False)
        assert common.dtype_name(out) == 'float32'
        common.assert_close(out, want[:, seen:seen + piece], 1e-6, 'rows')
        seen += piece
