# -*- coding: utf-8 -*-
"""FEAT-006 AC-02 (PositionalEncoding: forward against the Python-loop reference, the values of section 5, backward returns its
argument, no parameters or buffers) and AC-03 (PositionalEmbedding: forward against the reference, the closed-form and finite-difference
gradients, lengths 1, T and L, the length error, frozen)."""

import math

import numpy as np
import pytest

import f6common as common

TOL = {'float64': 1e-10, 'float32': 1e-4}


# ------------------------------------------------------------------ AC-02

def encode(features, length, dtype, x = None, backend_name = 'numpy'):
    common.setup(backend_name, 'manual', dtype)
    layer = common.make_layer('penc', features, built_len = 6)
    x = np.zeros((3, length, features)) if x is None else x
    return layer, common.forward_np(layer, x, False)


@pytest.mark.parametrize('dtype', common.DTYPES)
@pytest.mark.parametrize('length', [1, 6, 50])
@pytest.mark.parametrize('features', [1, 2, 5, 8])
def test_ac02_forward_equals_the_python_loop_reference(features, length, dtype):
    """AC-02: y = x + P with P from math.sin / math.cos (P[t, 2i] = sin(t / 10000^(2i / D)), P[t, 2i + 1] = cos(...), a sine in the last column for odd D) within 1e-10 (float64) and 1e-4 (float32), for D in {1, 2, 5, 8} and lengths 1, 6 and 50, layer built for 6 positions."""
    x = common.gaussian((3, length, features), 5 + length)
    _, out = encode(features, length, dtype, x)
    ref = x.astype(dtype).astype(np.float64) + common.pe_table(length, features)
    assert out.dtype.name == dtype
    common.assert_close(out, ref, TOL[dtype], 'forward')


@pytest.mark.parametrize('dtype', common.DTYPES)
def test_ac02_the_values_of_section_5_for_zero_input_and_d_4(dtype):
    """AC-02 / section 5: zero input with D = 4: y[n, 0, :] == [0, 1, 0, 1] and y[n, 1, :] == [sin(1), cos(1), sin(0.01), cos(0.01)] for every batch item."""
    _, out = encode(4, 3, dtype)
    for n in range(3):
        common.assert_close(out[n, 0], [0.0, 1.0, 0.0, 1.0], TOL[dtype], 'position 0')
        common.assert_close(out[n, 1], [math.sin(1.0), math.cos(1.0), math.sin(0.01), math.cos(0.01)], TOL[dtype], 'position 1')


@pytest.mark.parametrize('features', [1, 2, 5, 8])
def test_ac02_position_zero_is_zero_one_zero_one(features):
    """AC-02 / section 8: for zero input, position 0 is [0, 1, 0, 1, ...] (sine columns first; the last column of an odd D is a sine, so 0)."""
    _, out = encode(features, 4, 'float64')
    want = [0.0 if c % 2 == 0 else 1.0 for c in range(features)]
    for n in range(3):
        common.assert_close(out[n, 0], want, 1e-12, 'position 0')


@pytest.mark.parametrize('features', [1, 2, 5, 8])
def test_ac02_values_stay_within_minus_one_and_one_and_are_the_same_for_every_batch_item(features):
    """AC-02 / section 8: for zero input of length 50 every value is within [-1, 1] and every batch item gets exactly the same table."""
    _, out = encode(features, 50, 'float64')
    assert np.all(np.abs(out) <= 1.0)
    assert np.array_equal(out[0], out[1]) and np.array_equal(out[0], out[2])
    common.assert_close(out[0], common.pe_table(50, features), 1e-10, 'table')


@pytest.mark.parametrize('dtype', common.DTYPES)
def test_ac02_float_type_follows_the_input(dtype):
    """AC-02 / section 3: the table has the float type of the input: float32 in gives float32 out, float64 in gives float64 out."""
    _, out = encode(4, 5, dtype)
    assert out.dtype.name == dtype


def test_ac02_batch_of_one_and_positions_are_added_not_replaced():
    """AC-02: a batch of 1 works, and two different inputs differ by exactly their own difference (y(x1) - y(x2) = x1 - x2)."""
    common.setup('numpy', 'manual', 'float64')
    layer = common.make_layer('penc', 4)
    a, b = common.gaussian((1, 5, 4), 1), common.gaussian((1, 5, 4), 2)
    diff = common.forward_np(layer, a) - common.forward_np(layer, b)
    common.assert_close(diff, a - b, 1e-12, 'difference')


@pytest.mark.parametrize('length', [1, 3, 6])
def test_ac02_backward_returns_its_argument_values_exactly(length):
    """AC-02: backward returns the values of its argument exactly (bit for bit) and sets no gradient."""
    common.setup('numpy', 'manual', 'float64')
    layer = common.make_layer('penc', 4)
    x = common.gaussian((2, length, 4), 3)
    g = common.gaussian((2, length, 4), 4)
    layer.forward(common.as_input(x), True)
    back = common.to_np(layer.backward(common.as_input(g)))
    assert np.array_equal(back, g)


@pytest.mark.parametrize('dtype', common.DTYPES)
def test_ac02_no_parameters_and_no_buffers_and_nothing_saved(dtype, tmp_path):
    """AC-02: parameters() is empty, buffers() is empty; a Sequential of Embedding, PositionalEncoding, Dense saves a weights file whose keys do not mention the positional layer."""
    import numpy
    from ztlearn.dl.layers import Embedding, PositionalEncoding, Dense
    from ztlearn.dl.models import Sequential
    common.setup('numpy', 'manual', dtype)
    layer = common.make_layer('penc', 4)
    assert layer.parameters() == [] and layer.buffers() == {}
    model = Sequential(init_method = 'he_uniform')
    model.add(Embedding(5, 4, input_length = 6))
    model.add(PositionalEncoding())
    model.add(Dense(3))
    path = model.save_weights(str(tmp_path / 'w'))
    with numpy.load(path, allow_pickle = False) as f:
        assert not [k for k in f.files if 'positional' in k]


def test_ac02_frozen_layer_returns_the_gradient():
    """AC-02: a frozen PositionalEncoding (trainable = False) still returns g."""
    common.setup('numpy', 'manual', 'float64')
    layer = common.make_layer('penc', 4)
    layer.trainable = False
    g = common.gaussian((2, 3, 4), 4)
    layer.forward(common.as_input(g), True)
    assert np.array_equal(common.to_np(layer.backward(common.as_input(g))), g)


# ------------------------------------------------------------------ AC-03

L, T, D = 9, 6, 4


def emb_layer(max_length = L, features = D, built_len = T, seed = 7):
    return common.make_layer('pemb', features, built_len = built_len, max_length = max_length, seed = seed)


@pytest.mark.parametrize('length', [1, T, L])
def test_ac03_forward_equals_the_reference(length):
    """AC-03: y[n, t, :] = x[n, t, :] + weights[t, :] within 1e-12 (float64) for lengths 1, T = 6 and L = 9 (built with (6, 4), max_length = 9)."""
    common.setup('numpy', 'manual', 'float64')
    layer = emb_layer()
    x = common.gaussian((3, length, D), 20 + length)
    w = common.param_arrays(layer)['weights']
    ref = np.array([[[x[n, t, c] + w[t, c] for c in range(D)] for t in range(length)] for n in range(3)])
    common.assert_close(common.forward_np(layer, x), ref, 1e-12, 'forward')


@pytest.mark.parametrize('length', [1, T, L])
def test_ac03_backward_returns_g_and_the_weights_gradient_is_the_closed_form(length):
    """AC-03: backward returns g (bit for bit); weights.grad has shape (L, D), row t < T' is the sum over n of g[n, t, :] (math.fsum) and the other rows are 0, within 1e-12."""
    common.setup('numpy', 'manual', 'float64')
    layer = emb_layer()
    x, g = common.gaussian((3, length, D), 1), common.gaussian((3, length, D), 2)
    out, dx, pg = common.manual_pass(layer, x, g)
    assert np.array_equal(dx, g)
    ref = np.zeros((L, D))
    for t in range(length):
        for c in range(D):
            ref[t, c] = math.fsum(g[n, t, c] for n in range(3))
    assert pg['weights'].shape == (L, D)
    common.assert_close(pg['weights'], ref, 1e-12, 'weights.grad')
    assert np.all(pg['weights'][length:] == 0.0)


@pytest.mark.parametrize('length', [1, T, L])
def test_ac03_gradients_equal_central_differences(length):
    """AC-03: the returned gradient and weights.grad of sum(forward(x) * R) agree with central differences within 1e-6, for lengths 1, T and L."""
    common.setup('numpy', 'manual', 'float64')
    layer = emb_layer()
    x, r = common.gaussian((2, length, D), 11), common.gaussian((2, length, D), 12)
    _, dx, pg = common.manual_pass(layer, x, r)
    common.fd_check(layer, x, r, dx, pg)


def test_ac03_default_max_length_is_the_built_length():
    """AC-03: with max_length = None the table has T rows: lengths 1 and T work, T + 1 raises ValueError."""
    common.setup('numpy', 'manual', 'float64')
    layer = common.make_layer('pemb', D, built_len = T)
    assert tuple(layer.weights.value.shape) == (T, D)
    common.forward_np(layer, common.gaussian((2, 1, D), 1))
    common.forward_np(layer, common.gaussian((2, T, D), 1))
    with pytest.raises(ValueError):
        layer.forward(common.as_input(common.gaussian((2, T + 1, D), 1)), True)


def test_ac03_a_longer_sequence_than_max_length_raises_value_error_naming_both_lengths():
    """AC-03 / section 9: with max_length = 12, built with (6, 8): a pass of length 12 works and a pass of length 13 raises ValueError whose message gives both lengths (12 and 13)."""
    common.setup('numpy', 'manual', 'float64')
    layer = common.make_layer('pemb', 8, built_len = 6, max_length = 12)
    assert common.forward_np(layer, common.gaussian((2, 12, 8), 1)).shape == (2, 12, 8)
    with pytest.raises(ValueError) as info:
        layer.forward(common.as_input(common.gaussian((2, 13, 8), 1)), True)
    message = str(info.value)
    assert '12' in message and '13' in message


def test_ac03_the_length_error_is_raised_in_auto_mode_too():
    """AC-03 / section 9: in auto mode on numpy a pass of length max_length + 1 raises ValueError as well."""
    common.setup('numpy', 'auto', 'float64')
    layer = common.make_layer('pemb', 4, built_len = 6, max_length = 7)
    with pytest.raises(ValueError):
        layer.forward(common.as_input(common.gaussian((2, 8, 4), 1)), True)


def test_ac03_frozen_layer_sets_no_gradient_and_returns_g():
    """AC-03 / section 8: a frozen PositionalEmbedding sets no gradient and returns g; the trainable one sets a gradient."""
    common.setup('numpy', 'manual', 'float64')
    live, frozen = emb_layer(), emb_layer()
    frozen.trainable = False
    assert all(p.trainable is False for p in frozen.parameters())
    x, g = common.gaussian((2, 5, D), 1), common.gaussian((2, 5, D), 2)
    _, dx_live, pg_live = common.manual_pass(live, x, g)
    _, dx_frozen, pg_frozen = common.manual_pass(frozen, x, g)
    assert np.array_equal(dx_frozen, g) and np.array_equal(dx_live, g)
    assert pg_frozen['weights'] is None and pg_live['weights'] is not None


def test_ac03_batch_of_one_and_gradients_do_not_accumulate():
    """AC-03 / section 8: a batch of 1 works; two forward / backward passes on the same data give the same weights.grad (it is set, not added to)."""
    common.setup('numpy', 'manual', 'float64')
    layer = emb_layer()
    x, g = common.gaussian((1, 4, D), 1), common.gaussian((1, 4, D), 2)
    _, _, first = common.manual_pass(layer, x, g)
    first = first['weights'].copy()
    layer.forward(common.as_input(x), True)
    layer.backward(common.as_input(g))
    common.assert_close(layer.weights.grad, first, 1e-12, 'second pass')
    common.assert_close(first[:4], g[0], 1e-12, 'rows equal g for a batch of one')


@pytest.mark.parametrize('dtype', common.DTYPES)
def test_ac03_float_type_follows_floatx(dtype):
    """AC-03: parameters, output, returned gradient and weights.grad have the dtype of floatx."""
    common.setup('numpy', 'manual', dtype)
    layer = emb_layer()
    out, dx, pg = common.manual_pass(layer, common.gaussian((2, 5, D), 1), common.gaussian((2, 5, D), 2))
    assert common.dtype_name(layer.weights.value) == dtype and out.dtype.name == dtype and dx.dtype.name == dtype
    assert pg['weights'].dtype.name == dtype
