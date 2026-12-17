# -*- coding: utf-8 -*-
"""FEAT-011 AC-01 (the layer: export, class, signature, built state) and AC-02 (forward). Expected values: the formula y = x @ E^T of spec
section 4, computed here with numpy in float64."""

import inspect

import numpy as np
import pytest

import f11common as common

RANKS = {2: (4,), 3: (5, 4), 4: (2, 5, 4)}      # rank of the input -> per-sample input shape (last axis D = 4)


def built(v = 10, d = 4, t = 5):
    model, emb = common.build_embedding(v, d, t)
    return model, emb


# ------------------------------------------------------------------ AC-01

def test_ac01_tied_dense_is_exported_from_ztlearn_dl_layers_and_is_a_layer():
    """AC-01: TiedDense can be imported with `from ztlearn.dl.layers import TiedDense`, is a class and a subclass of Layer (not Layer itself),
    and is the same object as the attribute of the package."""
    from ztlearn.dl import layers
    from ztlearn.dl.layers import TiedDense, Layer
    assert inspect.isclass(TiedDense) and issubclass(TiedDense, Layer) and TiedDense is not Layer
    assert layers.TiedDense is TiedDense
    assert 'TiedDense' in dir(layers)


def test_ac01_the_constructor_takes_exactly_one_argument_source():
    """AC-01: inspect.signature(TiedDense) lists exactly one parameter, `source`, with no default; there is no activation or initializer
    argument."""
    sig = inspect.signature(common.tied_class())
    assert list(sig.parameters) == ['source'], list(sig.parameters)
    assert sig.parameters['source'].default is inspect.Parameter.empty
    with pytest.raises(TypeError):
        common.tied_class()()


def test_ac01_a_layer_built_after_its_source_holds_the_source_and_owns_no_parameter():
    """AC-01 / section 4: after the Embedding is built, TiedDense(embedding).build((5, 4)) gives a layer whose `source` is the layer given,
    with parameters() == [], no buffers, no sublayers, trainable; it has no weight_initializer and no activation."""
    common.setup('numpy', 'manual', 'float32')
    _, emb = built()
    layer  = common.tied_class()(emb)
    assert layer.source is emb
    layer.build((5, 4))
    assert layer.source is emb
    assert layer.parameters() == []
    assert layer.buffers() == {} and layer.sublayers() == []
    assert layer.trainable is True
    assert not hasattr(layer, 'weight_initializer')
    assert getattr(layer, 'layer_activation', None) is None


@pytest.mark.parametrize('rank, shape', list(RANKS.items()), ids = ['rank2', 'rank3', 'rank4'])
def test_ac01_the_output_shape_replaces_the_last_axis_by_the_vocabulary_size(rank, shape):
    """AC-01 / section 4: output_shape = input_shape[:-1] + (V,) with V = source.input_dim, for inputs of rank 2, 3 and 4 (per-sample shapes
    (4,), (5, 4), (2, 5, 4) and D = source.output_dim = 4); input_shape is the one given to build."""
    common.setup('numpy', 'manual', 'float32')
    _, emb = built(v = 10)
    layer  = common.tied_class()(emb)
    layer.build(shape)
    assert tuple(layer.input_shape) == shape
    assert tuple(layer.output_shape) == shape[:-1] + (10,)


def test_ac01_in_a_sequential_it_is_named_after_the_class_and_adds_one_layer_and_no_parameter():
    """AC-01 / section 4 / section 5: Sequential of Embedding(10, 4, input_length = 5) then TiedDense(embedding): two layers (no Activation
    layer is added), the second is named tieddense_1, its output_shape is (5, 10), parameters() of the model is exactly the one parameter
    embedding_1/weights, of shape (10, 4), and the layer shows as TiedDense in layer_name."""
    from ztlearn.dl.layers import Embedding
    from ztlearn.dl.models import Sequential
    common.setup('numpy', 'manual', 'float32')
    model = Sequential()
    emb   = Embedding(10, 4, input_length = 5)
    model.add(emb)
    tied  = common.tied_class()(emb)
    model.add(tied)
    assert [type(l) for l in model.layers] == [Embedding, common.tied_class()]
    assert tied.name == 'tieddense_1' and tied.layer_name == 'TiedDense' and tied.source is emb
    assert tuple(tied.output_shape) == (5, 10)
    assert [p.name for p in model.parameters()] == ['embedding_1/weights']
    assert tuple(model.parameters()[0].value.shape) == (10, 4)
    assert tied.parameters() == []


def test_ac01_the_layer_prefix_is_part_of_the_name():
    """AC-01: with layer_prefix 'p_' the layer is named p_tieddense_1 and the only parameter is p_embedding_1/weights; two TiedDense layers
    in one model are named tieddense_1 and tieddense_2."""
    from ztlearn.dl.layers import Embedding, Dense
    from ztlearn.dl.models import Sequential
    common.setup('numpy', 'manual', 'float32')
    model = Sequential(layer_prefix = 'p_')
    emb   = Embedding(10, 4, input_length = 5)
    model.add(emb)
    model.add(common.tied_class()(emb))
    assert [l.name for l in model.layers] == ['p_embedding_1', 'p_tieddense_1']
    assert [p.name for p in model.parameters()] == ['p_embedding_1/weights']
    two, emb2 = common.build_model('two')
    assert [l.name for l in two.layers] == ['embedding_1', 'tieddense_1', 'dense_1', 'tieddense_2']
    assert two.layers[1].source is emb2 and two.layers[3].source is emb2


# ------------------------------------------------------------------ AC-02

@pytest.mark.parametrize('rank, shape', list(RANKS.items()), ids = ['rank2', 'rank3', 'rank4'])
@pytest.mark.parametrize('backend_name', common.BACKENDS)
def test_ac02_the_forward_output_equals_x_times_the_transposed_embedding_matrix(backend_name, rank, shape):
    """AC-02 / FR-01: for inputs of rank 2, 3 and 4 the output of TiedDense.forward equals x @ E^T computed here (float64, within 1e-12) on
    numpy and on torch, with E the formula-set weights (10, 4) of the Embedding; the output has shape (...) + (10,)."""
    common.setup(backend_name, 'manual', 'float64')
    _, emb = built(v = 10)
    layer  = common.tied_class()(emb)
    layer.build(shape)
    x      = np.sin(np.arange(3 * int(np.prod(shape)), dtype = np.float64) * 0.3 + 0.2).reshape((3,) + shape)
    E      = common.to_np(emb.weights.value)
    assert E.shape == (10, 4)
    for training in (False, True):
        out = layer.forward(common.arr(x), training)
        common.assert_close(out, x @ E.T, 1e-12, 'forward rank {}'.format(rank))
    assert common.to_np(out).shape == (3,) + shape[:-1] + (10,)


@pytest.mark.parametrize('backend_name', common.BACKENDS)
def test_ac02_the_layer_has_no_bias(backend_name):
    """AC-02 / section 4 ('no bias'): a forward pass of zeros gives exactly 0 of shape (2, 5, 10), and the output of a unit vector e_k is
    the k-th column of E^T-free product row: out[v] = E[v, k] (so nothing is added to x @ E^T)."""
    common.setup(backend_name, 'manual', 'float64')
    _, emb = built(v = 10)
    layer  = common.tied_class()(emb)
    layer.build((5, 4))
    out = common.to_np(layer.forward(common.arr(np.zeros((2, 5, 4))), False))
    assert out.shape == (2, 5, 10) and np.all(out == 0.0)
    unit = np.zeros((1, 5, 4))
    unit[0, :, 2] = 1.0
    E = common.to_np(emb.weights.value)
    got = common.to_np(layer.forward(common.arr(unit), False))
    for t in range(5):
        assert np.allclose(got[0, t], E[:, 2], rtol = 0.0, atol = 1e-12)


@pytest.mark.parametrize('how', ['rebind', 'in_place'])
@pytest.mark.parametrize('backend_name', common.BACKENDS)
def test_ac02_after_the_embedding_weights_are_replaced_the_next_forward_uses_the_new_values(backend_name, how):
    """AC-02 / section 4: the weights are read at each call: after the Embedding's weights are replaced (the parameter's value rebound to a
    new array, or its entries overwritten in place) the next forward equals x @ E_new^T (1e-12) and is not the old result."""
    from ztlearn import backend as B
    common.setup(backend_name, 'manual', 'float64')
    _, emb = built(v = 10)
    layer  = common.tied_class()(emb)
    layer.build((5, 4))
    x      = np.sin(np.arange(40, dtype = np.float64) * 0.7).reshape(2, 5, 4)
    old    = common.to_np(layer.forward(common.arr(x), False))
    new_E  = np.cos(np.arange(40, dtype = np.float64) * 0.45).reshape(10, 4)
    if how == 'rebind':
        emb.weights.value = B.asarray(new_E, dtype = 'float64')
    else:
        emb.weights.value[...] = B.asarray(new_E, dtype = 'float64')
    got = common.to_np(layer.forward(common.arr(x), False))
    common.assert_close(got, x @ new_E.T, 1e-12, 'after the weights changed')
    assert not np.allclose(got, old, atol = 1e-3)


@pytest.mark.parametrize('backend_name', common.BACKENDS)
def test_ac02_load_weights_changes_what_the_tied_layer_uses(tmp_path, backend_name):
    """AC-02 / section 4 ('after an optimizer step or a load_weights'): a model Embedding + TiedDense loads a weight file made from other
    values; its logits then equal embedding(x) @ E_file^T, computed here."""
    common.setup(backend_name, 'manual', 'float64')
    model, emb = common.build_model('plain')
    other, _   = common.build_model('plain')
    for p in other.parameters():
        p.value[...] = common.arr(np.cos(np.arange(p.value.shape[0] * p.value.shape[1], dtype = np.float64) * 0.31).reshape(tuple(p.value.shape)))
    path = other.save_weights(str(tmp_path / 'w'))
    model.load_weights(path)
    x    = common.small_tokens()
    E    = common.to_np(other.parameters()[0].value)
    want = E[x] @ E.T
    common.assert_close(model.forward(x), want, 1e-12, 'logits after load_weights')


@pytest.mark.parametrize('backend_name', common.BACKENDS)
def test_ac02_the_model_of_section_5_row_one_gives_n_5_10_with_one_parameter(backend_name):
    """AC-02 / section 5 row 1: Sequential of Embedding(10, 4, input_length = 5) then TiedDense: the output of a forward pass on (N, 5)
    tokens is (N, 5, 10) and equals E[x] @ E^T computed here (float64, 1e-12); one parameter embedding_1/weights."""
    common.setup(backend_name, 'manual', 'float64')
    model, emb = common.build_model('plain', v = 10, d = 4, t = 5)
    x = common.tokens_np(6, 5, 10, seed = 2)
    E = common.to_np(emb.weights.value)
    out = model.forward(x)
    assert common.to_np(out).shape == (6, 5, 10)
    common.assert_close(out, E[x] @ E.T, 1e-12, 'logits')
    assert [p.name for p in model.parameters()] == ['embedding_1/weights']


def test_ac02_tokens_on_the_float32_default_give_float32_output():
    """AC-02 (floatx): on the default float32 the output of the layer is float32 (numpy)."""
    common.setup('numpy', 'manual', 'float32')
    _, emb = built()
    layer = common.tied_class()(emb)
    layer.build((5, 4))
    out = layer.forward(common.arr(np.ones((2, 5, 4))), False)
    assert str(common.to_np(out).dtype) == 'float32'
