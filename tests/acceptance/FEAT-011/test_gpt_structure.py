# -*- coding: utf-8 -*-
"""FEAT-011 AC-06: the signature and the structure of GPT with tie_weights (spec section 4 and the rows of section 5)."""

import inspect
import io
import itertools
import re
from contextlib import redirect_stdout

import numpy as np
import pytest

import f11common as common

COMBOS    = list(itertools.product(common.POSITIONALS, common.NORMALIZATIONS, [0.0, 0.25]))
COMBO_IDS = ['{}-{}-dropout{}'.format(*c) for c in COMBOS]
V, D = 10, 16     # the SPEC model: vocab_size and embedding_dim


def test_ac06_tie_weights_is_the_argument_after_expert_top_k_and_defaults_to_false():
    """AC-06: inspect.signature(GPT): the first 15 names are those of FEAT-007 and FEAT-010 in order (vocab_size .. expert_top_k), and
    tie_weights is the 16th with default False (the bool False, not 0 or None) and can be given by keyword. Arguments that a later task adds
    after tie_weights are tolerated (nothing is said about names after the 16th)."""
    sig   = inspect.signature(common.gpt_class())
    names = list(sig.parameters)
    assert names[:15] == common.GPT_ARGS_15, names
    assert names[15] == 'tie_weights', names
    assert sig.parameters['tie_weights'].default is False
    assert sig.parameters['tie_weights'].kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
    for n in names[:5]:
        assert sig.parameters[n].default is inspect.Parameter.empty, n
    assert sig.parameters['num_experts'].default is None and sig.parameters['expert_top_k'].default is None


def test_ac06_tie_weights_can_be_given_by_position_as_the_16th_argument():
    """AC-06 / section 4: GPT(10, 8, 16, 2, 4, None, 'gelu', 0.0, 'layer', 'learned', 'glorot_uniform', 'ztlearn_gpt', '', None, None, True)
    builds a tied model: the 16th positional argument is tie_weights, no earlier position changed meaning."""
    common.setup('numpy', 'manual', 'float32')
    model = common.gpt_class()(10, 8, 16, 2, 4, None, 'gelu', 0.0, 'layer', 'learned', 'glorot_uniform', 'ztlearn_gpt', '', None, None, True)
    assert model.tie_weights is True and type(model.layers[-1]).__name__ == 'TiedDense'
    assert model.model_name == 'ztlearn_gpt' and model.layer_prefix == '' and model.init_method == 'glorot_uniform'


def test_ac06_the_attribute_holds_the_value_and_is_false_by_default():
    """AC-06 / FR-04: model.tie_weights is False for GPT(10, 8, 16, 2, 4) and for tie_weights = False, True for tie_weights = True; the
    values are bools, and compile, a training step and generate do not change them."""
    common.setup('numpy', 'manual', 'float64')
    default = common.make_gpt()
    assert default.tie_weights is False
    assert common.make_gpt(tie_weights = False).tie_weights is False
    tied = common.make_gpt(common.EQ, tie_weights = True)
    assert tied.tie_weights is True
    tied.compile(optimizer = common.optimizer())
    x = common.tokens_np(4, 5, 7)
    tied.train_on_batch(x, x, epoch_num = 1, batch_num = 1, batch_size = 4)
    tied.generate(x[:, :2], 3, temperature = 0)
    assert tied.tie_weights is True
    assert (tied.vocab_size, tied.max_length, tied.embedding_dim, tied.num_layers, tied.num_heads) == (7, 5, 8, 2, 2)


def test_ac06_section_5_row_three_the_last_layer_is_tied_dense_on_the_first_layer():
    """AC-06 / section 5 row 3: GPT(10, 8, 16, 2, 4, tie_weights = True) has 6 layers of the same classes as the untied model except the last,
    which is a TiedDense whose source is model.layers[0] (the Embedding); it is named tieddense_1; the output shape of the last layer is
    (8, 10); the logits of a forward pass are (N, T, 10); the layers other than the last have the names of the untied model."""
    from ztlearn.dl import layers as L
    common.setup('numpy', 'manual', 'float32')
    plain = common.make_gpt()
    tied  = common.make_gpt(tie_weights = True)
    assert [type(l) for l in plain.layers] == [L.Embedding, L.PositionalEmbedding, L.TransformerBlock, L.TransformerBlock,
                                               L.LayerNormalization, L.Dense]
    assert [type(l) for l in tied.layers] == [L.Embedding, L.PositionalEmbedding, L.TransformerBlock, L.TransformerBlock,
                                              L.LayerNormalization, L.TiedDense]
    assert tied.layers[-1].source is tied.layers[0] and type(tied.layers[0]) is L.Embedding
    assert tied.layers[-1].name == 'tieddense_1'
    assert [l.name for l in tied.layers][:-1] == [l.name for l in plain.layers][:-1]
    assert tuple(tied.layers[-1].output_shape) == (8, 10)
    x = common.tokens_np(3, 8, 10)
    assert common.to_np(tied.forward(x)).shape == (3, 8, 10)
    assert common.to_np(tied.forward(x[:, :5])).shape == (3, 5, 10)


def test_ac06_the_source_is_the_embedding_instance_that_was_added_first():
    """AC-06 / section 4: the TiedDense's source is the very Embedding object in the model's layer list (not a copy), also with
    layer_prefix, dropout, experts and one block; two models built in one process have each their own source."""
    common.setup('numpy', 'manual', 'float32')
    a = common.make_gpt(tie_weights = True, layer_prefix = 'a_', dropout = 0.1, num_layers = 1)
    b = common.make_gpt(tie_weights = True, layer_prefix = 'b_', num_experts = 2)
    for model in (a, b):
        assert model.layers[-1].source is model.layers[0]
    assert a.layers[-1].source is not b.layers[-1].source
    assert a.layers[-1].source.weights is not b.layers[-1].source.weights


@pytest.mark.parametrize('positional, normalization, dropout', COMBOS, ids = COMBO_IDS)
def test_ac06_there_is_no_dense_parameter_and_the_other_names_are_those_of_section_4(positional, normalization, dropout):
    """AC-06: with tie_weights = True the parameter names are exactly those of the untied model without dense_1/weights and dense_1/bias (for
    both positional layers, both normalizations, with and without dropout); the untied model still has them."""
    common.setup('numpy', 'manual', 'float32')
    kw    = dict(positional = positional, normalization = normalization, dropout = dropout)
    tied  = common.make_gpt(tie_weights = True, **kw)
    plain = common.make_gpt(**kw)
    names = sorted(p.name for p in tied.parameters())
    assert names == common.expected_names(2, None, positional, normalization, tie = True)
    assert not any(n.startswith('dense_1') or n.startswith('tieddense') for n in names)
    assert sorted(p.name for p in plain.parameters()) == common.expected_names(2, None, positional, normalization, tie = False)
    assert sorted(set(p.name for p in plain.parameters()) - set(names)) == ['dense_1/bias', 'dense_1/weights']
    assert tied.layers[-1].parameters() == []


@pytest.mark.parametrize('positional, normalization', [('learned', 'layer'), ('sinusoidal', 'rms')])
@pytest.mark.parametrize('experts', [None, 3])
def test_ac06_the_parameter_count_is_vd_plus_v_less(experts, positional, normalization):
    """AC-06 / section 4: the tied model has exactly V * D + V = 10 * 16 + 10 = 170 parameters fewer than the untied one, and the count of
    each equals the closed formula worked out from the sizes alone (with plain blocks and with 3 experts)."""
    common.setup('numpy', 'manual', 'float32')
    kw    = dict(positional = positional, normalization = normalization, num_experts = experts)
    tied  = common.make_gpt(tie_weights = True, **kw)
    plain = common.make_gpt(**kw)
    assert common.parameter_count(plain) - common.parameter_count(tied) == V * D + V == 170
    for model, tie in ((tied, True), (plain, False)):
        assert common.parameter_count(model) == common.expected_count(V, 8, D, 2, 4, None, experts, positional, normalization, tie), tie


def test_ac06_the_other_layers_are_the_same_as_without_tying():
    """AC-06 / section 4 ('all other layers are the same'): the layers before the last of a tied and an untied model have the same classes,
    names, parameter names and shapes, and the same output shapes."""
    common.setup('numpy', 'manual', 'float32')
    tied, plain = common.make_gpt(tie_weights = True, num_experts = 2), common.make_gpt(num_experts = 2)
    assert len(tied.layers) == len(plain.layers)
    for a, b in zip(tied.layers[:-1], plain.layers[:-1]):
        assert type(a) is type(b) and a.name == b.name and tuple(a.output_shape) == tuple(b.output_shape)
        assert [(p.name, tuple(p.value.shape)) for p in a.parameters()] == [(p.name, tuple(p.value.shape)) for p in b.parameters()]


def test_ac06_summary_runs_and_shows_the_tied_layer_with_zero_parameters():
    """AC-06 / section 4: model.summary() prints without error; the table has a row for TiedDense with 0 parameters and the output shape
    (8, 10), and TOTAL PARAMETERS is the parameter count of the model (with thousands separators), 170 less than the untied model's."""
    common.setup('numpy', 'manual', 'float32')
    tied, plain = common.make_gpt(tie_weights = True), common.make_gpt()
    shown = {}
    for name, model in (('tied', tied), ('plain', plain)):
        buffer = io.StringIO()
        with redirect_stdout(buffer):
            model.summary()
        shown[name] = buffer.getvalue()
    assert re.search(r'TiedDense\W+0\W+\(8, 10\)', shown['tied']), shown['tied']
    assert 'TiedDense' not in shown['plain']
    total = lambda text: int(re.search(r'TOTAL PARAMETERS:\s*([\d,]+)', text).group(1).replace(',', ''))
    assert total(shown['tied']) == common.parameter_count(tied)
    assert total(shown['plain']) - total(shown['tied']) == 170


def test_ac06_two_tied_models_with_different_prefixes_coexist():
    """AC-06 / section 8: two tied models with different layer_prefix values in one process: their parameter names are disjoint and all start
    with the prefix, both compile, and each has its layers named <prefix>tieddense_1."""
    common.setup('numpy', 'manual', 'float32')
    a = common.make_gpt(tie_weights = True, layer_prefix = 'a_')
    b = common.make_gpt(tie_weights = True, layer_prefix = 'b_')
    names_a, names_b = [p.name for p in a.parameters()], [p.name for p in b.parameters()]
    assert names_a and names_b and set(names_a).isdisjoint(names_b)
    assert all(n.startswith('a_') for n in names_a) and all(n.startswith('b_') for n in names_b)
    assert a.layers[-1].name == 'a_tieddense_1' and b.layers[-1].name == 'b_tieddense_1'
    assert sorted(names_a) == common.expected_names(2, None, prefix = 'a_', tie = True)
    a.compile(optimizer = common.optimizer())
    b.compile(optimizer = common.optimizer())


def test_ac06_a_layer_can_still_be_added_after_the_constructor_layers():
    """AC-06: Sequential.add still works on a tied GPT: a layer appended after the constructor's layers is built from the last output (the
    TiedDense's) and named."""
    from ztlearn.dl.layers import Dense
    common.setup('numpy', 'manual', 'float32')
    model = common.make_gpt(tie_weights = True)
    model.add(Dense(3))
    assert model.layers[-1].name == 'dense_1' and tuple(model.layers[-1].output_shape) == (8, 3)
    assert tuple(model.layers[-1].parameters()[0].value.shape) == (10, 3)
