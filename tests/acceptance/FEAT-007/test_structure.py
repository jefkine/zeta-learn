# -*- coding: utf-8 -*-
"""FEAT-007 AC-01: the structure of GPT (section 4 table, section 5 rows)."""

import inspect
import itertools

import pytest

import f7common as common

COMBOS = list(itertools.product(common.POSITIONALS, common.NORMALIZATIONS, [0.0, 0.25]))
COMBO_IDS = ['{}-{}-dropout{}'.format(*c) for c in COMBOS]


def test_ac01_gpt_is_exported_from_ztlearn_dl_models_and_is_a_sequential_subclass():
    """AC-01 / FR-01 / FR-09: GPT is importable from ztlearn.dl.models, is a class, and a subclass of Sequential (and of Trainer)."""
    from ztlearn.dl import models
    from ztlearn.dl.models import GPT, Sequential
    assert inspect.isclass(GPT) and issubclass(GPT, Sequential)
    assert models.GPT is GPT


def test_ac01_the_constructor_signature_and_defaults_are_those_of_section_4():
    """AC-01: inspect.signature(GPT) lists vocab_size, max_length, embedding_dim, num_layers, num_heads (no default), then units = None,
    activation = 'gelu', dropout = 0.0, normalization = 'layer', positional = 'learned', init_method = 'glorot_uniform',
    model_name = 'ztlearn_gpt', layer_prefix = '', in this order; FEAT-010 adds num_experts = None and expert_top_k = None after
    layer_prefix, in this order. Only the first 15 names and their defaults are compared: arguments that later tasks add after
    expert_top_k are tolerated (FEAT-011 adds tie_weights)."""
    sig = inspect.signature(common.gpt_class())
    names = list(sig.parameters)
    assert names[:15] == ['vocab_size', 'max_length', 'embedding_dim', 'num_layers', 'num_heads', 'units', 'activation', 'dropout',
                     'normalization', 'positional', 'init_method', 'model_name', 'layer_prefix', 'num_experts', 'expert_top_k']
    for n in names[:5]:
        assert sig.parameters[n].default is inspect.Parameter.empty, n
    defaults = {n: sig.parameters[n].default for n in names[5:15]}
    assert defaults == {'units': None, 'activation': 'gelu', 'dropout': 0.0, 'normalization': 'layer', 'positional': 'learned',
                        'init_method': 'glorot_uniform', 'model_name': 'ztlearn_gpt', 'layer_prefix': '', 'num_experts': None,
                        'expert_top_k': None}
    assert defaults['dropout'] == 0.0 and isinstance(defaults['dropout'], float)


def test_ac01_a_default_model_holds_the_attributes_and_the_defaults_of_section_4():
    """AC-01: the attributes vocab_size, max_length, embedding_dim, num_layers, num_heads hold the constructor's values; init_method is
    'glorot_uniform', model_name 'ztlearn_gpt', layer_prefix ''; nothing is compiled yet."""
    common.setup('numpy', 'manual', 'float32')
    model = common.gpt_class()(10, 8, 16, 2, 4)
    assert (model.vocab_size, model.max_length, model.embedding_dim, model.num_layers, model.num_heads) == (10, 8, 16, 2, 4)
    assert model.init_method == 'glorot_uniform' and model.model_name == 'ztlearn_gpt' and model.layer_prefix == ''
    other = common.gpt_class()(11, 5, 6, 3, 3, model_name = 'my_gpt', init_method = 'he_normal')
    assert (other.vocab_size, other.max_length, other.embedding_dim, other.num_layers, other.num_heads) == (11, 5, 6, 3, 3)
    assert other.model_name == 'my_gpt' and other.init_method == 'he_normal'


def test_ac01_section_5_row_one_six_layers_and_the_output_shape():
    """AC-01 / section 5: GPT(10, 8, 16, 2, 4) has 6 top-level layers: Embedding, PositionalEmbedding, two TransformerBlock, LayerNormalization, Dense; the output shape of the last layer is (8, 10)."""
    from ztlearn.dl import layers as L
    common.setup('numpy', 'manual', 'float32')
    model = common.gpt_class()(10, 8, 16, 2, 4)
    assert len(model.layers) == 6
    assert [type(l) for l in model.layers] == [L.Embedding, L.PositionalEmbedding, L.TransformerBlock, L.TransformerBlock,
                                               L.LayerNormalization, L.Dense]
    assert tuple(model.layers[-1].output_shape) == (8, 10)


def test_ac01_section_5_row_two_dropout_adds_a_dropout_layer_as_the_third():
    """AC-01 / section 5: GPT(10, 8, 16, 2, 4, dropout = 0.1) has 7 top-level layers and the third is a Dropout with drop 0.1."""
    from ztlearn.dl import layers as L
    common.setup('numpy', 'manual', 'float32')
    model = common.gpt_class()(10, 8, 16, 2, 4, dropout = 0.1)
    assert len(model.layers) == 7
    assert isinstance(model.layers[2], L.Dropout) and model.layers[2].drop == 0.1
    assert [type(l) for l in model.layers[:2]] == [L.Embedding, L.PositionalEmbedding]
    assert [type(l) for l in model.layers[3:]] == [L.TransformerBlock, L.TransformerBlock, L.LayerNormalization, L.Dense]


def test_ac01_section_5_row_three_heads_that_do_not_divide_the_width_raise_value_error():
    """AC-01 / section 5: GPT(10, 8, 16, 2, 3) raises ValueError (3 does not divide 16)."""
    common.setup('numpy', 'manual', 'float32')
    with pytest.raises(ValueError):
        common.gpt_class()(10, 8, 16, 2, 3)


@pytest.mark.parametrize('positional, normalization, dropout', COMBOS, ids = COMBO_IDS)
def test_ac01_layer_classes_order_and_names_for_every_combination(positional, normalization, dropout):
    """AC-01: for each positional, normalization and dropout (0 and above 0) the top-level layers are, in order: Embedding, PositionalEmbedding or PositionalEncoding, Dropout (only when dropout > 0), num_layers x TransformerBlock, LayerNormalization or RMSNorm, Dense; named embedding_1, positionalembedding_1 / positionalencoding_1, transformerblock_1 .. _3, layernormalization_1 / rmsnorm_1, dense_1."""
    from ztlearn.dl import layers as L
    common.setup('numpy', 'manual', 'float32')
    model = common.make_gpt(num_layers = 3, positional = positional, normalization = normalization, dropout = dropout)
    want_pos   = (L.PositionalEmbedding, 'positionalembedding_1') if positional == 'learned' else (L.PositionalEncoding, 'positionalencoding_1')
    want_norm  = (L.LayerNormalization, 'layernormalization_1') if normalization == 'layer' else (L.RMSNorm, 'rmsnorm_1')
    classes    = [L.Embedding, want_pos[0]] + ([L.Dropout] if dropout > 0 else []) + [L.TransformerBlock] * 3 + [want_norm[0], L.Dense]
    names      = ['embedding_1', want_pos[1]] + (['dropout_1'] if dropout > 0 else []) + ['transformerblock_{}'.format(i) for i in (1, 2, 3)] \
                 + [want_norm[1], 'dense_1']
    assert [type(l) for l in model.layers] == classes
    assert [l.name for l in model.layers] == names
    assert not any(isinstance(l, L.Activation) for l in model.layers), 'the model must not end in (or contain) an activation layer'


@pytest.mark.parametrize('positional, normalization, dropout', COMBOS, ids = COMBO_IDS)
def test_ac01_the_blocks_are_causal_and_receive_the_arguments(positional, normalization, dropout):
    """AC-01: every TransformerBlock has causal = True and gets num_heads, units, activation, dropout and normalization from the constructor; the Embedding has input_dim = vocab_size, output_dim = embedding_dim, input_length = max_length; the positional table has max_length rows; the final Dense has vocab_size units and no activation."""
    from ztlearn.dl import layers as L
    common.setup('numpy', 'manual', 'float32')
    model = common.make_gpt(num_layers = 2, units = 24, activation = 'relu', positional = positional, normalization = normalization,
                            dropout = dropout)
    blocks = [l for l in model.layers if isinstance(l, L.TransformerBlock)]
    assert len(blocks) == 2
    for b in blocks:
        assert b.causal is True
        assert (b.num_heads, b.units, b.activation, b.dropout, b.normalization) == (4, 24, 'relu', dropout, normalization)
    emb = model.layers[0]
    assert (emb.input_dim, emb.output_dim, emb.input_length) == (10, 16, 8)
    if positional == 'learned':
        assert tuple(model.layers[1].weights.value.shape) == (8, 16)
    dense = model.layers[-1]
    assert dense.units == 10 and dense.layer_activation is None
    assert tuple(dense.output_shape) == (8, 10)


@pytest.mark.parametrize('positional, normalization, dropout', COMBOS, ids = COMBO_IDS)
def test_ac01_parameter_names_are_unique_and_are_those_of_the_layers(positional, normalization, dropout):
    """AC-01: parameter names are unique and are exactly the embedding table, the positional table (learned only), the 16 (layer norm) or 14 (RMSNorm) parameters of each block, the final norm's gain (and shift for layer norm) and dense_1/weights and dense_1/bias; Dropout adds none."""
    common.setup('numpy', 'manual', 'float32')
    model = common.make_gpt(num_layers = 2, positional = positional, normalization = normalization, dropout = dropout)
    names = [p.name for p in model.parameters()]
    assert len(names) == len(set(names))
    assert sorted(names) == common.expected_names(2, positional, normalization)


def test_ac01_a_prefix_names_every_layer_and_two_models_with_different_prefixes_coexist():
    """AC-01 / section 8: layer_prefix = 'a_' names the layers a_embedding_1, a_positionalembedding_1, a_transformerblock_1.., a_layernormalization_1, a_dense_1 and every parameter; two models with the prefixes 'a_' and 'b_' in one process have no parameter name in common, and a sub-model pair can be compiled."""
    common.setup('numpy', 'manual', 'float32')
    a = common.make_gpt(layer_prefix = 'a_')
    b = common.make_gpt(layer_prefix = 'b_')
    assert [l.name for l in a.layers] == ['a_embedding_1', 'a_positionalembedding_1', 'a_transformerblock_1', 'a_transformerblock_2',
                                          'a_layernormalization_1', 'a_dense_1']
    assert sorted(p.name for p in a.parameters()) == common.expected_names(2, prefix = 'a_')
    assert sorted(p.name for p in b.parameters()) == common.expected_names(2, prefix = 'b_')
    assert not {p.name for p in a.parameters()} & {p.name for p in b.parameters()}
    a.compile(optimizer = common.optimizer())
    b.compile(optimizer = common.optimizer())


@pytest.mark.parametrize('num_layers', [1, 3])
@pytest.mark.parametrize('num_heads', [1, 16])
def test_ac01_edge_sizes_build(num_layers, num_heads):
    """AC-01 / section 8: num_layers of 1 and 3, num_heads of 1 and embedding_dim build; the number of top-level layers is num_layers + 4."""
    common.setup('numpy', 'manual', 'float32')
    model = common.make_gpt(num_layers = num_layers, num_heads = num_heads)
    assert len(model.layers) == num_layers + 4
    assert model.num_layers == num_layers and model.num_heads == num_heads


def test_ac01_the_model_has_no_parameter_of_its_own_and_add_stays_available():
    """AC-01 / section 6: every parameter of the model belongs to a layer of the table (parameters() is the concatenation of the layers' parameters), and Sequential.add still works on a GPT (a layer appended after the constructor's layers is built and named)."""
    from ztlearn.dl.layers import Dense
    common.setup('numpy', 'manual', 'float32')
    model = common.make_gpt()
    assert [p.name for p in model.parameters()] == [p.name for l in model.layers for p in l.parameters()]
    model.add(Dense(5))
    assert model.layers[-1].name == 'dense_2' and tuple(model.layers[-1].output_shape) == (8, 5)


def test_ac01_a_gpt_compiles_summary_prints_and_the_trainable_setter_reaches_every_parameter(capsys):
    """AC-01 / FR-03: summary() prints a table that names the layer types, and the trainable setter sets every parameter."""
    common.setup('numpy', 'manual', 'float32')
    model = common.make_gpt()
    model.summary()
    out = capsys.readouterr().out
    assert 'TransformerBlock' in out.replace(' ', '') or 'transformerblock' in out.lower().replace(' ', '')
    model.trainable = False
    assert all(not p.trainable for p in model.parameters())
    model.trainable = True
    assert all(p.trainable for p in model.parameters())
