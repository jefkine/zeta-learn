# -*- coding: utf-8 -*-
"""FEAT-010 AC-01 (signature and attributes) and AC-02 (structure with experts): spec section 4 and the rows of section 5."""

import inspect
import itertools

import numpy as np
import pytest

import f10common as common

COMBOS    = list(itertools.product(common.POSITIONALS, common.NORMALIZATIONS, [0.0, 0.25]))
COMBO_IDS = ['{}-{}-dropout{}'.format(*c) for c in COMBOS]


# ------------------------------------------------------------------ AC-01

def test_ac01_the_two_new_arguments_follow_the_feat_007_arguments_and_default_to_none():
    """AC-01: inspect.signature(GPT): the first 13 names are those of FEAT-007 in order (vocab_size .. layer_prefix) with their defaults,
    and num_experts, expert_top_k come directly after them in this order, both with default None. Arguments that a later task adds after
    expert_top_k are tolerated (nothing is said about names after the 15th)."""
    sig   = inspect.signature(common.gpt_class())
    names = list(sig.parameters)
    assert names[:13] == common.FEAT007_ARGS, names
    assert names[13:15] == ['num_experts', 'expert_top_k'], names
    assert sig.parameters['num_experts'].default is None and sig.parameters['expert_top_k'].default is None
    defaults = {n: sig.parameters[n].default for n in common.FEAT007_ARGS[5:]}
    assert defaults == {'units': None, 'activation': 'gelu', 'dropout': 0.0, 'normalization': 'layer', 'positional': 'learned',
                        'init_method': 'glorot_uniform', 'model_name': 'ztlearn_gpt', 'layer_prefix': ''}
    for n in common.FEAT007_ARGS[:5]:
        assert sig.parameters[n].default is inspect.Parameter.empty, n
    for n in names[13:]:
        assert sig.parameters[n].kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)


def test_ac01_the_two_arguments_can_be_given_by_position_as_the_last_two():
    """AC-01 / section 15: GPT(10, 8, 16, 2, 4, None, 'gelu', 0.0, 'layer', 'learned', 'glorot_uniform', 'ztlearn_gpt', '', 3, 2) builds a model
    with num_experts 3 and expert_top_k 2: the 14th and 15th positional arguments are the two new ones, no earlier position changed meaning."""
    common.setup('numpy', 'manual', 'float32')
    model = common.gpt_class()(10, 8, 16, 2, 4, None, 'gelu', 0.0, 'layer', 'learned', 'glorot_uniform', 'ztlearn_gpt', '', 3, 2)
    assert model.num_experts == 3 and model.expert_top_k == 2
    assert model.model_name == 'ztlearn_gpt' and model.layer_prefix == '' and model.init_method == 'glorot_uniform'


def test_ac01_attributes_hold_the_values_given_and_none_by_default():
    """AC-01 / FR-03: model.num_experts and model.expert_top_k are None for GPT(10, 8, 16, 2, 4), (4, None) for num_experts = 4 and (4, 2) for
    num_experts = 4, expert_top_k = 2; the values are ints; the FEAT-007 attributes still hold."""
    common.setup('numpy', 'manual', 'float32')
    plain = common.make_gpt()
    assert plain.num_experts is None and plain.expert_top_k is None
    all_experts = common.make_gpt(num_experts = 4)
    assert all_experts.num_experts == 4 and type(all_experts.num_experts) is int and all_experts.expert_top_k is None
    top = common.make_gpt(num_experts = 4, expert_top_k = 2)
    assert top.num_experts == 4 and top.expert_top_k == 2 and type(top.expert_top_k) is int
    assert (top.vocab_size, top.max_length, top.embedding_dim, top.num_layers, top.num_heads) == (10, 8, 16, 2, 4)


def test_ac01_the_attributes_survive_the_use_of_the_model():
    """AC-01 / FR-03: compile, one training step and generate do not change the attributes."""
    common.setup('numpy', 'manual', 'float64')
    model = common.make_gpt(common.EQ, num_experts = 3, expert_top_k = 2)
    model.compile(optimizer = common.optimizer())
    x = common.tokens_np(4, 5, 7)
    model.train_on_batch(x, x, epoch_num = 1, batch_num = 1, batch_size = 4)
    model.generate(x[:, :2], 3, temperature = 0)
    assert model.num_experts == 3 and model.expert_top_k == 2


def test_ac01_numpy_integers_are_accepted_as_integers():
    """AC-01 / section 9 (interpretation: numbers.Integral, as the other integer arguments of GPT and MixtureOfExperts): np.int64 values for
    num_experts and expert_top_k build the model and the attributes compare equal to the ints."""
    common.setup('numpy', 'manual', 'float32')
    model = common.make_gpt(num_experts = np.int64(3), expert_top_k = np.int32(2))
    assert model.num_experts == 3 and model.expert_top_k == 2


# ------------------------------------------------------------------ AC-02

def test_ac02_section_5_row_two_six_layers_of_the_same_classes_and_logits_of_shape_n_t_10():
    """AC-02 / section 5: GPT(10, 8, 16, 2, 4, num_experts = 4) has 6 layers of the same classes as without experts (Embedding,
    PositionalEmbedding, two TransformerBlock, LayerNormalization, Dense); each block's feed_forward sublayer is a MixtureOfExperts with 4
    experts, top_k None; the output shape of the last layer is (8, 10) and the logits of a forward pass are (N, T, 10)."""
    from ztlearn.dl import layers as L
    common.setup('numpy', 'manual', 'float32')
    plain = common.make_gpt()
    model = common.make_gpt(num_experts = 4)
    assert [type(l) for l in model.layers] == [type(l) for l in plain.layers] == \
        [L.Embedding, L.PositionalEmbedding, L.TransformerBlock, L.TransformerBlock, L.LayerNormalization, L.Dense]
    assert [l.name for l in model.layers] == [l.name for l in plain.layers]
    moes = common.moe_layers(model)
    assert len(moes) == 2
    for moe in moes:
        assert type(moe) is L.MixtureOfExperts and moe.num_experts == 4 and moe.top_k is None
    assert tuple(model.layers[-1].output_shape) == (8, 10)
    x = common.tokens_np(3, 8, 10)
    assert common.to_np(model.forward(x)).shape == (3, 8, 10)
    assert common.to_np(model.forward(x[:, :5])).shape == (3, 5, 10)


def test_ac02_section_5_row_three_top_k_two_gives_two_non_zero_gate_weights_per_position():
    """AC-02 / section 5: GPT(10, 8, 16, 2, 4, num_experts = 4, expert_top_k = 2): every MixtureOfExperts has top_k 2, and after a forward pass
    each block's feed_forward.gate_weights has shape (N, T, 4) and exactly 2 non-zero entries per position."""
    from ztlearn.dl import layers as L
    common.setup('numpy', 'manual', 'float32')
    model = common.make_gpt(num_experts = 4, expert_top_k = 2)
    moes = common.moe_layers(model)
    assert all(type(m) is L.MixtureOfExperts and m.top_k == 2 and m.num_experts == 4 for m in moes)
    assert all(m.gate_weights is None for m in moes)
    model.forward(common.tokens_np(3, 8, 10))
    for moe in moes:
        w = common.to_np(moe.gate_weights)
        assert w.shape == (3, 8, 4)
        assert np.all(np.count_nonzero(w, axis = -1) == 2)
        assert np.allclose(w.sum(axis = -1), 1.0, atol = 1e-5)


def test_ac02_section_5_row_four_units_and_activation_configure_every_expert():
    """AC-02 / section 5: GPT(10, 8, 16, 2, 4, units = 8, activation = 'relu', num_experts = 3): the MixtureOfExperts has units 8 and activation
    'relu', and every one of its 3 experts is a FeedForward with units 8 and activation 'relu'; the gate is a Dense of 3 units."""
    from ztlearn.dl import layers as L
    common.setup('numpy', 'manual', 'float32')
    model = common.make_gpt(units = 8, activation = 'relu', num_experts = 3)
    for moe in common.moe_layers(model):
        assert (moe.units, moe.activation, moe.num_experts) == (8, 'relu', 3)
        experts = [s for s in moe.sublayers() if '/expert_' in s.name]
        assert [s.name.rsplit('/', 1)[1] for s in experts] == ['expert_0', 'expert_1', 'expert_2']
        for e in experts:
            assert type(e) is L.FeedForward and (e.units, e.activation) == (8, 'relu')
        gate = common.sub(moe, 'gate')
        assert type(gate) is L.Dense and gate.units == 3


def test_ac02_default_units_and_activation_reach_the_experts():
    """AC-02: without units and activation the experts are FeedForward(None, 'gelu') (the hidden width is 4 * embedding_dim = 64)."""
    common.setup('numpy', 'manual', 'float32')
    model = common.make_gpt(num_experts = 2)
    for moe in common.moe_layers(model):
        assert (moe.units, moe.activation) == (None, 'gelu')
    shapes = {p.name: tuple(p.value.shape) for p in model.parameters()}
    assert shapes['transformerblock_1/feed_forward/expert_1/hidden/weights'] == (16, 64)
    assert shapes['transformerblock_2/feed_forward/expert_0/output/weights'] == (64, 16)


def test_ac02_one_expert_works():
    """AC-02 / section 5: GPT(..., num_experts = 1) works (with expert_top_k None and with expert_top_k = 1): one expert per block, logits
    (N, T, 10), and the single gate weight is 1 at every position."""
    common.setup('numpy', 'manual', 'float32')
    for top in (None, 1):
        model = common.make_gpt(num_experts = 1, expert_top_k = top)
        assert [m.num_experts for m in common.moe_layers(model)] == [1, 1]
        out = common.to_np(model.forward(common.tokens_np(2, 8, 10)))
        assert out.shape == (2, 8, 10) and np.all(np.isfinite(out))
        for moe in common.moe_layers(model):
            assert np.allclose(common.to_np(moe.gate_weights), 1.0)


def test_ac02_expert_top_k_equal_to_num_experts_keeps_every_expert():
    """AC-02 / section 8: expert_top_k = num_experts builds; after a forward pass every gate weight is non-zero."""
    common.setup('numpy', 'manual', 'float32')
    model = common.make_gpt(num_experts = 3, expert_top_k = 3)
    model.forward(common.tokens_np(2, 8, 10))
    for moe in common.moe_layers(model):
        assert moe.top_k == 3 and np.all(common.to_np(moe.gate_weights) > 0)


def test_ac02_blocks_do_not_share_an_instance():
    """AC-02: the MixtureOfExperts of different blocks are different objects, and so are their gates, experts and parameter arrays; the
    blocks' feed_forward sublayers have different names."""
    common.setup('numpy', 'manual', 'float32')
    model = common.make_gpt(num_layers = 3, num_experts = 2)
    moes = common.moe_layers(model)
    assert len({id(m) for m in moes}) == 3 and len({m.name for m in moes}) == 3
    assert len({id(common.sub(m, 'gate')) for m in moes}) == 3
    params = [p for m in moes for p in m.parameters()]
    assert len({id(p) for p in params}) == len(params) and len({id(p.value) for p in params}) == len(params)
    assert len({id(b) for b in model.layers if type(b).__name__ == 'TransformerBlock'}) == 3


@pytest.mark.parametrize('positional, normalization, dropout', COMBOS, ids = COMBO_IDS)
def test_ac02_parameter_names_are_unique_and_are_those_the_layers_give(positional, normalization, dropout):
    """AC-02 / section 4: parameter names are unique and, for 2 blocks with 3 experts, are exactly the embedding table, the positional table
    (learned only), per block norm_1 / attention (query, key, value, output) / norm_2 / feed_forward/gate and feed_forward/expert_<i>/hidden and
    /output (weights and bias each), the final norm and dense_1/weights and dense_1/bias; Dropout adds no parameter."""
    common.setup('numpy', 'manual', 'float32')
    model = common.make_gpt(num_experts = 3, positional = positional, normalization = normalization, dropout = dropout)
    names = [p.name for p in model.parameters()]
    assert len(names) == len(set(names))
    assert sorted(names) == common.expected_names(2, 3, positional, normalization)


def test_ac02_parameter_shapes_follow_the_layers():
    """AC-02: gate weights (D, E) and bias (1, E); expert hidden weights (D, 4D) and bias (1, 4D); expert output weights (4D, D) and bias (1, D);
    for units = 8: hidden (D, 8), output (8, D); D = 16, E = 3."""
    common.setup('numpy', 'manual', 'float32')
    for units, hidden in ((None, 64), (8, 8)):
        shapes = {p.name: tuple(p.value.shape) for p in common.make_gpt(units = units, num_experts = 3).parameters()}
        base = 'transformerblock_2/feed_forward/'
        assert shapes[base + 'gate/weights'] == (16, 3) and shapes[base + 'gate/bias'] == (1, 3)
        for e in range(3):
            assert shapes[base + 'expert_{}/hidden/weights'.format(e)] == (16, hidden)
            assert shapes[base + 'expert_{}/hidden/bias'.format(e)] == (1, hidden)
            assert shapes[base + 'expert_{}/output/weights'.format(e)] == (hidden, 16)
            assert shapes[base + 'expert_{}/output/bias'.format(e)] == (1, 16)


@pytest.mark.parametrize('positional', common.POSITIONALS)
@pytest.mark.parametrize('normalization', common.NORMALIZATIONS)
@pytest.mark.parametrize('units', [None, 8])
def test_ac02_the_parameter_count_follows_from_the_sizes(positional, normalization, units):
    """AC-02: the number of scalar weights equals the count worked out here from the sizes (V, L, D, blocks, heads, units, E)."""
    common.setup('numpy', 'manual', 'float32')
    model = common.make_gpt(units = units, num_experts = 3, positional = positional, normalization = normalization)
    assert common.parameter_count(model) == common.expected_count(10, 8, 16, 2, 4, units, 3, positional, normalization)


def test_ac02_the_experts_add_the_weights_of_the_other_experts_and_the_gate_to_the_plain_count():
    """AC-02: the count with E experts is the plain count plus, per block, the gate (D * E + E) and (E - 1) more feed-forward networks."""
    common.setup('numpy', 'manual', 'float32')
    plain = common.parameter_count(common.make_gpt())
    ff    = 16 * 64 + 64 + 64 * 16 + 16
    for experts in (1, 2, 5):
        got = common.parameter_count(common.make_gpt(num_experts = experts))
        assert got == plain + 2 * (16 * experts + experts + (experts - 1) * ff), (experts, got)


def test_ac02_dropout_adds_a_dropout_layer_and_the_blocks_dropout_sublayers():
    """AC-02 / section 8: with dropout = 0.1 there are 7 top-level layers (Dropout third) and each block has dropout_1 and dropout_2 beside
    its MixtureOfExperts; without dropout it has neither."""
    from ztlearn.dl import layers as L
    common.setup('numpy', 'manual', 'float32')
    model = common.make_gpt(num_experts = 2, dropout = 0.1)
    assert len(model.layers) == 7 and isinstance(model.layers[2], L.Dropout)
    for block in [l for l in model.layers if isinstance(l, L.TransformerBlock)]:
        shorts = [s.name.rsplit('/', 1)[1] for s in block.sublayers()]
        assert shorts == ['norm_1', 'attention', 'norm_2', 'feed_forward', 'dropout_1', 'dropout_2'], shorts
        assert block.dropout == 0.1 and block.causal is True
    plain = common.make_gpt(num_experts = 2)
    for block in [l for l in plain.layers if isinstance(l, L.TransformerBlock)]:
        assert [s.name.rsplit('/', 1)[1] for s in block.sublayers()] == ['norm_1', 'attention', 'norm_2', 'feed_forward']


@pytest.mark.parametrize('positional, normalization', [('learned', 'layer'), ('sinusoidal', 'rms')])
def test_ac02_blocks_are_causal_and_get_heads_and_normalization(positional, normalization):
    """AC-02: every TransformerBlock has causal = True, num_heads and normalization from the constructor, also with experts; with
    num_layers = 1 the model has 5 layers (Embedding, positional layer, one block, final norm, Dense) and one MixtureOfExperts."""
    from ztlearn.dl import layers as L
    common.setup('numpy', 'manual', 'float32')
    model = common.make_gpt(num_layers = 1, num_experts = 2, positional = positional, normalization = normalization)
    assert len(model.layers) == 5
    block = model.layers[2]
    assert isinstance(block, L.TransformerBlock) and block.causal is True and block.num_heads == 4 and block.normalization == normalization
    assert len(common.moe_layers(model)) == 1


def test_ac02_a_prefix_names_every_layer_and_two_models_with_different_prefixes_coexist():
    """AC-02 / section 8: with layer_prefix 'a_' and 'b_' (one with experts, one without, and two with experts) the parameter names carry the
    prefix, the two models share no name, and both compile."""
    common.setup('numpy', 'manual', 'float32')
    a = common.make_gpt(layer_prefix = 'a_', num_experts = 2)
    b = common.make_gpt(layer_prefix = 'b_', num_experts = 3, expert_top_k = 2)
    c = common.make_gpt(layer_prefix = 'c_')
    assert sorted(p.name for p in a.parameters()) == common.expected_names(2, 2, prefix = 'a_')
    assert sorted(p.name for p in b.parameters()) == common.expected_names(2, 3, prefix = 'b_')
    names = [{p.name for p in m.parameters()} for m in (a, b, c)]
    assert not (names[0] & names[1]) and not (names[0] & names[2]) and not (names[1] & names[2])
    for m in (a, b, c):
        m.compile(optimizer = common.optimizer())
    assert 'a_transformerblock_1/feed_forward/gate/weights' in names[0]


def test_ac02_summary_runs(capsys):
    """AC-02: summary() of a model with experts prints a table that names TransformerBlock, and the trainable setter reaches every parameter
    (the gates and the experts included)."""
    common.setup('numpy', 'manual', 'float32')
    model = common.make_gpt(num_experts = 3, expert_top_k = 2)
    model.summary()
    out = capsys.readouterr().out
    assert 'transformerblock' in out.lower().replace(' ', '')
    model.trainable = False
    assert all(not p.trainable for p in model.parameters())
    gates = [p for p in model.parameters() if '/feed_forward/gate/' in p.name]
    experts = [p for p in model.parameters() if '/feed_forward/expert_' in p.name]
    assert len(gates) == 4 and len(experts) == 2 * 3 * 4
    model.trainable = True
    assert all(p.trainable for p in model.parameters())


def test_ac02_the_default_model_has_no_mixture_of_experts():
    """AC-02 / FR-02: without num_experts no block has a MixtureOfExperts; the feed_forward sublayer is a FeedForward with hidden, activation and
    output sublayers."""
    from ztlearn.dl import layers as L
    common.setup('numpy', 'manual', 'float32')
    for moe in common.moe_layers(common.make_gpt()):
        assert type(moe) is L.FeedForward
        assert [s.name.rsplit('/', 1)[1] for s in moe.sublayers()] == ['hidden', 'activation', 'output']
