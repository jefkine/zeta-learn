# -*- coding: utf-8 -*-
"""FEAT-012 AC-06: GPT structure with positional = 'rotary': no positional layer, every block's attention has rotary True, the parameter names
are those of the 'sinusoidal' model with the layer numbering that implies, the parameter count is max_length * embedding_dim below that of
'learned'; summary runs; with the other two values no attention layer has rotary True."""

import inspect

import pytest

import f12common as common


def attentions(model):
    return [l for l in model.all_layers() if type(l).__name__ == 'MultiHeadAttention']


def blocks(model):
    return [l for l in model.layers if type(l).__name__ == 'TransformerBlock']


def test_ac06_the_signature_of_gpt_is_unchanged_up_to_tie_weights():
    """AC-06 / spec section 4 (the signature does not change): the first 16 parameters of GPT and their order are those of ae180a0 and the
    default of positional is 'learned'; arguments added later are tolerated."""
    params = inspect.signature(common.gpt_class()).parameters
    assert list(params)[:16] == common.GPT_ARGS_16
    assert params['positional'].default == 'learned'


def test_ac06_the_layers_of_a_rotary_gpt_are_embedding_blocks_norm_dense():
    """AC-06 / FR-04 / spec section 5: GPT(10, 8, 16, 2, 4, positional = 'rotary') has the layers Embedding, 2 TransformerBlock,
    LayerNormalization, Dense (no positional layer of any kind), named embedding_1, transformerblock_1, transformerblock_2,
    layernormalization_1, dense_1; the logits are (N, T, 10)."""
    from ztlearn.dl import layers as L
    common.setup('numpy', 'manual', 'float32')
    model = common.make_gpt(positional = 'rotary')
    assert [type(l) for l in model.layers] == [L.Embedding, L.TransformerBlock, L.TransformerBlock, L.LayerNormalization, L.Dense]
    assert [l.name for l in model.layers] == ['embedding_1', 'transformerblock_1', 'transformerblock_2', 'layernormalization_1', 'dense_1']
    assert not [l for l in model.all_layers() if type(l).__name__.startswith('Positional')]
    out = common.to_np(model.forward(common.tokens_np(3, 8, 10), training = False))
    assert out.shape == (3, 8, 10)
    assert common.to_np(model.forward(common.tokens_np(3, 5, 10), training = False)).shape == (3, 5, 10)


def test_ac06_every_block_attention_has_rotary_true_and_the_blocks_too():
    """AC-06 / FR-04: in a rotary GPT every TransformerBlock has rotary True, its attention sublayer is a causal MultiHeadAttention with
    rotary True (num_layers = 1, 2 and 3), and there is one attention per block."""
    common.setup('numpy', 'manual', 'float32')
    for n in (1, 2, 3):
        model = common.make_gpt(num_layers = n, positional = 'rotary')
        assert len(blocks(model)) == n and len(attentions(model)) == n
        assert all(b.rotary is True for b in blocks(model))
        assert all(a.rotary is True and a.causal is True for a in attentions(model))


@pytest.mark.parametrize('positional', ['learned', 'sinusoidal'])
def test_ac06_with_the_other_two_values_no_attention_layer_has_rotary_true(positional):
    """AC-06 / FR-04 / FR-05: with 'learned' and 'sinusoidal' (and with positional not given) every block and attention has rotary False and
    the positional layer is present."""
    from ztlearn.dl import layers as L
    common.setup('numpy', 'manual', 'float32')
    for model in (common.make_gpt(positional = positional), common.make_gpt(positional = positional, num_experts = 2)):
        assert attentions(model) and not any(a.rotary for a in attentions(model))
        assert not any(b.rotary for b in blocks(model))
        assert type(model.layers[1]) is (L.PositionalEmbedding if positional == 'learned' else L.PositionalEncoding)
    assert not any(a.rotary for a in attentions(common.make_gpt()))


@pytest.mark.parametrize('normalization', common.NORMALIZATIONS)
@pytest.mark.parametrize('experts', [None, 3], ids = ['plain', 'experts'])
@pytest.mark.parametrize('tie', [False, True], ids = ['untied', 'tied'])
def test_ac06_the_parameter_names_are_those_of_the_sinusoidal_model(normalization, experts, tie):
    """AC-06: the parameter names of a rotary GPT are exactly (as a list, in order) those of the 'sinusoidal' model of the same sizes, which
    equal the closed list of f12common.expected_names (no positionalembedding_1/weights), with both normalizations, with experts and
    with tie_weights."""
    common.setup('numpy', 'manual', 'float32')
    kwargs = dict(normalization = normalization, num_experts = experts, tie_weights = tie)
    rotary = common.make_gpt(positional = 'rotary', **kwargs)
    sinus  = common.make_gpt(positional = 'sinusoidal', **kwargs)
    names  = [p.name for p in rotary.parameters()]
    assert names == [p.name for p in sinus.parameters()]
    assert sorted(names) == common.expected_names(2, experts, 'rotary', normalization, tie = tie)
    assert [tuple(p.value.shape) for p in rotary.parameters()] == [tuple(p.value.shape) for p in sinus.parameters()]


def test_ac06_the_parameter_count_is_max_length_times_embedding_dim_below_the_learned_model():
    """AC-06 / spec section 4: for GPT(10, 8, 16, 2, 4) the rotary model has 8 * 16 = 128 fewer parameters than 'learned', the same number as
    'sinusoidal', and the count equals the closed formula; the same difference for other sizes and with tie_weights."""
    common.setup('numpy', 'manual', 'float32')
    for sizes in (common.SPEC, dict(vocab_size = 7, max_length = 5, embedding_dim = 8, num_layers = 1, num_heads = 2, units = 8),
                  dict(vocab_size = 12, max_length = 11, embedding_dim = 12, num_layers = 3, num_heads = 3)):
        rot, learned, sinus = (common.parameter_count(common.make_gpt(sizes, positional = p)) for p in ('rotary', 'learned', 'sinusoidal'))
        assert learned - rot == sizes['max_length'] * sizes['embedding_dim'] and rot == sinus
        assert rot == common.expected_count(sizes['vocab_size'], sizes['max_length'], sizes['embedding_dim'], sizes['num_layers'],
                                            sizes['num_heads'], sizes.get('units'), positional = 'rotary')
    tied_r, tied_l = (common.parameter_count(common.make_gpt(positional = p, tie_weights = True)) for p in ('rotary', 'learned'))
    assert tied_l - tied_r == 8 * 16


def test_ac06_dropout_adds_a_dropout_layer_after_the_embedding_and_no_positional_one():
    """AC-06 / spec section 4: with dropout > 0 the layers are Embedding, Dropout, the blocks, the final norm and the output layer; the
    blocks have their own dropout sublayers; rotary is True in each block."""
    from ztlearn.dl import layers as L
    common.setup('numpy', 'manual', 'float32')
    model = common.make_gpt(positional = 'rotary', dropout = 0.2)
    assert [type(l) for l in model.layers] == [L.Embedding, L.Dropout, L.TransformerBlock, L.TransformerBlock, L.LayerNormalization, L.Dense]
    assert all(a.rotary for a in attentions(model))


def test_ac06_the_attributes_and_the_model_options_still_hold_with_rotary():
    """AC-06: a rotary GPT keeps the attributes vocab_size, max_length, embedding_dim, num_layers, num_heads, num_experts, expert_top_k and
    tie_weights, works with experts and expert_top_k and with tie_weights = True (last layer TiedDense), and has the model name and prefix
    as given."""
    common.setup('numpy', 'manual', 'float32')
    model = common.make_gpt(positional = 'rotary', num_experts = 3, expert_top_k = 2, tie_weights = True, layer_prefix = 'r_')
    assert (model.vocab_size, model.max_length, model.embedding_dim, model.num_layers, model.num_heads) == (10, 8, 16, 2, 4)
    assert (model.num_experts, model.expert_top_k, model.tie_weights) == (3, 2, True)
    assert type(model.layers[-1]).__name__ == 'TiedDense'
    assert [l.name for l in model.layers][:2] == ['r_embedding_1', 'r_transformerblock_1']
    assert sorted(p.name for p in model.parameters()) == common.expected_names(2, 3, 'rotary', prefix = 'r_', tie = True)


def test_ac06_summary_runs(capsys):
    """AC-06: model.summary() of a rotary GPT prints a table that names the blocks and does not name a positional layer; with 'learned' it
    names PositionalEmbedding."""
    common.setup('numpy', 'manual', 'float32')
    common.make_gpt(positional = 'rotary').summary('rotary_gpt')
    text = capsys.readouterr().out
    assert 'TransformerBlock' in text and 'Embedding' in text and 'Positional' not in text
    common.make_gpt(positional = 'learned').summary('learned_gpt')
    assert 'Positional' in capsys.readouterr().out


@pytest.mark.parametrize('backend_name', common.BACKENDS)
def test_ac06_the_model_trains_and_predicts_for_every_length_up_to_max_length(backend_name):
    """AC-06: a rotary GPT forward pass works for sequence lengths 1 to max_length (and gives different logits at a given position than
    the 'sinusoidal' model with the same other weights: the scheme is in effect), on both backends."""
    import numpy as np
    common.setup(backend_name, 'manual', 'float64')
    rot, sin = common.make_gpt(positional = 'rotary'), common.make_gpt(positional = 'sinusoidal')
    common.seed_random(rot, 3, 0.8)
    common.seed_random(sin, 3, 0.8)
    for t in range(1, 9):
        x = common.tokens_np(2, t, 10, seed = t)
        out = common.to_np(rot.forward(x, training = False))
        assert out.shape == (2, t, 10) and np.all(np.isfinite(out))
    x = common.tokens_np(2, 8, 10)
    assert np.abs(common.to_np(rot.forward(x)) - common.to_np(sin.forward(x))).max() > 1e-3
