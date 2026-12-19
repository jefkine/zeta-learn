# -*- coding: utf-8 -*-
"""FEAT-015 AC-01: interface and structure (spec sections 4 and 5). Exports, constructor arguments (the leading names and defaults the spec gives;
arguments a later task adds after them are tolerated), the sublayers of EncoderDecoder by name, order, type and settings, no own parameter, the
three layers of Transformer, its attributes, output_shape, unique parameter names, the default loss of compile, and no cache interface. The
names of private attributes are the implementer's and are not looked at. Interpretations: encoder_norm is a LayerNormalization for
normalization = 'layer' and an RMSNorm for 'rms' (the spec says 'a final normalisation'); the position tables have at least s (source) and t
(target) rows and D columns."""

import inspect

import numpy as np
import pytest

import f15common as common

EMPTY = inspect.Parameter.empty

LAYER_ARGS     = ['source_vocab', 'target_vocab', 'source_length', 'embedding_dim', 'num_layers', 'num_heads', 'units', 'activation', 'dropout',
                  'normalization', 'positional', 'input_shape']
LAYER_DEFAULTS = [EMPTY] * 6 + [None, 'gelu', 0.0, 'layer', 'learned', None]
MODEL_ARGS     = ['source_vocab', 'target_vocab', 'source_length', 'target_length', 'embedding_dim', 'num_layers', 'num_heads', 'units', 'activation',
                  'dropout', 'normalization', 'positional', 'init_method', 'model_name', 'layer_prefix']
MODEL_DEFAULTS = [EMPTY] * 7 + [None, 'gelu', 0.0, 'layer', 'learned', 'glorot_uniform', 'ztlearn_transformer', '']


def test_ac01_the_names_are_exported_from_their_packages():
    """AC-01 / section 4 (Exports): EncoderDecoder is importable from ztlearn.dl.layers.transformer and ztlearn.dl.layers (the same class,
    a Layer subclass defined in transformer/encoder_decoder.py); Transformer from ztlearn.dl.models (a Sequential subclass defined in
    models/transformer.py); seq2seq_pairs from ztlearn.utils (a function defined in utils/tokenizer.py), once in ztlearn.utils.__all__."""
    from ztlearn.dl import layers, models
    from ztlearn.dl.layers import transformer
    import ztlearn.utils as utils
    assert layers.EncoderDecoder is transformer.EncoderDecoder
    assert inspect.isclass(layers.EncoderDecoder) and issubclass(layers.EncoderDecoder, layers.Layer) and layers.EncoderDecoder is not layers.Layer
    assert layers.EncoderDecoder.__module__ == 'ztlearn.dl.layers.transformer.encoder_decoder', layers.EncoderDecoder.__module__
    assert inspect.isclass(models.Transformer) and issubclass(models.Transformer, models.Sequential)
    assert models.Transformer.__module__ == 'ztlearn.dl.models.transformer', models.Transformer.__module__
    assert callable(utils.seq2seq_pairs) and inspect.isfunction(utils.seq2seq_pairs)
    assert utils.seq2seq_pairs.__module__ == 'ztlearn.utils.tokenizer', utils.seq2seq_pairs.__module__
    assert utils.__all__.count('seq2seq_pairs') == 1
    ns = {}
    exec('from ztlearn.utils import *', ns)
    assert 'seq2seq_pairs' in ns and 'CharTokenizer' in ns and 'next_token_pairs' in ns and 'perplexity' in ns


def test_ac01_the_earlier_names_are_still_exported():
    """AC-01 (control): the layers and models of the earlier tasks are still there (nothing was removed): ztlearn.dl.layers still has
    TransformerBlock, DecoderBlock, CrossAttention, PositionalEmbedding, Embedding and the norms; ztlearn.dl.models has Sequential and GPT."""
    from ztlearn.dl import layers, models
    for name in ('TransformerBlock', 'DecoderBlock', 'CrossAttention', 'PositionalEmbedding', 'PositionalEncoding', 'Embedding', 'LayerNormalization', 'RMSNorm', 'Dense'):
        assert hasattr(layers, name), name
    assert hasattr(models, 'Sequential') and hasattr(models, 'GPT')


def test_ac01_encoder_decoder_constructor_has_the_arguments_and_defaults_of_section_4():
    """AC-01: the first twelve parameters of EncoderDecoder are source_vocab, target_vocab, source_length, embedding_dim, num_layers, num_heads
    (no defaults), units (None), activation ('gelu'), dropout (0.0, a float), normalization ('layer'), positional ('learned') and input_shape
    (None); arguments added later after them are tolerated."""
    from ztlearn.dl.layers import EncoderDecoder
    params = inspect.signature(EncoderDecoder).parameters
    names  = list(params)
    assert names[:12] == LAYER_ARGS, names
    assert [params[n].default for n in names[:12]] == LAYER_DEFAULTS
    assert type(params['dropout'].default) is float


def test_ac01_transformer_constructor_has_the_arguments_and_defaults_of_section_4():
    """AC-01: the first fifteen parameters of Transformer are source_vocab, target_vocab, source_length, target_length, embedding_dim, num_layers,
    num_heads (no defaults), units (None), activation ('gelu'), dropout (0.0), normalization ('layer'), positional ('learned'), init_method
    ('glorot_uniform'), model_name ('ztlearn_transformer') and layer_prefix (''); later arguments are tolerated."""
    from ztlearn.dl.models import Transformer
    params = inspect.signature(Transformer).parameters
    names  = list(params)
    assert names[:15] == MODEL_ARGS, names
    assert [params[n].default for n in names[:15]] == MODEL_DEFAULTS
    assert type(params['dropout'].default) is float


def test_ac01_translate_compile_and_seq2seq_pairs_have_the_signatures_of_section_4():
    """AC-01: translate(source, start_token, max_new_tokens = None, temperature = 0.0, top_k = None) (the temperature default is a float),
    compile(loss = 'sparse_categorical_crossentropy', optimizer = {}) and seq2seq_pairs(source, target, start_token) (no defaults). The loss default may also be
    None (FEAT-016: the masked loss is chosen when pad_token is set, this one otherwise); the later arguments end_token and pad_token are tolerated."""
    from ztlearn.dl.models import Transformer
    from ztlearn.utils import seq2seq_pairs
    t = list(inspect.signature(Transformer.translate).parameters.items())[1:]
    assert [n for n, _ in t][:5] == ['source', 'start_token', 'max_new_tokens', 'temperature', 'top_k'], t
    assert [p.default for _, p in t][:5] == [EMPTY, EMPTY, None, 0.0, None]
    assert type(t[3][1].default) is float
    c = list(inspect.signature(Transformer.compile).parameters.items())[1:]
    assert [n for n, _ in c][:2] == ['loss', 'optimizer'] and c[0][1].default in ('sparse_categorical_crossentropy', None) and c[1][1].default == {}   # None: FEAT-016, approved at its Gate A
    s = list(inspect.signature(seq2seq_pairs).parameters.items())
    assert [n for n, _ in s][:3] == ['source', 'target', 'start_token'] and all(p.default is EMPTY for _, p in s[:3])


# ------------------------------------------------------------------ EncoderDecoder structure

@pytest.mark.parametrize('case_id', common.CASE_IDS)
def test_ac01_encoder_decoder_sublayers_names_order_types_and_settings(case_id):
    """AC-01 / section 4: the sublayers, in this order, named <layer>/<short>: source_embedding (Embedding(source_vocab, D)),
    source_positions (PositionalEmbedding for 'learned', PositionalEncoding for 'sinusoidal'), encoder_1 .. encoder_n (TransformerBlock, causal
    False, with num_heads, units, activation, dropout and normalization of the layer), encoder_norm (LayerNormalization for 'layer', RMSNorm for
    'rms'), target_embedding (Embedding(target_vocab, D)), target_positions, decoder_1 .. decoder_n (DecoderBlock, causal True, same settings)."""
    from ztlearn.dl.layers import (Embedding, PositionalEmbedding, PositionalEncoding, TransformerBlock, DecoderBlock, LayerNormalization, RMSNorm)
    case = common.CASES[case_id]
    common.setup('numpy', 'manual', 'float32')
    layer = common.make_layer(case, name = 'ed')
    n     = case['layers']
    want  = (['source_embedding', 'source_positions'] + ['encoder_{}'.format(i) for i in range(1, n + 1)] + ['encoder_norm', 'target_embedding',
             'target_positions'] + ['decoder_{}'.format(i) for i in range(1, n + 1)])
    assert [s.name for s in layer.sublayers()] == ['ed/' + w for w in want]
    p = common.parts(layer)
    pos_class = PositionalEmbedding if case['pos'] == 'learned' else PositionalEncoding
    norm_class = LayerNormalization if case['norm'] == 'layer' else RMSNorm
    assert type(p['source_embedding']) is Embedding and p['source_embedding'].input_dim == case['sv'] and p['source_embedding'].output_dim == case['d']
    assert type(p['target_embedding']) is Embedding and p['target_embedding'].input_dim == case['tv'] and p['target_embedding'].output_dim == case['d']
    assert type(p['source_positions']) is pos_class and type(p['target_positions']) is pos_class
    assert type(p['encoder_norm']) is norm_class
    for i in range(1, n + 1):
        enc, dec = p['encoder_{}'.format(i)], p['decoder_{}'.format(i)]
        assert type(enc) is TransformerBlock and type(dec) is DecoderBlock
        assert enc.causal is False and dec.causal is True
        for sub in (enc, dec):
            assert (sub.num_heads, sub.units, sub.activation, sub.dropout, sub.normalization) == \
                (case['heads'], case['units'], case['act'], case['dropout'], case['norm'])


@pytest.mark.parametrize('case_id', common.CASE_IDS)
def test_ac01_encoder_decoder_owns_no_parameter_and_names_them_after_the_sublayers(case_id):
    """AC-01 / section 4: 'the layer owns no parameter': its parameters() are exactly those of its sublayers, in the order of the sublayers, and
    every parameter name is <layer>/<sublayer>/...; the names are unique; the learned position tables have D columns and at least s (source) and
    t (target) rows; the embedding tables are (source_vocab, D) and (target_vocab, D)."""
    case = common.CASES[case_id]
    common.setup('numpy', 'manual', 'float32')
    layer = common.make_layer(case, name = 'ed')
    names = [q.name for q in layer.parameters()]
    assert names == [q.name for s in layer.sublayers() for q in s.parameters()]
    assert len(names) == len(set(names)) and all(nm.startswith('ed/') and nm.count('/') >= 2 for nm in names)
    shapes = {q.name: tuple(q.value.shape) for q in layer.parameters()}
    assert shapes['ed/source_embedding/weights'] == (case['sv'], case['d']) and shapes['ed/target_embedding/weights'] == (case['tv'], case['d'])
    if case['pos'] == 'learned':
        s_shape, t_shape = shapes['ed/source_positions/weights'], shapes['ed/target_positions/weights']
        assert s_shape[1] == case['d'] and s_shape[0] >= case['s'] and t_shape[1] == case['d'] and t_shape[0] >= case['t']
    else:
        assert not any('positions' in nm for nm in names)


def test_ac01_encoder_decoder_shapes():
    """AC-01 / section 4: built on (s + t,) the layer has input_shape (s + t,) and output_shape (t, D); a forward pass on tokens (N, s + t)
    gives (N, t, D)."""
    case = common.CASES['long_target_h1']
    common.setup('numpy', 'manual', 'float32')
    layer = common.make_layer(case)
    assert tuple(layer.input_shape) == (case['s'] + case['t'],)
    assert tuple(layer.output_shape) == (case['t'], case['d'])
    out = layer.forward(common.ints(common.joined(case)), False)
    assert tuple(out.shape) == (case['n'], case['t'], case['d'])


def test_ac01_encoder_decoder_takes_its_input_shape_from_the_constructor_in_a_model():
    """AC-01: EncoderDecoder(..., input_shape = (s + t,)) is accepted as the first layer of a Sequential, which builds it from that shape."""
    from ztlearn.dl.layers import EncoderDecoder
    from ztlearn.dl.models import Sequential
    common.setup('numpy', 'manual', 'float32')
    model = Sequential(init_method = 'glorot_uniform')
    model.add(EncoderDecoder(6, 7, 3, 8, 1, 2, input_shape = (3 + 4,)))
    assert tuple(model.layers[0].output_shape) == (4, 8)


# ------------------------------------------------------------------ Transformer structure

@pytest.mark.parametrize('case_id', common.CASE_IDS)
def test_ac01_transformer_has_the_three_layers_and_the_attributes(case_id):
    """AC-01 / section 4: the model's layers are, in order, an EncoderDecoder built on (source_length + target_length,), the final normalisation
    (LayerNormalization for 'layer', RMSNorm for 'rms') and a Dense with target_vocab units (weights (D, target_vocab), no activation layer
    after it); the attributes source_vocab, target_vocab, source_length, target_length, embedding_dim, num_layers and num_heads hold the
    arguments; the model's output_shape is (target_length, target_vocab)."""
    from ztlearn.dl.layers import EncoderDecoder, LayerNormalization, RMSNorm, Dense
    from ztlearn.dl.models import Sequential
    case = common.CASES[case_id]
    common.setup('numpy', 'manual', 'float32')
    model = common.make_model(case, compile_it = False)
    assert isinstance(model, Sequential)
    kinds = [type(l) for l in model.layers]
    assert kinds == [EncoderDecoder, LayerNormalization if case['norm'] == 'layer' else RMSNorm, Dense], kinds
    assert tuple(model.layers[0].input_shape) == (case['s'] + case['t'],)
    assert tuple(model.layers[0].output_shape) == (case['t'], case['d'])
    assert tuple(model.layers[2].output_shape) == (case['t'], case['tv'])
    assert tuple(model.layers[2].parameters()[0].value.shape) == (case['d'], case['tv'])
    got = (model.source_vocab, model.target_vocab, model.source_length, model.target_length, model.embedding_dim, model.num_layers, model.num_heads)
    assert got == (case['sv'], case['tv'], case['s'], case['t'], case['d'], case['layers'], case['heads'])


def test_ac01_parameter_names_are_unique_and_the_model_compiles_with_the_default_loss():
    """AC-01 / section 4: the parameter names of a model are unique; compile(optimizer = ...) with no loss uses sparse_categorical_crossentropy
    (the loss name and the objective's label dtype int64); a loss given by the caller is kept."""
    case = common.CASES['equal_learned_layer']
    common.setup('numpy', 'manual', 'float32')
    model = common.make_model(case, compile_it = False)
    names = [p.name for p in model.parameters()]
    assert len(names) == len(set(names)) and names
    model.compile(optimizer = common.optimizer())
    assert model.loss == 'sparse_categorical_crossentropy' and model.objective.label_dtype == 'int64'
    other = common.make_model(case, compile_it = False)
    other.compile(loss = 'mean_squared_error', optimizer = common.optimizer())
    assert other.loss == 'mean_squared_error'


def test_ac01_layer_prefix_and_init_method_are_passed_to_the_layers():
    """AC-01 / section 4: layer_prefix puts its text before every parameter name of the model (two models with different prefixes have no name in
    common and both compile); init_method reaches the weights: a model with init_method = 'he_normal' differs from 'glorot_uniform' (same
    seed) in the embedding table."""
    from ztlearn import backend as B
    case = common.CASES['equal_learned_layer']
    common.setup('numpy', 'manual', 'float32')
    a = common.make_model(case, random_weights = False, layer_prefix = 'a_')
    b = common.make_model(case, random_weights = False, layer_prefix = 'b_')
    assert all(p.name.startswith('a_') for p in a.parameters()) and all(p.name.startswith('b_') for p in b.parameters())
    assert not set(p.name for p in a.parameters()) & set(p.name for p in b.parameters())
    from ztlearn.dl.models import Transformer
    B.seed(3)
    g = Transformer(*common.model_args(case), init_method = 'glorot_uniform')
    B.seed(3)
    h = Transformer(*common.model_args(case), init_method = 'he_normal')
    assert not np.array_equal(common.to_np(g.layers[0].sublayers()[0].parameters()[0].value), common.to_np(h.layers[0].sublayers()[0].parameters()[0].value))


# ------------------------------------------------------------------ no cache interface

@pytest.mark.parametrize('case_id', ['equal_learned_layer', 'long_source_rms_sin'])
def test_ac01_neither_class_has_the_cache_interface(case_id):
    """AC-01 / section 6 (D4): EncoderDecoder and Transformer, as classes and as instances, have none of start_cache, stop_cache and
    cached_length (the attention and position layers inside them keep theirs)."""
    from ztlearn.dl.layers import EncoderDecoder
    from ztlearn.dl.models import Transformer
    common.setup('numpy', 'manual', 'float32')
    model = common.make_model(common.CASES[case_id], compile_it = False)
    for obj in (EncoderDecoder, Transformer, model.layers[0], model):
        for name in ('start_cache', 'stop_cache', 'cached_length'):
            assert not hasattr(obj, name), '{}.{}'.format(getattr(obj, '__name__', type(obj).__name__), name)


def test_ac01_the_cache_interface_stays_on_exactly_the_three_layer_classes():
    """AC-01 (control, FEAT-013): among the classes exported from ztlearn.dl.layers exactly MultiHeadAttention, PositionalEmbedding and
    PositionalEncoding still have a cache method or attribute (EncoderDecoder is not one of them)."""
    from ztlearn.dl import layers
    having = sorted(n for n, c in inspect.getmembers(layers, inspect.isclass) if any(hasattr(c, m) for m in ('start_cache', 'stop_cache', 'cached_length')))
    assert having == ['MultiHeadAttention', 'PositionalEmbedding', 'PositionalEncoding'], having
