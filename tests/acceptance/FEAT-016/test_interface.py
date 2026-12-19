# -*- coding: utf-8 -*-
"""FEAT-016 AC-01: interface (spec section 4). The forward signatures with their mask arguments, the constructors with one appended argument (pad_token = None)
and the defaults that leave today's behaviour, the two registry names and the objective class (label_dtype 'int64', ignore_label -1), compile's default loss
(masked when pad_token is set), encode and decode, seq2seq_pairs and translate with their last argument."""

import inspect

import pytest

import f16common as common

EMPTY = inspect.Parameter.empty


def params(fn):
    return list(inspect.signature(fn).parameters.items())


@pytest.mark.parametrize('cls_name, first, extra', [('MultiHeadAttention', ['self', 'inputs', 'training', 'mask'], 'mask'),
                                                     ('TransformerBlock', ['self', 'inputs', 'training', 'mask'], 'mask'),
                                                     ('CrossAttention', ['self', 'inputs', 'training', 'context_mask'], 'context_mask'),
                                                     ('DecoderBlock', ['self', 'inputs', 'training', 'context_mask'], 'context_mask')])
def test_ac01_forward_takes_the_optional_mask_as_last_argument(cls_name, first, extra):
    """AC-01: forward(inputs, training = False, mask = None) for MultiHeadAttention and TransformerBlock, forward(inputs, training = False, context_mask = None)
    for CrossAttention and DecoderBlock."""
    from ztlearn.dl import layers
    p = params(getattr(layers, cls_name).forward)
    assert [n for n, _ in p] == first, p
    assert p[2][1].default is False and p[3][1].default is None


def test_ac01_encoder_decoder_signature_encode_decode_and_forward():
    """AC-01: EncoderDecoder(..., input_shape = None, pad_token = None) (the twelve earlier arguments first, pad_token last); encode(source, training = False);
    decode(target, memory, training = False, source_mask = None); forward(inputs, training = False)."""
    from ztlearn.dl.layers import EncoderDecoder
    names = [n for n, _ in params(EncoderDecoder)]
    assert names[:12] == ['source_vocab', 'target_vocab', 'source_length', 'embedding_dim', 'num_layers', 'num_heads', 'units', 'activation', 'dropout', 'normalization',
                          'positional', 'input_shape'] and names[12:] == ['pad_token']
    assert inspect.signature(EncoderDecoder).parameters['pad_token'].default is None
    assert [(n, p.default) for n, p in params(EncoderDecoder.encode)] == [('self', EMPTY), ('source', EMPTY), ('training', False)]
    assert [(n, p.default) for n, p in params(EncoderDecoder.decode)] == [('self', EMPTY), ('target', EMPTY), ('memory', EMPTY), ('training', False), ('source_mask', None)]
    assert [n for n, _ in params(EncoderDecoder.forward)] == ['self', 'inputs', 'training']


def test_ac01_transformer_translate_compile_and_pairs_signatures():
    """AC-01: Transformer(..., layer_prefix = '', pad_token = None); translate(source, start_token, max_new_tokens = None, temperature = 0.0, top_k = None,
    end_token = None); compile(loss = None, optimizer = {}) (the default loss is chosen inside); seq2seq_pairs(source, target, start_token, pad_token = None)."""
    from ztlearn.dl.models import Transformer
    from ztlearn.utils import seq2seq_pairs
    names = [n for n, _ in params(Transformer)]
    assert names[-2:] == ['layer_prefix', 'pad_token'] and inspect.signature(Transformer).parameters['pad_token'].default is None
    t = params(Transformer.translate)
    assert [(n, p.default) for n, p in t[1:]] == [('source', EMPTY), ('start_token', EMPTY), ('max_new_tokens', None), ('temperature', 0.0), ('top_k', None), ('end_token', None)]
    c = params(Transformer.compile)
    assert [(n, p.default) for n, p in c[1:]] == [('loss', None), ('optimizer', {})]
    s = params(seq2seq_pairs)
    assert [(n, p.default) for n, p in s] == [('source', EMPTY), ('target', EMPTY), ('start_token', EMPTY), ('pad_token', None)]


@pytest.mark.parametrize('name', ['masked_sparse_categorical_crossentropy', 'masked_scce'])
def test_ac01_the_registry_names_and_the_objective_class(name):
    """AC-01: both names are in ObjectiveFunction._functions for the class MaskedSparseCategoricalCrossEntropy of ztlearn.objectives, whose ignore_label is
    -1 and label_dtype 'int64' (also through ObjectiveFunction(name).label_dtype); the objective's name is the class name."""
    from ztlearn import objectives
    cls = objectives.ObjectiveFunction._functions[name]
    assert cls is objectives.MaskedSparseCategoricalCrossEntropy and cls.ignore_label == -1 and cls.label_dtype == 'int64'
    obj = objectives.ObjectiveFunction(name)
    assert obj.label_dtype == 'int64' and obj.name == 'MaskedSparseCategoricalCrossEntropy'
    assert list(inspect.signature(cls.loss).parameters) == ['self', 'predictions', 'targets', 'np_type']
    assert list(inspect.signature(cls.derivative).parameters) == ['self', 'predictions', 'targets', 'np_type']
    assert list(inspect.signature(cls.accuracy).parameters) == ['self', 'predictions', 'targets']


def test_ac01_the_existing_objective_is_unchanged_and_still_refuses_a_negative_label():
    """AC-01 / section 6: sparse_categorical_crossentropy is still SparseCategoricalCrossEntropy with label_dtype int64 and still raises IndexError for the
    label -1."""
    import numpy as np
    from ztlearn.objectives import ObjectiveFunction, SparseCategoricalCrossEntropy
    common.setup('numpy', 'manual', 'float64')
    assert ObjectiveFunction._functions['scce'] is SparseCategoricalCrossEntropy
    with pytest.raises(IndexError):
        ObjectiveFunction('scce').forward(common.arr(np.zeros((2, 3))), common.ints([0, -1]))


def test_ac01_compile_default_loss_is_masked_only_with_a_pad_token():
    """AC-01 / FR-04: compile(optimizer = ...) uses sparse_categorical_crossentropy without a pad token and masked_sparse_categorical_crossentropy (an objective
    of the class MaskedSparseCategoricalCrossEntropy, label_dtype int64) with one; a loss given by the caller is kept in both cases; the attribute pad_token
    holds the argument."""
    from ztlearn.objectives import MaskedSparseCategoricalCrossEntropy
    common.setup('numpy', 'manual', 'float64')
    plain, padded = common.make_model(compile_it = False), common.make_model(compile_it = False, pad_token = 0)
    for model in (plain, padded):
        model.compile(optimizer = 'adam')
    assert plain.loss == 'sparse_categorical_crossentropy' and plain.pad_token is None
    assert padded.pad_token == 0 and padded.loss == 'masked_sparse_categorical_crossentropy'
    assert type(padded.objective.objective_func) is MaskedSparseCategoricalCrossEntropy
    other = common.make_model(compile_it = False, pad_token = 0)
    other.compile(loss = 'sparse_categorical_crossentropy', optimizer = 'adam')
    assert other.loss == 'sparse_categorical_crossentropy'


def test_ac01_a_pad_token_adds_no_parameter_and_a_mask_is_not_a_parameter():
    """AC-01 / section 3: the parameter names and shapes of Transformer(pad_token = 0) equal those of Transformer(pad_token = None) (weight files are unchanged)."""
    common.setup('numpy', 'manual', 'float64')
    a = common.make_model(compile_it = False)
    b = common.make_model(compile_it = False, pad_token = 0)
    assert [(p.name, tuple(p.value.shape)) for p in a.parameters()] == [(p.name, tuple(p.value.shape)) for p in b.parameters()]
