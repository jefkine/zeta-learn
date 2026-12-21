# -*- coding: utf-8 -*-

import math
import numbers

from ztlearn import backend as B
from .sequential import Sequential
from .seq2seq import Seq2Seq
from .decisions import context_start
from .choice import greedy_token
from .choice import sample_token
from .gpt import check_integer
from ztlearn.dl.layers import Embedding

# text generation for models written line by line: a decoder-only Sequential (generate) and a Seq2Seq model (translate)


def check_temperature(temperature):
    """ the temperature as a float, or a ValueError naming it """

    if isinstance(temperature, bool) or not isinstance(temperature, numbers.Real) or not math.isfinite(temperature) or temperature < 0:
        raise ValueError('temperature must be a finite real number of at least 0, got {!r}'.format(temperature))

    return float(temperature)


def check_token_array(name, values, upper):
    """ the integer array `values` as a 2-D int64 backend array and whether it was 1-D, or a ValueError naming `name`; the values must be in [0, upper) when upper is not None """

    try:
        array = B.to_numpy(values)
    except (TypeError, ValueError) as error:
        raise ValueError('{} is not an array of integers: {}'.format(name, error))

    if not B.dtype(array).startswith(('int', 'uint')):
        raise ValueError('{} must hold integers, got dtype {}'.format(name, B.dtype(array)))

    rank = B.ndim(array)
    if rank not in (1, 2):
        raise ValueError('{} must be 1-D or 2-D, got rank {}'.format(name, rank))

    if B.size(array) == 0 or B.shape(array)[-1] == 0:
        raise ValueError('{} must hold at least one token (and one row)'.format(name))

    if upper is not None:
        lowest, highest = int(B.min(array)), int(B.max(array))
        if lowest < 0 or highest >= upper:
            raise ValueError('{} tokens must be in [0, {}), got values from {} to {}'.format(name, upper, lowest, highest))

    rows = B.asarray(array, dtype = 'int64')

    return (B.expand_dims(rows, 0) if rank == 1 else rows), rank == 1


def token_range(first_layer, vocab):
    """ the exclusive upper bound of the token ids a model with this first layer can read: its input_dim for an Embedding, else vocab """

    return min(vocab, first_layer.input_dim) if isinstance(first_layer, Embedding) else vocab


def generate(model, tokens, max_new_tokens, temperature = 1.0, top_k = None, use_cache = False):
    """
    Extend a prompt by ``max_new_tokens`` tokens, one token per step, with a decoder-only model written line by line, and return the prompt
    followed by the new tokens as a numpy int64 array of the prompt's rank (1-D ``(T0,)`` or 2-D ``(N, T0)`` in, ``T0 + max_new_tokens`` columns out).
    It does what ``GPT.generate`` does, for any ``Sequential`` (a ``GPT`` is one) whose first layer has the input shape ``(L,)`` and whose last layer
    has the output shape ``(L, V)``: tokens ``(N, L)`` in, logits ``(N, L, V)`` out, with ``L`` the context window and ``V`` the vocabulary. A model with a
    ``context``, a ``Seq2Seq`` or anything else raises ``ValueError`` naming ``model``. The model is a column of the transformer figure of Vaswani et al.,
    2017 (https://arxiv.org/abs/1706.03762) without the encoder, the arrangement of GPT.

    ``tokens``: integers in ``[0, V)`` (and below the ``input_dim`` of a first ``Embedding``): a list, a numpy array or a backend array.

    Each step feeds the model the last ``L`` tokens (the window slides once the sequence is longer) with dropout off, and reads the logits of the last position.

    ``max_new_tokens``: an integer of at least 0 (0 gives the prompt back and runs no pass).

    ``temperature``: ``0`` is greedy decoding, the token with the largest logit (the first one on a tie), and draws no random number. A value above 0
    samples: the logits are divided by ``temperature`` and turned into probabilities with a softmax, one draw per step from the backend generator, so
    ``B.seed(n)`` makes sampling repeatable.

    ``top_k``: ``None`` samples from all tokens. An integer ``k`` keeps only the tokens whose logit is at least the k-th largest of its row; the others
    get probability 0. It has no effect when ``temperature = 0``.

    ``use_cache``: ``False`` (the default) runs the last ``L`` tokens through the model at every step. ``True`` (a bool) starts the cache mode (``start_cache()``) on
    every layer of ``model.all_layers()`` that has it, feeds the prompt once and then only the newest token; the tokens are those of ``False`` (to floating point
    rounding). The cache is used while the sequence fits in ``L``; at the first step at which the window slides, or when the prompt is longer than ``L``, it is
    stopped and generation continues without it. Every layer is out of the cache mode when ``generate`` returns or raises.

    All arguments are checked before the model is run or a number is drawn. The model's parameters and gradients are not changed, and the model need not be compiled.
    """

    if not isinstance(model, Sequential) or isinstance(model, Seq2Seq) or model.context is not None or not model.layers:
        raise ValueError('model must be a Sequential without a context and with at least one layer, got {!r}'.format(model))

    first_shape = model.layers[0].input_shape
    last_shape  = model.layers[-1].output_shape
    if first_shape is None or len(tuple(first_shape)) != 1 or last_shape is None or len(tuple(last_shape)) != 2 or tuple(last_shape)[0] != tuple(first_shape)[0]:
        raise ValueError('model must map tokens of shape (L,) to logits of shape (L, V): its first layer has the input shape {!r} and its last layer the output shape {!r}'.format(
                          first_shape, last_shape))

    window = int(tuple(first_shape)[0])
    vocab  = int(tuple(last_shape)[1])

    if not isinstance(use_cache, bool):
        raise ValueError('use_cache must be a bool, got {!r}'.format(use_cache))

    max_new_tokens = check_integer('max_new_tokens', max_new_tokens, minimum = 0)
    temperature    = check_temperature(temperature)

    if top_k is not None:
        top_k = check_integer('top_k', top_k)

    rows, single = check_token_array('the prompt tokens', tokens, token_range(model.layers[0], vocab))

    started = []
    if use_cache and B.shape(rows)[1] <= window:
        started = [layer for layer in model.all_layers() if hasattr(layer, 'start_cache')]

    try:
        for layer in started:
            layer.start_cache()

        rows = generate_steps(model, rows, window, vocab, max_new_tokens, temperature, top_k, started)
    finally:
        for layer in started:
            layer.stop_cache()

    result = B.to_numpy(rows) # int64 on both backends

    return result[0] if single else result


def generate_steps(model, rows, window, vocab, max_new_tokens, temperature, top_k, started):
    """ the steps of generate: while the layers in started hold a cache, feed the prompt once and then the newest token; after the window slides, the last `window` tokens """

    fed = 0 # tokens of rows already given to the cached layers
    for _ in range(max_new_tokens):
        length = B.shape(rows)[1]
        start  = context_start(length, window)
        if started and start > 0:
            for layer in started:
                layer.stop_cache()
            started = []

        logits = model.forward(rows[:, fed:] if started else rows[:, start:], training = False)[:, -1, :]
        fed    = length
        chosen = greedy_token(logits) if temperature == 0 else sample_token(logits, temperature, top_k, vocab)
        rows   = B.concatenate([rows, B.expand_dims(chosen, 1)], axis = 1)

    return rows


def translate(model, source, start_token, max_new_tokens = None, temperature = 0.0, top_k = None):
    """
    Write the target for ``source`` with a ``Seq2Seq`` model, one token per step, and return the new tokens as a numpy int64 array without the start token:
    ``(max_new_tokens,)`` for a 1-D ``source`` of shape ``(S,)``, ``(N, max_new_tokens)`` for a 2-D one of shape ``(N, S)``. It does what ``Transformer.translate``
    does (without ``end_token``), for the encoder-decoder transformer of Vaswani et al., 2017 (https://arxiv.org/abs/1706.03762) written as two ``Sequential`` models.
    ``model`` must be a ``Seq2Seq`` whose decoder's last layer has the output shape ``(T, V)``; anything else raises ``ValueError`` naming ``model``.

    ``source``: integers, 1-D or 2-D with ``S = model.source_length`` on the last axis and at least one row: a list, a numpy array or a backend array. When the
    encoder's first layer is an ``Embedding`` the values must be in ``[0, input_dim)``.

    ``start_token``: an integer in ``[0, V)``, the first decoder input.

    ``max_new_tokens``: ``None`` (the default) means ``T = model.target_length``; otherwise an integer from 0 to ``T``.

    The source is encoded once with ``model.encode``. Each step runs ``model.decode`` on the tokens so far (the start token and the tokens written), with dropout
    off, and reads the logits of the last position.

    ``temperature``: ``0`` is greedy decoding, the token with the largest logit (the first one on a tie), and draws no random number. A value above 0 samples:
    the logits are divided by ``temperature`` and turned into probabilities with a softmax, one draw per step from the backend generator, so ``B.seed(n)`` makes
    sampling repeatable.

    ``top_k``: ``None`` samples from all tokens. An integer ``k`` keeps only the tokens whose logit is at least the k-th largest of its row; the others get
    probability 0. It has no effect when ``temperature = 0``.

    All arguments are checked before the model is run or a number is drawn. The model's parameters and gradients are not changed, and the model need not be compiled.
    """

    if not isinstance(model, Seq2Seq):
        raise ValueError('model must be a Seq2Seq, got {!r}'.format(model))

    last_shape = model.decoder.layers[-1].output_shape
    if last_shape is None or len(tuple(last_shape)) != 2 or tuple(last_shape)[0] != model.target_length:
        raise ValueError('model: the last layer of the decoder must have the output shape (T, V) with T = {}, got {!r}'.format(model.target_length, last_shape))

    target_length = model.target_length
    vocab         = int(tuple(last_shape)[1])

    start_token = check_integer('start_token', start_token, minimum = 0)
    if start_token >= vocab:
        raise ValueError('start_token must be in [0, {}), got {}'.format(vocab, start_token))

    if max_new_tokens is None:
        max_new_tokens = target_length
    else:
        max_new_tokens = check_integer('max_new_tokens', max_new_tokens, minimum = 0)
        if max_new_tokens > target_length:
            raise ValueError('max_new_tokens must be at most target_length = {}, got {}'.format(target_length, max_new_tokens))

    temperature = check_temperature(temperature)

    if top_k is not None:
        top_k = check_integer('top_k', top_k)

    first = model.encoder.layers[0]
    rows, single = check_token_array('source', source, first.input_dim if isinstance(first, Embedding) else None)

    if B.shape(rows)[-1] != model.source_length:
        raise ValueError('the last axis of source must be source_length = {}, got {}'.format(model.source_length, B.shape(rows)[-1]))

    tokens = B.full((B.shape(rows)[0], 1), start_token, dtype = 'int64')

    if max_new_tokens > 0:
        memory = model.encode(rows, False)

    for _ in range(max_new_tokens):
        logits = model.decode(tokens, memory, False)[:, -1, :]
        chosen = greedy_token(logits) if temperature == 0 else sample_token(logits, temperature, top_k, vocab)
        tokens = B.concatenate([tokens, B.expand_dims(chosen, 1)], axis = 1)

    result = B.to_numpy(tokens[:, 1:]) # int64 on both backends

    return result[0] if single else result
