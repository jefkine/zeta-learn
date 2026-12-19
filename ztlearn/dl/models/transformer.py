# -*- coding: utf-8 -*-

import math
import numbers

from ztlearn import backend as B
from .sequential import Sequential
from .choice import greedy_token
from .choice import sample_token
from .gpt import check_integer
from ztlearn.dl.layers import Dense
from ztlearn.dl.layers import RMSNorm
from ztlearn.dl.layers import EncoderDecoder
from ztlearn.dl.layers import LayerNormalization


class Transformer(Sequential):

    """
    **Transformer**

    The encoder-decoder transformer of Vaswani et al., 2017, for sequence-to-sequence tasks, built as a ``Sequential``
    from the sizes given. The constructor adds these layers, in this order:

    1. ``EncoderDecoder(source_vocab, target_vocab, source_length, embedding_dim, num_layers, num_heads, units, activation, dropout, normalization, positional, input_shape = (source_length + target_length,))``
    2. ``LayerNormalization()`` for ``normalization = 'layer'``, ``RMSNorm()`` for ``'rms'``
    3. ``Dense(target_vocab)``, with no activation

    ``fit`` takes one input array, so the model takes the source tokens and the decoder input tokens side by side: an
    integer array of shape ``(N, S + T)`` (``S = source_length``, ``T = target_length``), the ``S`` source tokens followed
    by the ``T`` decoder input tokens (the target shifted right by one, starting with a start token). ``seq2seq_pairs``
    builds that array and the labels from source and target tokens. The model outputs logits of shape
    ``(N, T, target_vocab)``, not probabilities, so ``compile`` uses ``sparse_categorical_crossentropy`` by default, which
    takes the integer labels ``(N, T)``. The loss reported by ``fit`` is summed over the ``T`` target positions: divide it
    by ``T`` for the loss per token.

    ``pad_token`` (``None`` by default) is the id that pads the sources and the targets on the right, one id for both vocabularies, so that
    sequences of different lengths can share a batch. With it the source mask ``source != pad_token`` is built inside the model (padded
    source positions are not attended to by the encoder or by the decoder's cross-attention), ``compile`` defaults to
    ``masked_sparse_categorical_crossentropy`` (the labels of padded target positions are ``-1``, as ``seq2seq_pairs(..., pad_token)`` makes
    them), and every source row needs one real token. The decoder's own attention gets no padding mask: the targets must be padded on the right.
    Without it nothing changes and no mask is used. A pad token adds no parameter.

    ``translate`` encodes a source once and writes the target one token at a time, greedily or by sampling.

    The values of ``source_vocab``, ``target_vocab``, ``source_length``, ``target_length``, ``embedding_dim``,
    ``num_layers`` and ``num_heads`` are kept as attributes.

    References:
        [1] Attention Is All You Need
            * [Ashish Vaswani et al., 2017] https://arxiv.org/abs/1706.03762
            * [PDF] https://arxiv.org/pdf/1706.03762.pdf
    """

    def __init__(self,
                       source_vocab,
                       target_vocab,
                       source_length,
                       target_length,
                       embedding_dim,
                       num_layers,
                       num_heads,
                       units         = None,
                       activation    = 'gelu',
                       dropout       = 0.0,
                       normalization = 'layer',
                       positional    = 'learned',
                       init_method   = 'glorot_uniform',
                       model_name    = 'ztlearn_transformer',
                       layer_prefix  = '',
                       pad_token     = None):

        target_length = check_integer('target_length', target_length)
        source_length = check_integer('source_length', source_length)

        # the constructor of the layer checks the other arguments; nothing is built yet
        core = EncoderDecoder(source_vocab, target_vocab, source_length, embedding_dim, num_layers, num_heads,
                              units         = units,
                              activation    = activation,
                              dropout       = dropout,
                              normalization = normalization,
                              positional    = positional,
                              input_shape   = (source_length + target_length,),
                              pad_token     = pad_token)

        super(Transformer, self).__init__(init_method = init_method, model_name = model_name, layer_prefix = layer_prefix)

        self.source_vocab  = core.source_vocab
        self.target_vocab  = core.target_vocab
        self.source_length = source_length
        self.target_length = target_length
        self.embedding_dim = core.embedding_dim
        self.num_layers    = core.num_layers
        self.num_heads     = core.num_heads
        self.pad_token     = core.pad_token

        self.add(core)
        self.add(LayerNormalization() if normalization == 'layer' else RMSNorm())
        self.add(Dense(core.target_vocab))

    def compile(self, loss = None, optimizer = {}):
        """ compile with ``loss``; the default (``None``) is ``masked_sparse_categorical_crossentropy`` for a model with a ``pad_token`` and ``sparse_categorical_crossentropy`` otherwise """

        if loss is None:
            loss = 'sparse_categorical_crossentropy' if self.pad_token is None else 'masked_sparse_categorical_crossentropy'

        super(Transformer, self).compile(loss, optimizer)

    def check_source(self, source):
        """ the source as a 2-D int64 backend array and whether it was 1-D, or a ValueError naming source """

        try:
            array = B.to_numpy(source)
        except (TypeError, ValueError) as error:
            raise ValueError('source is not an array of integers: {}'.format(error))

        if not B.dtype(array).startswith(('int', 'uint')):
            raise ValueError('source must hold integers, got dtype {}'.format(B.dtype(array)))

        rank = B.ndim(array)
        if rank not in (1, 2):
            raise ValueError('source must be 1-D or 2-D, got rank {}'.format(rank))

        if B.shape(array)[-1] != self.source_length:
            raise ValueError('the last axis of source must be source_length = {}, got {}'.format(self.source_length, B.shape(array)[-1]))

        if B.size(array) == 0:
            raise ValueError('source must hold at least one row')

        lowest, highest = int(B.min(array)), int(B.max(array))
        if lowest < 0 or highest >= self.source_vocab:
            raise ValueError('source tokens must be in [0, {}), got values from {} to {}'.format(self.source_vocab, lowest, highest))

        rows = B.asarray(array, dtype = 'int64')

        if self.pad_token is not None and not bool(B.all(B.any(rows != self.pad_token, axis = -1))):
            raise ValueError('every row of source needs at least one token that is not the pad token ({})'.format(self.pad_token))

        return (B.expand_dims(rows, 0) if rank == 1 else rows), rank == 1

    def translate(self, source, start_token, max_new_tokens = None, temperature = 0.0, top_k = None, end_token = None):
        """
        Write the target for ``source``, one token per step, and return the new tokens as a numpy int64 array without the
        start token: ``(max_new_tokens,)`` for a 1-D ``source`` of shape ``(S,)``, ``(N, max_new_tokens)`` for a 2-D one of
        shape ``(N, S)``. ``source`` holds integers in ``[0, source_vocab)``: a list, a numpy array or a backend array.

        ``start_token``: an integer in ``[0, target_vocab)``, the first decoder input.

        ``max_new_tokens``: ``None`` (the default) means ``target_length``; otherwise an integer from 0 to ``target_length``.

        The source is encoded once. Each step runs ``decode`` on the tokens so far (the start token and the tokens written),
        then the model's remaining layers, with dropout off, and reads the logits of the last position.

        ``temperature``: ``0`` is greedy decoding, the token with the largest logit (the first one on a tie), and draws no
        random number. A value above 0 samples: the logits are divided by ``temperature`` and turned into probabilities
        with a softmax, one draw per step from the backend generator, so ``B.seed(n)`` makes sampling repeatable.

        ``top_k``: ``None`` samples from all tokens. An integer ``k`` keeps only the tokens whose logit is at least the
        k-th largest of its row; the others get probability 0. It has no effect when ``temperature = 0``. The choice of a
        token is that of ``GPT.generate``.

        ``end_token``: ``None`` (the default) or an integer in ``[0, target_vocab)`` that differs from ``pad_token``; it needs a model built
        with ``pad_token``. A row that has written the end token (the end token itself is kept) gets ``pad_token`` at every later position, and
        no further pass is run once every row has ended; the result keeps the shape ``(N, max_new_tokens)``. A model with a ``pad_token``
        refuses a ``start_token`` equal to it and a source row made only of pad tokens.

        All arguments are checked before the model is run or a number is drawn. The model's parameters and gradients are not
        changed, and the model need not be compiled.
        """

        start_token = check_integer('start_token', start_token, minimum = 0)
        if start_token >= self.target_vocab:
            raise ValueError('start_token must be in [0, {}), got {}'.format(self.target_vocab, start_token))

        if max_new_tokens is None:
            max_new_tokens = self.target_length
        else:
            max_new_tokens = check_integer('max_new_tokens', max_new_tokens, minimum = 0)
            if max_new_tokens > self.target_length:
                raise ValueError('max_new_tokens must be at most target_length = {}, got {}'.format(self.target_length, max_new_tokens))

        if isinstance(temperature, bool) or not isinstance(temperature, numbers.Real) or not math.isfinite(temperature) or temperature < 0:
            raise ValueError('temperature must be a finite real number of at least 0, got {!r}'.format(temperature))
        temperature = float(temperature)

        if top_k is not None:
            top_k = check_integer('top_k', top_k)

        if self.pad_token is not None and start_token == self.pad_token:
            raise ValueError('start_token must differ from pad_token, got {} for both'.format(start_token))

        if end_token is not None:
            if self.pad_token is None:
                raise ValueError('end_token needs a model built with a pad_token, got end_token = {!r}'.format(end_token))

            end_token = check_integer('end_token', end_token, minimum = 0)
            if end_token >= self.target_vocab:
                raise ValueError('end_token must be in [0, {}), got {}'.format(self.target_vocab, end_token))

            if end_token == self.pad_token:
                raise ValueError('end_token must differ from pad_token, got {} for both'.format(end_token))

        rows, single = self.check_source(source)

        first  = self.layers[0]
        rest   = self.layers[1:]
        tokens = B.full((B.shape(rows)[0], 1), start_token, dtype = 'int64')

        if max_new_tokens > 0:
            memory = first.encode(rows, False)

        finished = B.zeros((B.shape(rows)[0],), dtype = 'bool')

        for _ in range(max_new_tokens):
            hidden = first.decode(tokens, memory, False)
            for layer in rest:
                hidden = layer.forward(hidden, False)

            logits = hidden[:, -1, :]
            chosen = greedy_token(logits) if temperature == 0 else sample_token(logits, temperature, top_k, self.target_vocab)

            if end_token is not None:
                chosen   = B.where(finished, B.full(B.shape(chosen), self.pad_token, dtype = 'int64'), chosen)
                finished = finished | (chosen == end_token)

            tokens = B.concatenate([tokens, B.expand_dims(chosen, 1)], axis = 1)

            if end_token is not None and bool(B.all(finished)):
                break

        missing = max_new_tokens + 1 - B.shape(tokens)[1]
        if missing > 0: # every row ended early: the rest is padding
            tokens = B.concatenate([tokens, B.full((B.shape(tokens)[0], missing), self.pad_token, dtype = 'int64')], axis = 1)

        result = B.to_numpy(tokens[:, 1:]) # int64 on both backends

        return result[0] if single else result
