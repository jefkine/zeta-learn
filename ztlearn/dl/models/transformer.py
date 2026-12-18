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
                       layer_prefix  = ''):

        target_length = check_integer('target_length', target_length)
        source_length = check_integer('source_length', source_length)

        # the constructor of the layer checks the other arguments; nothing is built yet
        core = EncoderDecoder(source_vocab, target_vocab, source_length, embedding_dim, num_layers, num_heads,
                              units         = units,
                              activation    = activation,
                              dropout       = dropout,
                              normalization = normalization,
                              positional    = positional,
                              input_shape   = (source_length + target_length,))

        super(Transformer, self).__init__(init_method = init_method, model_name = model_name, layer_prefix = layer_prefix)

        self.source_vocab  = core.source_vocab
        self.target_vocab  = core.target_vocab
        self.source_length = source_length
        self.target_length = target_length
        self.embedding_dim = core.embedding_dim
        self.num_layers    = core.num_layers
        self.num_heads     = core.num_heads

        self.add(core)
        self.add(LayerNormalization() if normalization == 'layer' else RMSNorm())
        self.add(Dense(core.target_vocab))

    def compile(self, loss = 'sparse_categorical_crossentropy', optimizer = {}):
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

        return (B.expand_dims(rows, 0) if rank == 1 else rows), rank == 1

    def translate(self, source, start_token, max_new_tokens = None, temperature = 0.0, top_k = None):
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

        rows, single = self.check_source(source)

        first  = self.layers[0]
        rest   = self.layers[1:]
        tokens = B.full((B.shape(rows)[0], 1), start_token, dtype = 'int64')

        if max_new_tokens > 0:
            memory = first.encode(rows, False)

        for _ in range(max_new_tokens):
            hidden = first.decode(tokens, memory, False)
            for layer in rest:
                hidden = layer.forward(hidden, False)

            logits = hidden[:, -1, :]
            chosen = greedy_token(logits) if temperature == 0 else sample_token(logits, temperature, top_k, self.target_vocab)
            tokens = B.concatenate([tokens, B.expand_dims(chosen, 1)], axis = 1)

        result = B.to_numpy(tokens[:, 1:]) # int64 on both backends

        return result[0] if single else result
