# -*- coding: utf-8 -*-

import math
import numbers

from ztlearn import backend as B
from .sequential import Sequential
from .decisions import context_start
from .decisions import top_k_count
from ztlearn.dl.layers import Dense
from ztlearn.dl.layers import RMSNorm
from ztlearn.dl.layers import Dropout
from ztlearn.dl.layers import Embedding
from ztlearn.dl.layers import LayerNormalization
from ztlearn.dl.layers import MixtureOfExperts
from ztlearn.dl.layers import PositionalEmbedding
from ztlearn.dl.layers import PositionalEncoding
from ztlearn.dl.layers import TiedDense
from ztlearn.dl.layers import TransformerBlock


def check_integer(name, value, minimum = 1):
    """ the value as an int, or a ValueError naming the argument (a bool is not an integer here) """

    if isinstance(value, bool) or not isinstance(value, numbers.Integral) or value < minimum:
        raise ValueError('{} must be an integer of at least {}, got {!r}'.format(name, minimum, value))

    return int(value)


class GPT(Sequential):

    """
    **GPT**

    A decoder-only transformer language model, built as a ``Sequential`` from the sizes given. The constructor
    adds these layers, in this order:

    1. ``Embedding(vocab_size, embedding_dim, input_length = max_length)``
    2. ``PositionalEmbedding(max_length)`` for ``positional = 'learned'``, ``PositionalEncoding()`` for ``'sinusoidal'``
       With ``positional = 'rotary'`` no positional layer is added: every block is built with ``rotary = True``, so its
       attention rotates the query and key by position (RoPE) and the model has no positional parameter. The head size
       ``embedding_dim / num_heads`` must then be even.
    3. ``Dropout(dropout)``, only when ``dropout > 0``
    4. ``num_layers`` times ``TransformerBlock(num_heads, units, activation, dropout, causal = True, normalization = normalization)``
       With ``num_experts = E`` the feed-forward network of each block is a ``MixtureOfExperts``: each block gets
       ``TransformerBlock(num_heads, dropout = dropout, causal = True, normalization = normalization, feed_forward = MixtureOfExperts(E, top_k = expert_top_k, units = units, activation = activation))``,
       a new ``MixtureOfExperts`` for each block.
    5. ``LayerNormalization()`` for ``normalization = 'layer'``, ``RMSNorm()`` for ``'rms'``
    6. ``Dense(vocab_size)``, with no activation; with ``tie_weights = True`` a ``TiedDense`` on the ``Embedding`` of step 1 instead

    It maps integer tokens of shape ``(N, T)`` to logits of shape ``(N, T, vocab_size)`` for ``T`` from 1 to
    ``max_length``. The output is logits, not probabilities: the model does not end in a softmax, so
    ``compile`` uses ``sparse_categorical_crossentropy`` by default, which takes integer labels. The blocks are
    causal: the logits at a position do not depend on the tokens after it.

    ``generate`` extends a prompt one token at a time, greedily or by sampling.

    ``num_experts``: ``None`` (the default) builds plain feed-forward blocks. An integer of at least 1 builds the blocks
    with a ``MixtureOfExperts`` of that many experts, and ``units`` and ``activation`` then configure each expert.
    ``expert_top_k``: ``None`` lets every expert contribute at each position; an integer from 1 to ``num_experts`` keeps
    only that many experts per position. It needs ``num_experts``. It is called ``expert_top_k`` and not ``top_k``
    because ``generate`` has a ``top_k`` with another meaning: sampling among the most likely tokens. The values are kept
    as the attributes ``num_experts`` and ``expert_top_k``.

    ``tie_weights``: ``False`` (the default) ends the model in ``Dense(vocab_size)``. ``True`` (it must be a bool) ends it
    in ``TiedDense(<the Embedding layer>)``, which uses the embedding matrix, transposed, as the output matrix (weight
    tying): the model has ``vocab_size * embedding_dim + vocab_size`` fewer parameters and no ``dense_1`` weights. The
    value is kept as the attribute ``tie_weights``.

    References:
        [1] Language Models are Unsupervised Multitask Learners (GPT-2)
            * [Alec Radford et al., 2019] https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf
        [2] Improving Language Understanding by Generative Pre-Training (GPT)
            * [Alec Radford et al., 2018] https://cdn.openai.com/research-covers/language-unsupervised/language_understanding_paper.pdf
        [3] Attention Is All You Need
            * [Ashish Vaswani et al., 2017] https://arxiv.org/abs/1706.03762
        [4] RoFormer: Enhanced Transformer with Rotary Position Embedding
            * [Jianlin Su et al., 2021] https://arxiv.org/abs/2104.09864
    """

    def __init__(self,
                       vocab_size,
                       max_length,
                       embedding_dim,
                       num_layers,
                       num_heads,
                       units         = None,
                       activation    = 'gelu',
                       dropout       = 0.0,
                       normalization = 'layer',
                       positional    = 'learned',
                       init_method   = 'glorot_uniform',
                       model_name    = 'ztlearn_gpt',
                       layer_prefix  = '',
                       num_experts   = None,
                       expert_top_k  = None,
                       tie_weights   = False):

        vocab_size    = check_integer('vocab_size',    vocab_size)
        max_length    = check_integer('max_length',    max_length)
        embedding_dim = check_integer('embedding_dim', embedding_dim)
        num_layers    = check_integer('num_layers',    num_layers)
        num_heads     = check_integer('num_heads',     num_heads)

        if embedding_dim % num_heads != 0:
            raise ValueError('num_heads ({}) must divide embedding_dim ({})'.format(num_heads, embedding_dim))

        if not isinstance(positional, str) or positional not in ('learned', 'sinusoidal', 'rotary'):
            raise ValueError("positional must be 'learned', 'sinusoidal' or 'rotary', got {!r}".format(positional))

        if positional == 'rotary' and (embedding_dim // num_heads) % 2 != 0:
            raise ValueError("positional = 'rotary' needs an even head size, got embedding_dim / num_heads = {}".format(embedding_dim // num_heads))

        if not isinstance(normalization, str) or normalization not in ('layer', 'rms'):
            raise ValueError("normalization must be 'layer' or 'rms', got {!r}".format(normalization))

        if num_experts is not None:
            num_experts = check_integer('num_experts', num_experts)

        if expert_top_k is not None:
            expert_top_k = check_integer('expert_top_k', expert_top_k)

            if num_experts is None:
                raise ValueError('expert_top_k ({}) needs num_experts, which is None'.format(expert_top_k))

            if expert_top_k > num_experts:
                raise ValueError('expert_top_k ({}) must not be larger than num_experts ({})'.format(expert_top_k, num_experts))

        if not isinstance(tie_weights, bool):
            raise ValueError('tie_weights must be a bool, got {!r}'.format(tie_weights))

        super(GPT, self).__init__(init_method = init_method, model_name = model_name, layer_prefix = layer_prefix)

        self.vocab_size    = vocab_size
        self.max_length    = max_length
        self.embedding_dim = embedding_dim
        self.num_layers    = num_layers
        self.num_heads     = num_heads
        self.num_experts   = num_experts
        self.expert_top_k  = expert_top_k
        self.tie_weights   = tie_weights

        embedding = Embedding(vocab_size, embedding_dim, input_length = max_length)

        self.add(embedding)
        if positional == 'learned':
            self.add(PositionalEmbedding(max_length))
        elif positional == 'sinusoidal':
            self.add(PositionalEncoding())

        rotary = {'rotary': True} if positional == 'rotary' else {}

        if isinstance(dropout, numbers.Real) and not isinstance(dropout, bool) and dropout > 0:
            self.add(Dropout(dropout))

        for _ in range(num_layers):
            if num_experts is None:
                self.add(TransformerBlock(num_heads, units, activation, dropout, causal = True, normalization = normalization, **rotary))
            else:
                experts = MixtureOfExperts(num_experts, top_k = expert_top_k, units = units, activation = activation)
                self.add(TransformerBlock(num_heads, dropout = dropout, causal = True, normalization = normalization, feed_forward = experts, **rotary))

        self.add(LayerNormalization() if normalization == 'layer' else RMSNorm())
        self.add(TiedDense(embedding) if tie_weights else Dense(vocab_size))

    def compile(self, loss = 'sparse_categorical_crossentropy', optimizer = {}):
        super(GPT, self).compile(loss, optimizer)

    def check_prompt(self, tokens):
        """ the prompt as a 2-D int64 backend array and whether it was 1-D, or a ValueError """

        try:
            array = B.to_numpy(tokens)
        except (TypeError, ValueError) as error:
            raise ValueError('the prompt tokens are not an array of integers: {}'.format(error))

        if not B.dtype(array).startswith(('int', 'uint')):
            raise ValueError('the prompt tokens must be integers, got dtype {}'.format(B.dtype(array)))

        rank = B.ndim(array)
        if rank not in (1, 2):
            raise ValueError('the prompt must be 1-D or 2-D, got rank {}'.format(rank))

        if B.size(array) == 0 or B.shape(array)[-1] == 0:
            raise ValueError('the prompt must hold at least one token')

        lowest, highest = int(B.min(array)), int(B.max(array))
        if lowest < 0 or highest >= self.vocab_size:
            raise ValueError('prompt tokens must be in [0, {}), got values from {} to {}'.format(self.vocab_size, lowest, highest))

        rows = B.asarray(array, dtype = 'int64')

        return (B.expand_dims(rows, 0) if rank == 1 else rows), rank == 1

    def generate(self, tokens, max_new_tokens, temperature = 1.0, top_k = None, use_cache = False):
        """
        Extend a prompt by ``max_new_tokens`` tokens, one token per step, and return the prompt followed by the new
        tokens as a numpy int64 array of the prompt's rank (1-D ``(T0,)`` or 2-D ``(N, T0)`` in, ``T0 + max_new_tokens``
        columns out). ``tokens`` are integers in ``[0, vocab_size)``: a list, a numpy array or a backend array.

        Each step feeds the model the last ``max_length`` tokens (the context window slides once the sequence is
        longer) with dropout off, and reads the logits of the last position.

        ``temperature``: ``0`` is greedy decoding, the token with the largest logit (the first one on a tie), and draws no
        random number. A value above 0 samples: the logits are divided by ``temperature`` and turned into
        probabilities with a softmax, so a small value is close to greedy and a large one is close to uniform.

        ``top_k``: ``None`` samples from all tokens. An integer ``k`` keeps only the tokens whose logit is at least the
        k-th largest of its row (more than ``k`` on a tie); the others get probability 0. It has no effect when
        ``temperature = 0``. Draws come from the backend generator, so ``B.seed(n)`` makes sampling repeatable.

        ``use_cache``: ``False`` (the default) runs the last ``max_length`` tokens through the model at every step. ``True`` (a
        bool) uses the key and value cache of the attention layers and the incremental mode of the position layers
        (``start_cache()``): the prompt is fed once and then only the newest token at each step, so a step no longer
        repeats the earlier positions. The tokens returned are the same as with ``False`` (to floating point rounding of
        the logits). The cache holds the whole sequence, so it is used only while the sequence fits in ``max_length``: when
        the prompt is longer than ``max_length``, or at the first step at which the context window starts to slide, the
        cache is dropped (``stop_cache()``) and generation continues without it, as with ``use_cache = False``. Every layer
        is out of the incremental mode when ``generate`` returns or raises.

        The model's parameters and gradients are not changed, and the model need not be compiled.
        """

        if not isinstance(use_cache, bool):
            raise ValueError('use_cache must be a bool, got {!r}'.format(use_cache))

        max_new_tokens = check_integer('max_new_tokens', max_new_tokens, minimum = 0)

        if isinstance(temperature, bool) or not isinstance(temperature, numbers.Real) or not math.isfinite(temperature) or temperature < 0:
            raise ValueError('temperature must be a finite real number of at least 0, got {!r}'.format(temperature))
        temperature = float(temperature)

        if top_k is not None:
            top_k = check_integer('top_k', top_k)

        rows, single = self.check_prompt(tokens)

        started = []
        if use_cache and B.shape(rows)[1] <= self.max_length:
            started = [layer for layer in self.all_layers() if hasattr(layer, 'start_cache')]

        try:
            for layer in started:
                layer.start_cache()

            rows = self.generate_steps(rows, max_new_tokens, temperature, top_k, started)
        finally:
            for layer in started:
                layer.stop_cache()

        result = B.to_numpy(rows) # int64 on both backends

        return result[0] if single else result

    def generate_steps(self, rows, max_new_tokens, temperature, top_k, started):
        """ the steps of generate: while the layers in started hold a cache, feed the prompt once and then the newest token; after the window slides, the last max_length tokens """

        fed = 0 # tokens of rows already given to the cached layers
        for _ in range(max_new_tokens):
            length = B.shape(rows)[1]
            start  = context_start(length, self.max_length)
            if started and start > 0:
                for layer in started:
                    layer.stop_cache()
                started = []

            logits = self.forward(rows[:, fed:] if started else rows[:, start:], training = False)[:, -1, :]
            fed    = length
            chosen = self.greedy(logits) if temperature == 0 else self.sample(logits, temperature, top_k)
            rows   = B.concatenate([rows, B.expand_dims(chosen, 1)], axis = 1)

        return rows

    @staticmethod
    def greedy(logits):
        """ per row, the index of the largest logit, the first one on a tie """

        return B.argsort(logits, axis = 1, descending = True)[:, 0]

    def sample(self, logits, temperature, top_k):
        """ per row, one index drawn with the softmax of (logits / temperature) over the logits that are at least the k-th largest """

        count     = top_k_count(top_k is not None, top_k if top_k is not None else 0, self.vocab_size)
        order     = B.argsort(logits, axis = 1, descending = True)
        threshold = B.take_along_axis(logits, order[:, count - 1:count], axis = 1)
        scaled    = (logits - B.max(logits, axis = 1, keepdims = True)) / temperature
        weights   = B.where(logits >= threshold, B.exp(scaled), 0.0)
        probs     = weights / B.sum(weights, axis = 1, keepdims = True)
        cdf       = B.cumsum(probs, axis = 1)
        draw      = B.uniform(0.0, 1.0, (B.shape(logits)[0], 1), dtype = B.dtype(logits)) * cdf[:, -1:]
        above     = B.astype(cdf > draw, 'int64')
        first     = B.argmax(above, axis = 1)

        # a draw that rounds up to the total finds no cdf above it: take the most probable token then
        return B.where(B.max(above, axis = 1) > 0, first, B.argmax(probs, axis = 1))
