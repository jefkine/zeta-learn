# -*- coding: utf-8 -*-

import numbers

from ..base import Layer
from ..embedding import Embedding
from ..normalization import LayerNormalization, RMSNorm
from .block import TransformerBlock
from .decoder import DecoderBlock
from .positional import PositionalEmbedding, PositionalEncoding
from .feedforward import check_units, check_activation
from ztlearn import backend as B


def check_integer(name, value, minimum = 1):
    """ the value as an int, or a ValueError naming the argument (a bool is not an integer here) """

    if isinstance(value, bool) or not isinstance(value, numbers.Integral) or value < minimum:
        raise ValueError('{} must be an integer of at least {}, got {!r}'.format(name, minimum, value))

    return int(value)


class EncoderDecoder(Layer):

    """
    **Encoder-Decoder**

    The encoder-decoder transformer of Vaswani et al., 2017, as one layer. It reads a source sequence with an encoder and
    writes a target sequence with a decoder that attends to the encoder's output (the memory).

    The input is an array of integer tokens of shape ``(N, S + t)``: the ``S = source_length`` source tokens followed by
    the ``t`` decoder input tokens (the target shifted right by one, see ``seq2seq_pairs``), with ``1 <= t <= T``. The layer
    is built on the per-sample shape ``(S + T,)``. Float arrays of whole numbers are accepted, as ``Embedding`` does. The
    output has shape ``(N, t, D)`` with ``D = embedding_dim``; ``output_shape`` is ``(T, D)``.

    Sublayers, registered in this order (``n = num_layers``):

    1. ``source_embedding``: ``Embedding(source_vocab, D)``
    2. ``source_positions``: ``PositionalEmbedding`` for ``positional = 'learned'``, ``PositionalEncoding`` for ``'sinusoidal'``
    3. ``encoder_1`` ... ``encoder_n``: ``TransformerBlock(num_heads, units, activation, dropout, causal = False, normalization = normalization)``
    4. ``encoder_norm``: ``LayerNormalization`` for ``normalization = 'layer'``, ``RMSNorm`` for ``'rms'``
    5. ``target_embedding``: ``Embedding(target_vocab, D)``
    6. ``target_positions``: as ``source_positions``
    7. ``decoder_1`` ... ``decoder_n``: ``DecoderBlock(num_heads, units, activation, dropout, normalization = normalization)``

    The encoder is not causal: every source position sees the whole source. The decoder is causal: a target position sees
    the earlier target positions and the whole memory. The layer owns no parameter; all weights are in the sublayers.

    ``encode(source, training = False)``: ``source`` of shape ``(N, S)``; returns the memory ``(N, S, D)``:
    ``encoder_norm(encoder_n(... encoder_1(source_positions(source_embedding(source)))))``.

    ``decode(target, memory, training = False, source_mask = None)``: ``target`` of shape ``(N, t)``; returns ``(N, t, D)``:
    ``h = target_positions(target_embedding(target))``, then ``h = decoder_i([h, memory])`` for each ``i``. ``source_mask`` is
    an ``(N, S)`` mask given to the cross-attention of every decoder block (non-zero: real); when it is ``None`` the mask that the
    last ``encode`` remembered is used (none without ``pad_token``).

    ``pad_token``: ``None`` (the default, no masks) or a whole number in ``[0, source_vocab)`` and ``[0, target_vocab)``, the id that
    pads the source on the right (one id for both sides). Then ``encode`` builds the source mask ``source != pad_token`` itself,
    remembers it, and gives it to every encoder block (as ``mask``: padded source positions are not attended to) and, through
    ``decode``, to every decoder block (as ``context_mask``). Every source row needs one real token (``ValueError`` otherwise). The
    decoder's own attention gets no padding mask: targets are padded on the right, and the causal mask already keeps a real position from
    seeing the padding after it; the loss must ignore the padded labels (``masked_sparse_categorical_crossentropy``). A pad token adds
    no parameter.

    ``forward(inputs, training = False)`` is ``decode(inputs[:, S:], encode(inputs[:, :S]))``.

    ``backward(grad)`` runs the decoder blocks in reverse, adds their gradients for the memory, sends the sum back through
    ``encoder_norm`` and the encoder, and sets the gradient of every parameter. Its return value is an array of zeros of
    the shape of the input (the inputs are integers).

    Arguments:
        source_vocab: number of source tokens
        target_vocab: number of target tokens
        source_length: ``S``, the number of source tokens
        embedding_dim: ``D``
        num_layers: number of encoder blocks and of decoder blocks
        num_heads: attention heads, a divisor of ``embedding_dim``
        positional: ``'learned'`` or ``'sinusoidal'``
        normalization: ``'layer'`` or ``'rms'``
        pad_token: ``None`` or the id of the padding token (see above)

    References:
        [1] Attention Is All You Need
            * [Ashish Vaswani et al., 2017] https://arxiv.org/abs/1706.03762
            * [PDF] https://arxiv.org/pdf/1706.03762.pdf
    """

    def __init__(self,
                       source_vocab,
                       target_vocab,
                       source_length,
                       embedding_dim,
                       num_layers,
                       num_heads,
                       units         = None,
                       activation    = 'gelu',
                       dropout       = 0.0,
                       normalization = 'layer',
                       positional    = 'learned',
                       input_shape   = None,
                       pad_token     = None):

        source_vocab  = check_integer('source_vocab',  source_vocab)
        target_vocab  = check_integer('target_vocab',  target_vocab)
        source_length = check_integer('source_length', source_length)
        embedding_dim = check_integer('embedding_dim', embedding_dim)
        num_layers    = check_integer('num_layers',    num_layers)
        num_heads     = check_integer('num_heads',     num_heads)

        if embedding_dim % num_heads != 0:
            raise ValueError('num_heads ({}) must divide embedding_dim ({})'.format(num_heads, embedding_dim))

        if not isinstance(positional, str) or positional not in ('learned', 'sinusoidal'):
            raise ValueError("positional must be 'learned' or 'sinusoidal', got {!r}".format(positional))

        if not isinstance(normalization, str) or normalization not in ('layer', 'rms'):
            raise ValueError("normalization must be 'layer' or 'rms', got {!r}".format(normalization))

        if isinstance(dropout, bool) or not isinstance(dropout, numbers.Real) or not 0 <= dropout < 1:
            raise ValueError('dropout must be a real number with 0 <= dropout < 1, got {!r}'.format(dropout))

        if pad_token is not None:
            if isinstance(pad_token, bool) or not isinstance(pad_token, numbers.Integral) or not 0 <= pad_token < min(source_vocab, target_vocab):
                raise ValueError('pad_token must be None or an integer in [0, {}) (inside both vocabularies), got {!r}'.format(min(source_vocab, target_vocab), pad_token))

            pad_token = int(pad_token)

        self.pad_token     = pad_token
        self.source_vocab  = source_vocab
        self.target_vocab  = target_vocab
        self.source_length = source_length
        self.embedding_dim = embedding_dim
        self.num_layers    = num_layers
        self.num_heads     = num_heads
        self.units         = check_units(units)
        self.activation    = check_activation(activation)
        self.dropout       = float(dropout)
        self.normalization = normalization
        self.positional    = positional

        if input_shape is not None:
            self.input_shape = tuple(input_shape)

        self.encoder_layers = []
        self.decoder_layers = []
        self.source_mask    = None # (N, S) array of the last encode with a pad token
        self.input_size     = None # shape of the last input, for the gradient that backward returns

    @property
    def output_shape(self):
        if self.input_shape is None or len(self.input_shape) != 1:
            return None

        return (self.input_shape[0] - self.source_length, self.embedding_dim)

    def create_parameters(self):
        shape = self.input_shape
        if len(shape) != 1 or isinstance(shape[0], bool) or not isinstance(shape[0], numbers.Integral) or shape[0] <= self.source_length:
            raise ValueError('EncoderDecoder needs an input shape (L,) with L > source_length ({}), got {}'.format(self.source_length, str(tuple(shape))))

        self.source_mask = None

        source_length = self.source_length
        target_length = int(shape[0]) - source_length
        features      = self.embedding_dim

        norm_class = LayerNormalization if self.normalization == 'layer' else RMSNorm

        def positions(length):
            return PositionalEmbedding(length) if self.positional == 'learned' else PositionalEncoding()

        self.source_embedding_layer = self.build_sublayer('source_embedding', Embedding(self.source_vocab, features, input_length = source_length), (source_length,))
        self.source_positions_layer = self.build_sublayer('source_positions', positions(source_length), (source_length, features))

        self.encoder_layers = []
        for index in range(1, self.num_layers + 1):
            block = TransformerBlock(self.num_heads, self.units, self.activation, self.dropout, causal = False, normalization = self.normalization)
            self.encoder_layers.append(self.build_sublayer('encoder_{}'.format(index), block, (source_length, features)))

        self.encoder_norm_layer = self.build_sublayer('encoder_norm', norm_class(), (source_length, features))

        self.target_embedding_layer = self.build_sublayer('target_embedding', Embedding(self.target_vocab, features, input_length = target_length), (target_length,))
        self.target_positions_layer = self.build_sublayer('target_positions', positions(target_length), (target_length, features))

        self.decoder_layers = []
        for index in range(1, self.num_layers + 1):
            block = DecoderBlock(self.num_heads, self.units, self.activation, self.dropout, normalization = self.normalization)
            self.decoder_layers.append(self.build_sublayer('decoder_{}'.format(index), block, [(target_length, features), (source_length, features)]))

    def target_length(self):
        return self.input_shape[0] - self.source_length

    def encode(self, source, training = False):
        """ the memory ``(N, S, D)`` of source tokens ``(N, S)`` """

        if source.shape[-1] != self.source_length:
            raise ValueError('source must have source_length = {} tokens per row, got {}'.format(self.source_length, source.shape[-1]))

        self.source_mask = None
        if self.pad_token is not None:
            self.source_mask = B.astype(B.detach(source) != self.pad_token, 'int64')

        hidden = self.source_positions_layer.forward(self.source_embedding_layer.forward(source, training), training)
        for block in self.encoder_layers:
            if self.source_mask is None:
                hidden = block.forward(hidden, training)
            else:
                hidden = block.forward(hidden, training, mask = self.source_mask)

        return self.encoder_norm_layer.forward(hidden, training)

    def decode(self, target, memory, training = False, source_mask = None):
        """ the decoder output ``(N, t, D)`` of target tokens ``(N, t)`` given the memory of the source """

        if target.shape[-1] < 1 or target.shape[-1] > self.target_length():
            raise ValueError('target must have from 1 to {} tokens per row, got {}'.format(self.target_length(), target.shape[-1]))

        if source_mask is None:
            source_mask = self.source_mask

        hidden = self.target_positions_layer.forward(self.target_embedding_layer.forward(target, training), training)
        for block in self.decoder_layers:
            if source_mask is None:
                hidden = block.forward([hidden, memory], training)
            else:
                hidden = block.forward([hidden, memory], training, context_mask = source_mask)

        return hidden

    def forward(self, inputs, training = False):
        length = inputs.shape[-1]
        lowest = self.source_length + 1
        top    = self.source_length + self.target_length()
        if length < lowest or length > top:
            raise ValueError('EncoderDecoder takes from source_length + 1 = {} to source_length + target length = {} tokens per row, got {}'.format(lowest, top, length))

        self.input_size = tuple(inputs.shape)

        memory = self.encode(inputs[:, :self.source_length], training)

        return self.decode(inputs[:, self.source_length:], memory, training)

    def backward(self, grad):
        grad_memory = None
        for block in reversed(self.decoder_layers):
            grad, grad_context = block.backward(grad)
            grad_memory        = grad_context if grad_memory is None else grad_memory + grad_context

        self.target_embedding_layer.backward(self.target_positions_layer.backward(grad))

        grad_memory = self.encoder_norm_layer.backward(grad_memory)
        for block in reversed(self.encoder_layers):
            grad_memory = block.backward(grad_memory)

        self.source_embedding_layer.backward(self.source_positions_layer.backward(grad_memory))

        return B.zeros(self.input_size)
