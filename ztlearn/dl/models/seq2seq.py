# -*- coding: utf-8 -*-

from ztlearn import backend as B
from .sequential import Sequential


class Seq2Seq(Sequential):

    """
    **Seq2Seq**

    The encoder-decoder transformer of Vaswani et al., 2017 (figure 1), written as two ``Sequential`` models that this model joins:
    the ``encoder`` (the left column of the figure) and the ``decoder`` (the right column, built with ``context = encoder``, so that its
    ``CrossAttention`` boxes read the encoder output)::

        encoder = Sequential(layer_prefix = 'encoder_')
        encoder.add(Embedding(source_vocab, 64, input_length = S))
        encoder.add(PositionalEncoding())
        encoder.add(AddNorm(MultiHeadAttention(4)))
        encoder.add(AddNorm(FeedForward(256)))

        decoder = Sequential(layer_prefix = 'decoder_', context = encoder)
        decoder.add(Embedding(target_vocab, 64, input_length = T))
        decoder.add(PositionalEncoding())
        decoder.add(AddNorm(MultiHeadAttention(4, causal = True)))
        decoder.add(AddNorm(CrossAttention(4)))
        decoder.add(AddNorm(FeedForward(256)))
        decoder.add(Dense(target_vocab))

        model = Seq2Seq(encoder, decoder)

    Both models start from tokens: the first layer of each has a 1-D input shape, ``(S,)`` for the encoder and ``(T,)`` for the decoder;
    ``source_length`` (``S``) and ``target_length`` (``T``) are read from them. The model takes one integer array ``(N, S + t)`` with
    ``1 <= t <= T``, the ``S`` source tokens followed by the ``t`` decoder input tokens, as ``Transformer`` does, so ``fit``, ``evaluate``,
    ``predict``, ``seq2seq_pairs`` and the losses are used unchanged. It outputs the decoder's output ``(N, t, V)`` (logits when the decoder
    ends in ``Dense(V)``), so ``compile`` defaults to ``sparse_categorical_crossentropy``.

    * ``encode(source, training = False)`` gives the memory, the encoder's output for ``source`` ``(N, S)``.
    * ``decode(target, memory, training = False)`` gives the decoder's output for ``target`` ``(N, t)``; each ``takes_context`` layer reads ``memory``.
    * ``forward(inputs, training = False)`` is ``decode(inputs[:, S:], encode(inputs[:, :S]))``; ``backward(grad)`` sends the gradient through the
      decoder, then its context gradient through the encoder, and returns an all-zero array of the input's shape (the inputs are tokens).
    * ``layers`` is the encoder's layers followed by the decoder's, read from the two models at each access; ``all_layers()`` and ``parameters()``
      list the encoder first. ``add`` raises ``TypeError``: layers are added to the encoder or to the decoder.
    * ``trainable``, ``summary``, ``save_weights`` and ``load_weights`` cover both models, with one optimizer. ``compile`` checks that the parameter
      names of the two models differ (give them different ``layer_prefix`` values).

    The models are checked at construction and again in ``compile``: layers added to the encoder after the decoder was built change the
    context shape the decoder's layers were built for, which is refused with a ``ValueError``. ``translate`` writes a target with the model.

    References:
        [1] Attention Is All You Need
            * [Ashish Vaswani et al., 2017] https://arxiv.org/abs/1706.03762
            * [PDF] https://arxiv.org/pdf/1706.03762.pdf
    """

    def __init__(self, encoder, decoder, model_name = 'ztlearn_seq2seq'):
        if not isinstance(encoder, Sequential):
            raise ValueError('encoder must be a Sequential, got {!r}'.format(encoder))

        if not isinstance(decoder, Sequential):
            raise ValueError('decoder must be a Sequential, got {!r}'.format(decoder))

        self.encoder    = encoder
        self.decoder    = decoder
        self.model_name = model_name

        self.layer_num    = 0
        self.is_trainable = True
        self.source_length, self.target_length = self.check_models()

        self.last_rows    = 0 # batch size and width of the last forward pass, for the zeros of backward
        self.last_columns = 0

    @property
    def layers(self):
        return list(self.encoder.layers) + list(self.decoder.layers)

    @property
    def trainable(self):
        return self.is_trainable

    @trainable.setter
    def trainable(self, is_trainable):
        self.is_trainable = is_trainable
        self.encoder.trainable = is_trainable
        self.decoder.trainable = is_trainable

    def check_models(self):
        """ the two models checked as a pair; returns (source_length, target_length) """

        encoder, decoder = self.encoder, self.decoder

        if encoder.context is not None:
            raise ValueError('encoder must be a Sequential without a context, got one with the context {!r}'.format(encoder.context))

        if decoder.context is not encoder:
            raise ValueError('decoder must be a Sequential built with context = encoder (the same object), got context = {!r}'.format(decoder.context))

        if not encoder.layers:
            raise ValueError('encoder has no layer: add the layers of the encoder first')

        if not decoder.layers:
            raise ValueError('decoder has no layer: add the layers of the decoder first')

        lengths = []
        for name, model in (('encoder', encoder), ('decoder', decoder)):
            shape = model.layers[0].input_shape
            if shape is None or len(tuple(shape)) != 1:
                raise ValueError('{}: the first layer must take tokens, an input of shape (length,), got the input shape {!r}'.format(name, shape))

            lengths.append(int(tuple(shape)[0]))

        context_layers = [layer for layer in decoder.layers if layer.takes_context]
        if not context_layers:
            raise ValueError('decoder has no layer that reads the context (CrossAttention, DecoderBlock or an AddNorm around them)')

        memory_shape = tuple(encoder.layers[-1].output_shape)
        for layer in context_layers:
            built_for = tuple(layer.input_shape[1])
            if built_for != memory_shape:
                raise ValueError('decoder: {} was built for the context shape {} but the encoder now ends with the shape {} '
                                 '(layers were added to the encoder after the decoder was built)'.format(layer.name, built_for, memory_shape))

        return lengths[0], lengths[1]

    def add(self, layer):
        raise TypeError('Seq2Seq.add: add layers to the encoder or to the decoder, not to the Seq2Seq model, got {!r}'.format(layer))

    def compile(self, loss = 'sparse_categorical_crossentropy', optimizer = {}):
        self.check_models()

        super(Seq2Seq, self).compile(loss, optimizer)

    def encode(self, source, training = False):
        """ the memory ``(N, S, C)``: the encoder's output for the source tokens ``(N, S)`` """

        return self.encoder.forward(source, training)

    def decode(self, target, memory, training = False):
        """ the decoder's output ``(N, t, V)`` for the target tokens ``(N, t)``, 1 <= t <= T, each takes_context layer reading ``memory`` """

        width = B.shape(target)[-1]
        if width < 1 or width > self.target_length:
            raise ValueError('target must have from 1 to {} tokens per row, got {}'.format(self.target_length, width))

        return self.decoder.forward([target, memory], training)

    def forward(self, inputs, training = False):
        shape = B.shape(inputs)
        if len(shape) != 2 or shape[1] < self.source_length + 1 or shape[1] > self.source_length + self.target_length:
            raise ValueError('inputs must have shape (N, S + t) with S = {} and 1 <= t <= {} (from {} to {} columns), got shape {}'.format(
                              self.source_length, self.target_length, self.source_length + 1, self.source_length + self.target_length, shape))

        self.last_rows    = shape[0]
        self.last_columns = shape[1]

        memory = self.encode(inputs[:, :self.source_length], training)

        return self.decode(inputs[:, self.source_length:], memory, training)

    def backward(self, grad):
        grad_target, grad_memory = self.decoder.backward(grad)
        self.encoder.backward(grad_memory)

        return B.zeros((self.last_rows, self.last_columns))
