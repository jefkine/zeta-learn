# -*- coding: utf-8 -*-

from .base import Layer
from ztlearn import backend as B


class Embedding(Layer):

    def __init__(self,
                       input_dim,                   # number of unique words in the text dataset
                       output_dim,                  # size of the embedding vectors
                       embeddings_init = 'uniform', # init type for the embedding matrix (weights)
                       input_length    = 10):       # size of input sentences

        self.input_dim    = input_dim
        self.output_dim   = output_dim
        self.input_length = input_length
        self.input_shape  = (input_length,)

        self.init_method   = None
        self.tied_gradient = None # set by a TiedDense that uses this layer, consumed by backward

    @property
    def weight_initializer(self):
        return self.init_method

    @weight_initializer.setter
    def weight_initializer(self, init_method):
        self.init_method = init_method

    @property
    def output_shape(self):
        return (self.input_length, self.output_dim)

    def create_parameters(self):
        self.kernel_shape = (self.input_dim, self.output_dim)
        self.add_parameter('weights', self.initial_weights(self.kernel_shape)) # embeddings

    # inputs should be gotten from sentences_tokens = get_sentence_tokens(text_input)
    def forward(self, inputs, training = False):
        self.inputs        = B.asarray(inputs, dtype = 'int64') # tokenized inputs
        self.tied_gradient = None

        return B.embedding_lookup(self.weights.value, self.inputs)

    def backward(self, grad):
        if self.trainable:
            # a row used several times receives the sum of its gradients
            own = B.embedding_backward(grad, self.inputs, self.input_dim)
            # the gradient of the output side of a TiedDense is added to the gradient of the lookup
            self.weights.grad = own if self.tied_gradient is None else own + self.tied_gradient

        self.tied_gradient = None

        # the inputs are indices: there is no gradient to pass on
        return B.zeros(B.shape(self.inputs))


class TiedDense(Layer):

    """
    **Tied Dense**

    The output layer of a language model that uses the weights of an ``Embedding`` layer as its output matrix
    (weight tying). It maps vectors of size ``D`` to scores over the ``V`` tokens of the vocabulary, with no bias.

    The layer owns no parameter: ``parameters()`` is empty and nothing is saved for it. It reads ``source.weights``
    (shape ``(V, D)``) at every call, so it always uses the current values of the ``Embedding``. It must come after
    its source in the same model.

    Forward:
        ``y = x @ transpose(E)``, with ``E = source.weights`` and ``x`` of shape ``(..., D)``; ``y`` has shape ``(..., V)``

    Backward, with ``G`` the incoming gradient and ``X`` the input, both flattened to rows:
        gradient of ``E`` from this use: ``transpose(G) @ X``, of shape ``(V, D)``
        gradient for the previous layer: ``G @ E``

    The gradient of ``E`` is handed to the source ``Embedding`` through its ``tied_gradient`` attribute (added to what
    is there, so several ``TiedDense`` layers can use one ``Embedding``); the ``Embedding`` adds it to the gradient of
    its own lookup in its ``backward``. A source that is not trainable gets nothing.

    Arguments:
        source: an ``Embedding`` layer

    References:
        [1] Using the Output Embedding to Improve Language Models
            * [Ofir Press and Lior Wolf, 2017] https://arxiv.org/abs/1608.05859
    """

    def __init__(self, source):
        if not isinstance(source, Embedding):
            raise ValueError('source must be an Embedding layer, got {!r}'.format(source))

        self.source = source

    @property
    def output_shape(self):
        return tuple(self.input_shape[:-1]) + (self.source.input_dim,)

    def build(self, input_shape = None):
        shape = self.resolve_input_shape(input_shape)

        if getattr(self.source, '_parameters', None) in (None, []):
            raise ValueError('source {} is not built: build the Embedding before the TiedDense'.format(self.source.name))

        if shape[-1] != self.source.output_dim:
            raise ValueError('the last axis of the input ({}) must equal the embedding size of source ({})'.format(shape[-1], self.source.output_dim))

        super(TiedDense, self).build(shape)

    def forward(self, inputs, training = False):
        self.inputs = inputs

        return B.matmul(inputs, B.transpose(self.source.weights.value))

    def backward(self, grad):
        if self.source.trainable:
            input_rows = B.reshape(self.inputs, (-1, self.inputs.shape[-1]))
            grad_rows  = B.reshape(grad, (-1, grad.shape[-1]))
            tied       = B.matmul(B.transpose(grad_rows), input_rows)

            self.source.tied_gradient = tied if self.source.tied_gradient is None else self.source.tied_gradient + tied

        return B.matmul(grad, self.source.weights.value)
