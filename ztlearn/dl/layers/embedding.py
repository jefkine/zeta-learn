# -*- coding: utf-8 -*-

import numpy as np

from .base import Layer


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

        self.init_method = None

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
        self.inputs = np.asarray(inputs).astype(int) # tokenized inputs

        return self.weights.value[self.inputs]

    def backward(self, grad):
        if self.trainable:
            dweights = np.zeros_like(self.weights.value)

            # a row used several times receives the sum of its gradients
            np.add.at(dweights, self.inputs.reshape(-1), grad.reshape(-1, self.output_dim))
            self.weights.grad = dweights

        # the inputs are indices: there is no gradient to pass on
        return np.zeros(self.inputs.shape)
