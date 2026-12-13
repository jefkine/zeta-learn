# -*- coding: utf-8 -*-

"""
The one place where the unit tests reach into a layer.

The layer tests call the functions below and never name the layer contract (the build,
forward and backward methods) or a layer's parameter attributes. A later change to the layer
interface then changes this module and not each test.

A layer's parameters are Parameter objects. The backward pass sets p.grad and leaves p.value
alone, so a parameter gradient is read from p.grad.

The tests hold their data in numpy arrays. forward, backward and input_gradient convert what they
are given to arrays of the active backend and return numpy arrays; parameter_gradients returns
numpy arrays. A test that calls a layer directly uses tensor and to_np (from gradcheck).
"""

import numpy as np
from ztlearn import backend as B

from gradcheck import tensor, to_np

# the parameters each layer class creates when it is built, by attribute name (the short name)
PARAMETERS = {
    'Dense'                : ['weights', 'bias'],
    'Conv2D'               : ['weights', 'bias'],
    'ConvLoop2D'           : ['weights', 'bias'],
    'Embedding'            : ['weights'],
    'BatchNormalization'   : ['gamma', 'beta'],
    'LayerNormalization1D' : ['gamma', 'beta'],
    'RNN'                  : ['W_input', 'W_output', 'W_recur', 'b_input', 'b_output'],
    'GRU'                  : ['W_update', 'W_reset', 'W_cell', 'W_final',
                              'b_update', 'b_reset', 'b_cell', 'b_final'],
    'LSTM'                 : ['W_input', 'W_forget', 'W_output', 'W_cell', 'W_final',
                              'b_input', 'b_forget', 'b_output', 'b_cell', 'b_final']
}


def parameter_names(layer_class_name):
    """ names of the parameters of a layer class; empty for layers without parameters """
    return list(PARAMETERS.get(layer_class_name, []))


def build_layer(layer, input_shape = None, initializer = 'he_uniform', seed = None):
    """
    Build a layer for the given per-sample input shape and return it.

    initializer : name of the weight initializer.
    seed        : when given, every parameter value is replaced (assigned, not written into) with uniform
                  values in [-0.5, 0.5) drawn from numpy.random.RandomState(seed), so that biases are
                  not all zero. When None the initializer output is kept as it is.
    """

    if hasattr(layer, 'weight_initializer'):
        layer.weight_initializer = initializer

    layer.build(input_shape)

    if seed is not None:
        rng = np.random.RandomState(seed)
        for parameter in parameters(layer).values():
            parameter.value = tensor(rng.uniform(-0.5, 0.5, B.shape(parameter.value)), B.dtype(parameter.value))

    return layer


def seed_library_random(seed):
    """ seed the random source the library draws from (the global numpy generator) """
    B.seed(seed)


def parameters(layer):
    """ the live Parameter objects of a layer, by attribute name """
    return {name: getattr(layer, name) for name in parameter_names(type(layer).__name__)}


def forward(layer, inputs, training = True):
    """ run the forward pass on inputs (numpy or backend array) and return the output as a numpy array """
    return to_np(layer.forward(tensor(inputs), training))


def backward(layer, grad):
    """ run the backward pass with an upstream gradient and return the gradient for the inputs as a numpy array """
    return to_np(layer.backward(tensor(grad)))


def input_gradient(layer, inputs, grad, training = True):
    """ forward on inputs, then backward with grad; the returned input gradient """
    forward(layer, inputs, training)
    return backward(layer, grad)


def parameter_gradients(layer, inputs, grad, training = True):
    """
    Gradient the layer computed for each parameter: forward on inputs, backward with grad,
    then a copy of p.grad by attribute name.
    """

    forward(layer, inputs, training)
    backward(layer, grad)

    return {name: np.array(to_np(parameter.grad)) for name, parameter in parameters(layer).items()}
