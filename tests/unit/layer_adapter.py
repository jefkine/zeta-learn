# -*- coding: utf-8 -*-

"""
The one place where the unit tests reach into a layer.

The layer tests call the functions below and never name the layer contract (the
prepare, forward and backward methods) or a layer's weight attributes. A later change
to the layer interface then changes this module and not each test.

Layers apply the optimizer inside the backward pass. A parameter gradient is therefore
recovered from the update: with plain SGD, a constant learning rate lr (decay disabled)
and weights W, the gradient is (W_before - W_after) / lr.
"""

import numpy as np

from ztlearn.optimizers import SGD

# the arrays each layer class allocates when it is prepared, by attribute name.
# GRU allocates W_states and b_states but its forward and backward passes never use them.
PARAMETERS = {
    'Dense'                : ['weights', 'bias'],
    'Conv2D'               : ['weights', 'bias'],
    'ConvLoop2D'           : ['weights', 'bias'],
    'Embedding'            : ['weights'],
    'BatchNormalization'   : ['gamma', 'beta'],
    'LayerNormalization1D' : ['gamma', 'beta'],
    'RNN'                  : ['W_input', 'W_output', 'W_recur', 'b_input', 'b_output'],
    'GRU'                  : ['W_update', 'W_reset', 'W_cell', 'W_states', 'W_final',
                              'b_update', 'b_reset', 'b_cell', 'b_states', 'b_final'],
    'LSTM'                 : ['W_input', 'W_forget', 'W_output', 'W_cell', 'W_final',
                              'b_input', 'b_forget', 'b_output', 'b_cell', 'b_final']
}


def parameter_names(layer_class_name):
    """ names of the parameter arrays of a layer class; empty for layers without parameters """
    return list(PARAMETERS.get(layer_class_name, []))


def build_layer(layer, input_shape = None, lr = 0., initializer = 'he_uniform', seed = None):
    """
    Prepare a layer for the given per-sample input shape and return it.

    lr          : constant learning rate of a plain SGD optimizer with decay disabled. A learning
                  rate of 0 leaves every parameter unchanged by the backward pass.
    initializer : name of the weight initializer.
    seed        : when given, every parameter array is overwritten in place with uniform values
                  in [-0.5, 0.5) drawn from numpy.random.RandomState(seed), so that biases are
                  not all zero. When None the initializer output is kept as it is.
    """

    if input_shape is not None:
        layer.input_shape = input_shape

    if hasattr(layer, 'weight_initializer'):
        layer.weight_initializer = initializer

    if hasattr(layer, 'weight_optimizer'):
        layer.weight_optimizer = SGD(lr = lr, decay_lr = False)

    layer.prep_layer()

    if seed is not None:
        rng = np.random.RandomState(seed)
        for array in parameters(layer).values():
            array[...] = rng.uniform(-0.5, 0.5, array.shape)

    return layer


def seed_library_random(seed):
    """ seed the random source the library draws from (the global numpy generator) """
    np.random.seed(seed)


def parameters(layer):
    """ the live parameter arrays of a layer, by attribute name """
    return {name: getattr(layer, name) for name in parameter_names(type(layer).__name__)}


def forward(layer, inputs, train_mode = True):
    """ run the forward pass and return the output """
    return layer.pass_forward(inputs, train_mode)


def backward(layer, grad, batch_size = 1):
    """ run the backward pass with an upstream gradient and return the gradient for the inputs """
    return layer.pass_backward(grad, 1, 1, batch_size)


def input_gradient(layer, inputs, grad, train_mode = True):
    """ forward on inputs, then backward with grad; the returned input gradient """
    forward(layer, inputs, train_mode)
    return backward(layer, grad, inputs.shape[0])


def parameter_gradients(layer, inputs, grad, lr, train_mode = True):
    """
    Gradient the layer computed for each parameter, recovered from the SGD update.

    The layer must have been built with the same lr. Returns a dict by attribute name.
    The parameters of the layer are changed by this call.
    """

    before = {name: array.copy() for name, array in parameters(layer).items()}

    forward(layer, inputs, train_mode)
    backward(layer, grad, inputs.shape[0])

    after = parameters(layer)

    return {name: (before[name] - after[name]) / lr for name in before}
