# -*- coding: utf-8 -*-

from .base import Layer
from .core import Activation


class Stack(Layer):

    """
    **Stack**

    A chain of layers that is itself a layer: the output of each child is the input of the next.

    Forward:  ``y = f_n(... f_2(f_1(x)))``

    Backward: with ``g`` the gradient of the loss with respect to ``y``, the children's backward
    passes run in reverse order, ``g_(k-1) = f_k.backward(g_k)``, and the gradient for ``x`` is returned.
    The parameter gradients are set by the children; the stack sets none itself.

    A child given an ``activation`` argument is followed by its ``Activation`` layer, as
    ``Sequential.add`` does. The children are named ``<stack name>/<class name in lower case>_<n>``.
    The input shape is the shape given to ``build``, else the ``input_shape`` argument, else the
    first child's own ``input_shape``.

    Example::

        Stack(Dense(64, activation = 'relu'), Dense(10))
    """

    def __init__(self, *layers, input_shape = None):
        self.input_shape = input_shape
        self.layers      = self.check_layers(layers)

    def check_layers(self, layers):
        name = type(self).__name__.lower()
        if len(layers) == 0:
            raise ValueError('{}: at least one layer is needed'.format(name))

        for layer in layers:
            if not isinstance(layer, Layer):
                raise TypeError('{}: every argument must be a Layer, got {!r}'.format(name, layer))

        if len({id(layer) for layer in layers}) != len(layers):
            raise ValueError('{}: the same layer instance was given twice'.format(name))

        return tuple(layers)

    def resolve_input_shape(self, input_shape = None):
        if input_shape is None and self.input_shape is None:
            input_shape = self.layers[0].input_shape

        return super().resolve_input_shape(input_shape)

    @property
    def output_shape(self):
        children = self.sublayers()
        return children[-1].output_shape if children else self.input_shape

    def create_parameters(self):
        # every build rebuilds the given instances; Layer.build resets their parameters
        shape = self.input_shape
        for layer in self.layers:
            shape = self.add_child(layer, shape).output_shape

            # the activation shorthand, as in Sequential.add
            activation_name = getattr(layer, 'layer_activation', None)
            if activation_name is not None:
                shape = self.add_child(Activation(activation_name), shape).output_shape

    def add_child(self, layer, input_shape):
        """ build the layer as the next child, named '<class name in lower case>_<n>' with n counting the children of that class """

        class_name = type(layer).__name__
        same_class = sum(1 for child in self.sublayers() if type(child).__name__ == class_name)

        return self._register_sublayer('{}_{}'.format(class_name.lower(), same_class + 1), layer, input_shape)

    def chain_forward(self, inputs, training):
        outputs = inputs
        for child in self.sublayers():
            outputs = child.forward(outputs, training)

        return outputs

    def chain_backward(self, grad):
        for child in reversed(self.sublayers()):
            grad = child.backward(grad)

        return grad

    def forward(self, inputs, training = False):
        return self.chain_forward(inputs, training)

    def backward(self, grad):
        return self.chain_backward(grad)


class Residual(Stack):

    """
    **Residual**

    A residual block: the input is added to the output of a chain of layers (a skip connection).
    See He et al., *Deep Residual Learning for Image Recognition*, 2015 (arXiv 1512.03385).

    Forward:  ``y = x + F(x)`` with ``F(x) = f_n(... f_2(f_1(x)))`` the chain of the children.

    Backward: ``dL/dx = dL/dy + (dF/dx)^T dL/dy``, that is the incoming gradient ``g`` plus the
    gradient ``g_chain`` that the chain's backward passes return for ``g``. The children set the
    parameter gradients; the block sets none itself.

    The chain must give back the shape of its input, so that the two can be added: a
    ``ValueError`` is raised at build otherwise. There is no projection on the skip path.

    Example::

        Residual(Dense(64, activation = 'relu'), Dense(64))
    """

    @property
    def output_shape(self):
        return self.input_shape

    def create_parameters(self):
        super().create_parameters()

        chain_shape = tuple(self.sublayers()[-1].output_shape)
        if chain_shape != tuple(self.input_shape):
            raise ValueError('layer {}: the output shape of the chain {} differs from the input shape {}, so the input cannot be added to it'.format(
                              self.name, chain_shape, tuple(self.input_shape)))

    def forward(self, inputs, training = False):
        return inputs + self.chain_forward(inputs, training)

    def backward(self, grad):
        return grad + self.chain_backward(grad)
