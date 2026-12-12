# -*- coding: utf-8 -*-

from abc import ABC, abstractmethod

from ztlearn.parameter import Parameter
from ztlearn.initializers import InitializeWeights as init


class Layer(ABC):

    """
    **Layer**

    The contract of every layer: ``build``, ``forward``, ``backward`` and ``parameters``.
    ``backward`` only computes gradients (it sets ``grad`` on each parameter and returns the
    gradient for the layer input); the update of the values is done by an optimizer.

    The class level defaults let a subclass constructor leave out ``super().__init__()``.
    """

    _name        = None
    _trainable   = True
    _parameters  = None
    _input_shape = None

    @property
    def name(self):
        return self._name if self._name is not None else self.__class__.__name__.lower()

    @name.setter
    def name(self, name):
        self._name = name

    @property
    def input_shape(self):
        return self._input_shape

    @input_shape.setter
    def input_shape(self, input_shape):
        self._input_shape = input_shape

    @property
    def output_shape(self):
        # layers that change the per-sample shape override this property
        return self.input_shape

    @property
    def trainable(self):
        return self._trainable

    @trainable.setter
    def trainable(self, is_trainable):
        self._trainable = is_trainable
        for parameter in self.parameters():
            parameter.trainable = is_trainable

    @property
    def layer_name(self):
        return self.__class__.__name__

    def resolve_input_shape(self, input_shape = None):
        """
        Pick the per-sample input shape for build: the argument when given, otherwise the
        shape given to the constructor. Raises ValueError when neither exists.
        """

        shape = input_shape if input_shape is not None else self.input_shape
        if shape is None:
            raise ValueError('layer {}: build needs an input shape, none was given to build() or to the constructor'.format(self.name))

        return tuple(shape)

    def add_parameter(self, short_name, value):
        """
        Create the Parameter '<layer.name>/<short_name>' (the layer name is read now), keep it
        in creation order, make it the attribute <short_name> of the layer and return it.
        """

        parameter = Parameter(value, '{}/{}'.format(self.name, short_name), self._trainable)
        if self._parameters is None:
            self._parameters = []
        self._parameters.append(parameter)
        setattr(self, short_name, parameter)

        return parameter

    def initial_weights(self, shape):
        """ draw a weight array of the given shape with the layer's weight_initializer ('he_normal' when none is set) """

        return init(getattr(self, 'weight_initializer', None) or 'he_normal').initialize_weights(shape)

    def create_parameters(self):
        """ hook called by build after the input shape is stored; layers with parameters override it """

    def build(self, input_shape = None):
        """ store the per-sample input shape and create the layer's parameters """

        self.input_shape = self.resolve_input_shape(input_shape)
        self._parameters = []
        self.create_parameters()

    def parameters(self):
        return list(self._parameters) if self._parameters is not None else []

    def buffers(self):
        """ state that forward depends on besides the parameters: short name -> array or None. none by default """
        return {}

    def load_buffers(self, mapping):
        """ set every buffer from mapping (short name -> array); buffers missing from mapping become None """
        unknown = sorted(set(mapping) - set(self.buffers()))
        if unknown:
            raise ValueError('layer {}: unknown buffer(s) {}'.format(self.name, ', '.join(repr(n) for n in unknown)))

        for short_name in self.buffers():
            setattr(self, short_name, mapping.get(short_name))

    @abstractmethod
    def forward(self, inputs, training = False):
        raise NotImplementedError

    def backward(self, grad):
        raise NotImplementedError('layer {} ({}) has no hand-written backward pass: choose the auto differentiation mode '
                                  '(ZTLEARN_DIFF=auto or backend.set_differentiation("auto")) to train it'.format(self.name, type(self).__name__))
