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

    A layer can own other layers, its sublayers. A composite layer registers them with
    ``build_sublayer`` from its ``create_parameters``; the sublayer is named
    ``<layer.name>/<short_name>``, so its parameters are named ``<layer.name>/<short_name>/<parameter>``.
    ``parameters()`` returns the layer's own parameters followed by those of its sublayers.

    The class level defaults let a subclass constructor leave out ``super().__init__()``.
    """

    _name        = None
    _trainable   = True
    _parameters  = None
    _input_shape = None
    _sublayers   = None  # a list per instance, created when the first sublayer is registered
    _owner       = None  # the layer that registered this layer as a sublayer
    _sublayer_initializer = None # initializer name handed down to the sublayers (set by Sequential.add)

    # True on a layer whose forward takes the pair [x, context] and whose backward returns [grad_x, grad_context]
    takes_context = False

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
        for parameter in self._parameters or []:
            parameter.trainable = is_trainable
        for sublayer in self.sublayers():
            sublayer.trainable = is_trainable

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
        """
        Store the per-sample input shape and create the layer's parameters. Sublayers of an
        earlier build are forgotten first; when create_parameters fails nothing stays registered.
        """

        self.input_shape = self.resolve_input_shape(input_shape)
        self._parameters = []
        self._forget_sublayers()
        try:
            self.create_parameters()
        except Exception:
            self._parameters = []
            self._forget_sublayers()
            raise

    def _forget_sublayers(self):
        for sublayer in self.sublayers():
            sublayer._owner = None
        self._sublayers = []

    def sublayers(self):
        """ the direct sublayers in registration order ([] for a leaf layer) """

        return list(self._sublayers) if self._sublayers is not None else []

    def iter_layers(self):
        """ the layer itself, then every descendant: depth first, parents before children, siblings in registration order """

        layers = [self]
        for sublayer in self.sublayers():
            layers.extend(sublayer.iter_layers())

        return layers

    def build_sublayer(self, short_name, layer, input_shape):
        """
        Name, build and register a sublayer. Call it from create_parameters. The sublayer is named
        '<self.name>/<short_name>' (the name is read now), gets the model's initializer when it has a
        weight_initializer, is built for input_shape, and is returned. The parent calls the sublayer's
        forward (and backward) itself. A layer with an activation argument is refused: put it in a Stack.
        """

        activation_name = getattr(layer, 'layer_activation', None)
        if activation_name is not None:
            raise ValueError('layer {}: sublayer {!r} has the activation {!r}; build_sublayer does not add the Activation layer, '
                             'wrap the layer in a Stack'.format(self.name, short_name, activation_name))

        return self._register_sublayer(short_name, layer, input_shape)

    def _register_sublayer(self, short_name, layer, input_shape):
        if not isinstance(short_name, str) or short_name == '' or '/' in short_name or short_name.startswith('__'):
            raise ValueError('layer {}: invalid sublayer name {!r}: it must be non-empty, without "/" and not start with "__"'.format(self.name, short_name))
        if any(sublayer.name == '{}/{}'.format(self.name, short_name) for sublayer in self.sublayers()):
            raise ValueError('layer {}: the sublayer name {!r} is already used by a sibling'.format(self.name, short_name))
        if layer._owner is not None:
            raise ValueError('layer {}: cannot register {!r} as {!r}: it is already a sublayer of {}'.format(
                              self.name, type(layer).__name__, short_name, layer._owner.name))

        layer.name = '{}/{}'.format(self.name, short_name)
        layer._sublayer_initializer = self._sublayer_initializer
        if self._sublayer_initializer is not None and hasattr(layer, 'weight_initializer'):
            layer.weight_initializer = self._sublayer_initializer

        layer.build(input_shape)
        layer._owner = self
        if self._sublayers is None:
            self._sublayers = []
        self._sublayers.append(layer)

        return layer

    def parameters(self):
        """ the layer's own parameters in creation order, then those of each sublayer in registration order """

        parameters = list(self._parameters) if self._parameters is not None else []
        for sublayer in self.sublayers():
            parameters.extend(sublayer.parameters())

        return parameters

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
