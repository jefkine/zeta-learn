# -*- coding: utf-8 -*-

import os

from .trainer import Trainer
from ztlearn import backend as B
from ztlearn.objectives import ObjectiveFunction
from ztlearn.optimizers import OptimizationFunction
from ztlearn.utils import print_pad
from ztlearn.utils import custom_tuple
from ztlearn.dl.layers import Activation


class Sequential(Trainer):

    """
    **Sequential**

    A model built layer by layer with ``add``: the output of each layer is the input of the next, and one optimizer trains
    all the parameters.

    ``context`` (``None`` by default) turns the model into a two-input model, as in the decoder column of the transformer
    figure (Vaswani et al., 2017, https://arxiv.org/abs/1706.03762). It is another ``Sequential`` without a context (the encoder), whose
    output the layers with ``takes_context = True`` (``CrossAttention``, ``DecoderBlock``, ``AddNorm`` around them) read. With a context:

    * ``add`` builds a ``takes_context`` layer for the pair of shapes ``[previous output shape, context output shape]``, the
      shape of the last layer of the context model at that moment (``ValueError`` when the context model has no layer, or when
      the layer would be the first of the model); the other layers are built as without a context;
    * ``forward([x, context], training = False)`` takes the pair: each ``takes_context`` layer gets ``[h, context]``, the other layers ``h``;
    * ``backward(grad)`` returns ``[grad_x, grad_context]``, with ``grad_context`` the sum of the context gradients of the
      ``takes_context`` layers (``None`` when there is none);
    * ``parameters()``, ``trainable``, ``all_layers()``, ``save_weights`` and ``load_weights`` cover the layers of this model only.

    A context model is not trained on its own with ``fit``: ``Seq2Seq`` joins it to its context model. Without a context (the default) nothing changes, and a
    ``takes_context`` layer is refused by its own ``build``. The model keeps ``context`` and no array of a pass.
    """

    def __init__(self, init_method = 'he_normal', model_name = 'ztlearn_model', layer_prefix = '', context = None):
        if context is not None and not isinstance(context, Sequential):
            raise ValueError('context must be None or a Sequential, got {!r}'.format(context))

        self.context      = context
        self.layers       = []
        self.layer_num    = 0
        self.model_name   = model_name
        self.init_method  = init_method
        self.layer_prefix = layer_prefix

        self.is_trainable = True

    @property
    def trainable(self):
        return self.is_trainable

    @trainable.setter
    def trainable(self, is_trainable):
        self.is_trainable = is_trainable
        for layer in self.layers:
            layer.trainable = self.is_trainable # also sets the flag on each of the layer's parameters

    def parameters(self):
        return [parameter for layer in self.layers for parameter in layer.parameters()]

    def all_layers(self):
        """ every layer of the model, the sublayers included: the iter_layers of each top-level layer, in order """

        return [nested for layer in self.layers for nested in layer.iter_layers()]

    @property
    def added_layers(self):
        return self.layers

    def __iter__(self):
        return self

    def __next__(self):
        try:
            collection = self.layers[self.layer_num]
        except IndexError:
            raise StopIteration
        self.layer_num += 1

        return collection

    def __str__(self):
        layer_names, layer_params, layer_output = ['LAYER TYPE'], ['PARAMS'], ['OUTPUT SHAPE']

        for _, layer in enumerate(self.layers):
            layer_names.append(layer.layer_name)
            layer_output.append(custom_tuple(layer.output_shape))
            layer_params.append("{:,}".format(sum(int(B.size(parameter.value)) for parameter in layer.parameters())))

        max_name   = len(max(layer_names,  key = len))
        max_params = len(max(layer_params, key = len))
        max_output = len(max(layer_output, key = len))

        liner  = [max_name, max_params, max_output]
        lining = ""
        for col_size in liner:
            lining += "+" + ("-" * (col_size + 2))
        lining += "+"

        total_params  = 0
        model_layers  = print_pad(1)+ " " + self.model_name.upper() + print_pad(1)
        model_layers += print_pad(1)+ " Input Shape: " + str(self.layers[0].input_shape) + print_pad(1)
        for i, layer in enumerate(layer_names, start = 0): # loop through layer_names (has same size as self.layers + column names)
            if i < 2:
                model_layers += lining + print_pad(1)
            model_layers += "¦ {:<{max_name}} ¦ {:>{max_params}} ¦ {:>{max_output}} ¦ ".format(layer_names[i],
                                                                                               layer_params[i],
                                                                                               layer_output[i],
                                                                                               max_name   = max_name,
                                                                                               max_params = max_params,
                                                                                               max_output = max_output)
            model_layers += print_pad(1)

            if i > 0:
                total_params += int(layer_params[i].replace(',', ''))

        model_layers += lining + print_pad(1)
        model_layers += print_pad(1) + " TOTAL PARAMETERS: " + "{:,}".format(total_params) + print_pad(1)

        return model_layers

    def summary(self, model_name = 'ztlearn_model'):
        self.model_name = model_name
        print(self.__str__())

    def add(self, layer):
        same_class = sum(1 for added in self.layers if type(added).__name__ == type(layer).__name__)
        layer.name = '{}{}_{}'.format(self.layer_prefix, type(layer).__name__.lower(), same_class + 1)

        if hasattr(layer, 'weight_initializer'):
            layer.weight_initializer = self.init_method

        layer._sublayer_initializer = self.init_method # reaches the sublayers of a composite layer

        # the first layer builds from its own input_shape, the others from the previous output
        previous = self.layers[-1].output_shape if self.layers else None
        if self.context is not None and layer.takes_context:
            previous = self.context_shapes(layer, previous)

        layer.build(previous)
        self.layers.append(layer)

        if hasattr(layer, 'layer_activation') and layer.layer_activation is not None:
            self.add(Activation(layer.layer_activation))

    def context_shapes(self, layer, previous):
        """ the pair [previous output shape, output shape of the context model] a takes_context layer is built for """

        if previous is None:
            raise ValueError('{}: a layer that takes a context cannot be the first layer of a model, it needs a previous layer'.format(type(layer).__name__))

        if not self.context.layers:
            raise ValueError('{}: the context model has no layer yet, add the layers of the context model first'.format(type(layer).__name__))

        return [previous, self.context.layers[-1].output_shape]

    def compile(self, loss = 'categorical_crossentropy', optimizer = {}):
        names      = [parameter.name for parameter in self.parameters()]
        duplicates = sorted({name for name in names if names.count(name) > 1})
        if duplicates:
            raise ValueError('compile: parameter names must be unique, duplicated: {}. Give the sub-models different layer_prefix values.'.format(', '.join(duplicates)))

        resolved = OptimizationFunction.resolve(optimizer)
        if resolved.owner is not None and resolved.owner is not self:
            raise ValueError('compile: this {} instance is already the optimizer of another model; pass a name or a register_opt dict to give each model its own'.format(type(resolved).__name__))

        objective_func = ObjectiveFunction(loss)

        self.loss      = loss
        self.objective = objective_func
        self.optimizer = resolved
        resolved.owner = self

    def forward(self, inputs, training = False):
        if self.context is not None:
            return self.forward_with_context(inputs, training)

        layer_output = inputs
        for layer in self.layers:
            layer_output = layer.forward(layer_output, training)
        return layer_output

    def forward_with_context(self, inputs, training):
        """ forward of a model with a context: inputs is the pair [x, context]; a takes_context layer gets [h, context] """

        if not isinstance(inputs, (list, tuple)) or len(inputs) != 2:
            raise ValueError('inputs must be the pair [x, context] for a model with a context, got {}'.format(type(inputs).__name__))

        layer_output, context = inputs
        for layer in self.layers:
            layer_output = layer.forward([layer_output, context], training) if layer.takes_context else layer.forward(layer_output, training)
        return layer_output

    def foward_pass(self, inputs, train_mode = False):
        return self.forward(inputs, train_mode)

    def backward(self, grad):
        if self.context is not None:
            return self.backward_with_context(grad)

        for layer in reversed(self.layers):
            grad = layer.backward(grad)
        return grad

    def backward_with_context(self, grad):
        """ backward of a model with a context: [grad_x, grad_context], the context gradients of the takes_context layers summed (None without one) """

        grad_context = None
        for layer in reversed(self.layers):
            if layer.takes_context:
                grad, grad_layer = layer.backward(grad)
                grad_context     = grad_layer if grad_context is None else grad_context + grad_layer
            else:
                grad = layer.backward(grad)
        return [grad, grad_context]


    # ------------------------------------------------------------------ save and load

    _FORMAT_KEY     = '__ztlearn__/format'
    _FORMAT_VERSION = 1
    _OPT_CLASS_KEY  = '__optimizer__/class'
    _OPT_PREFIX     = '__optimizer__/'

    def buffer_arrays(self):
        """ layer buffers that are set, keyed '<layer.name>/<buffer name>' """

        return {'{}/{}'.format(layer.name, short_name): array
                for layer in self.all_layers() for short_name, array in layer.buffers().items() if array is not None}

    def save_weights(self, path, optimizer = False):
        """
        Write every parameter value and every set layer buffer to one .npz file ('.npz' is appended
        when the path lacks it) and return the path written. With optimizer = True the optimizer's
        state is written too (the model must be compiled). The model is not changed.
        """

        if optimizer:
            self.require_compiled('save_weights(optimizer = True)')

        parameters = self.parameters()
        if not self.layers or not parameters:
            raise ValueError('save_weights: the model has no parameters to save')

        names      = [parameter.name for parameter in parameters]
        duplicates = sorted({name for name in names if names.count(name) > 1})
        if duplicates:
            raise ValueError('save_weights: parameter names must be unique, duplicated: {}'.format(', '.join(duplicates)))

        arrays = {self._FORMAT_KEY: B.asarray(self._FORMAT_VERSION, dtype = 'int64')}
        for parameter in parameters:
            arrays[parameter.name] = parameter.value
        arrays.update(self.buffer_arrays())

        for key in arrays:
            if key != self._FORMAT_KEY and key.startswith('__'):
                raise ValueError('save_weights: the name {!r} starts with "__", which is reserved'.format(key))

        if optimizer:
            state = self.optimizer.state_dict()
            arrays[self._OPT_CLASS_KEY] = B.asarray(state['optimizer'])
            for name, entry in state['parameters'].items():
                arrays['{}{}/t'.format(self._OPT_PREFIX, name)] = B.asarray(entry['t'], dtype = 'int64')
                for state_name, array in entry['state'].items():
                    arrays['{}{}/{}'.format(self._OPT_PREFIX, name, state_name)] = array

        path = os.fspath(path)
        if not path.endswith('.npz'):
            path = path + '.npz'

        B.save_arrays(path, arrays)

        return path

    @staticmethod
    def _is_numeric(array):
        return B.dtype(array).startswith(('float', 'int', 'uint', 'bool'))

    def _read_optimizer_state(self, path, arrays):
        """ the state dict held by a weight file, checked against the model's optimizer and parameters """

        if self._OPT_CLASS_KEY not in arrays:
            raise ValueError('load_weights: {!r} has no optimizer state (key {!r} is missing)'.format(path, self._OPT_CLASS_KEY))

        class_array = arrays[self._OPT_CLASS_KEY]
        if not B.dtype(class_array).startswith('str') or B.ndim(class_array) != 0:
            raise ValueError('load_weights: {!r}: {!r} must be a string'.format(path, self._OPT_CLASS_KEY))

        class_name = str(B.tolist(class_array))
        if class_name != self.optimizer.optimization_name:
            raise ValueError('load_weights: {!r} holds state of the optimizer {!r}, the model uses {!r}'.format(
                              path, class_name, self.optimizer.optimization_name))

        shapes  = {parameter.name: B.shape(parameter.value) for parameter in self.parameters()}
        stepped = {}
        for key, array in arrays.items():
            if not key.startswith(self._OPT_PREFIX) or key == self._OPT_CLASS_KEY:
                continue

            if not self._is_numeric(array):
                raise ValueError('load_weights: {!r}: array {!r} is not numeric'.format(path, key))

            name, _, field = key[len(self._OPT_PREFIX):].rpartition('/')
            if name not in shapes:
                raise ValueError('load_weights: {!r}: optimizer state {!r} belongs to no parameter of the model'.format(path, key))

            entry = stepped.setdefault(name, {'t': None, 'state': {}})
            if field == 't':
                if B.ndim(array) != 0 or not B.dtype(array).startswith(('int', 'uint')):
                    raise ValueError('load_weights: {!r}: step count {!r} must be an integer scalar'.format(path, key))
                entry['t'] = int(B.tolist(array))
            else:
                if B.shape(array) != shapes[name]:
                    raise ValueError('load_weights: {!r}: optimizer state {!r} has shape {} but parameter {!r} has shape {}'.format(
                                      path, key, B.shape(array), name, shapes[name]))
                entry['state'][field] = B.astype(array, B.dtype(self._parameter_named(name).value))

        for name, entry in stepped.items():
            if entry['t'] is None:
                raise ValueError('load_weights: {!r}: optimizer state of {!r} has no step count'.format(path, name))

        state = {'optimizer': class_name, 'parameters': stepped}
        self.optimizer.check_state_dict(state)

        return state

    def _parameter_named(self, name):
        return next(parameter for parameter in self.parameters() if parameter.name == name)

    def load_weights(self, path, optimizer = False):
        """
        Read a file written by save_weights into this model (same architecture). Names, shapes and
        types are all checked before anything is changed; any mismatch raises ValueError. Parameter
        values are converted to the dtype of the model's parameters. With optimizer = True the
        optimizer state of the file replaces the model's (the model must be compiled).
        """

        if optimizer:
            self.require_compiled('load_weights(optimizer = True)')

        path   = os.fspath(path)
        arrays = B.load_arrays(path)

        if self._FORMAT_KEY not in arrays:
            raise ValueError('load_weights: {!r} is not a ztlearn weight file (key {!r} is missing)'.format(path, self._FORMAT_KEY))

        marker = arrays[self._FORMAT_KEY]
        if not B.dtype(marker).startswith(('int', 'uint')) or B.size(marker) != 1 or int(B.tolist(marker)) != self._FORMAT_VERSION:
            raise ValueError('load_weights: {!r} has format {!r} ({!r}), expected {}'.format(
                              path, B.tolist(marker), self._FORMAT_KEY, self._FORMAT_VERSION))

        parameters   = self.parameters()
        model_names  = [parameter.name for parameter in parameters]
        buffer_slots = {'{}/{}'.format(layer.name, short_name): (layer, short_name, array)
                        for layer in self.all_layers() for short_name, array in layer.buffers().items()}

        weights = {key: array for key, array in arrays.items() if key != self._FORMAT_KEY and not key.startswith(self._OPT_PREFIX)}
        for key, array in weights.items():
            if key not in model_names and key not in buffer_slots:
                raise ValueError('load_weights: {!r}: {!r} is not a parameter or buffer of this model'.format(path, key))
            if not self._is_numeric(array):
                raise ValueError('load_weights: {!r}: array {!r} is not numeric'.format(path, key))

        for name in model_names:
            if name not in weights:
                raise ValueError('load_weights: {!r} has no value for parameter {!r}'.format(path, name))

        for parameter in parameters:
            if B.shape(weights[parameter.name]) != B.shape(parameter.value):
                raise ValueError('load_weights: {!r}: parameter {!r} has shape {} in the file but {} in the model'.format(
                                  path, parameter.name, B.shape(weights[parameter.name]), B.shape(parameter.value)))

        for key, (layer, short_name, current) in buffer_slots.items():
            if key in weights and current is not None and B.shape(weights[key]) != B.shape(current):
                raise ValueError('load_weights: {!r}: buffer {!r} has shape {} in the file but {} in the model'.format(
                                  path, key, B.shape(weights[key]), B.shape(current)))

        state = self._read_optimizer_state(path, arrays) if optimizer else None

        # everything is checked: change the model
        for parameter in parameters:
            parameter.value = B.astype(weights[parameter.name], B.dtype(parameter.value))

        for layer in self.all_layers():
            if not layer.buffers():
                continue

            layer_parameters = layer.parameters()
            float_type       = B.dtype(layer_parameters[0].value) if layer_parameters else B.floatx()
            mapping          = {}
            for short_name in layer.buffers():
                key = '{}/{}'.format(layer.name, short_name)
                if key in weights:
                    mapping[short_name] = B.astype(weights[key], float_type)
            layer.load_buffers(mapping)

        if state is not None:
            self.optimizer.load_state_dict(state)
