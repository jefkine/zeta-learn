# -*- coding: utf-8 -*-

from .trainer import Trainer
from ztlearn.objectives import ObjectiveFunction
from ztlearn.optimizers import OptimizationFunction
from ztlearn.utils import print_pad
from ztlearn.utils import custom_tuple
from ztlearn.dl.layers import Activation


class Sequential(Trainer):

    def __init__(self, init_method = 'he_normal', model_name = 'ztlearn_model', layer_prefix = ''):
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
            layer_params.append("{:,}".format(sum(int(parameter.value.size) for parameter in layer.parameters())))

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

        # the first layer builds from its own input_shape, the others from the previous output
        layer.build(self.layers[-1].output_shape if self.layers else None)
        self.layers.append(layer)

        if hasattr(layer, 'layer_activation') and layer.layer_activation is not None:
            self.add(Activation(layer.layer_activation))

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
        layer_output = inputs
        for layer in self.layers:
            layer_output = layer.forward(layer_output, training)
        return layer_output

    def foward_pass(self, inputs, train_mode = False):
        return self.forward(inputs, train_mode)

    def backward(self, grad):
        for layer in reversed(self.layers):
            grad = layer.backward(grad)
        return grad
