# -*- coding: utf-8 -*-

from ztlearn import backend as B
from ztlearn import autodiff


class TapeEngine:
    """ gradients from ztlearn's reverse-mode tape, which records the forward pass of the model and the objective """

    def gradients(self, model, objective, batch_data, batch_label):
        parameters = model.parameters()
        with autodiff.record(parameters):
            predictions = model.forward(batch_data, training = True)
            losses      = B.mean(objective.forward(predictions, batch_label))

        try:
            if isinstance(losses, autodiff.Variable):
                loss = float(losses.value)
                acc  = float(objective.accuracy(predictions.value, batch_label))
                autodiff.backward(losses, parameters)
            else:
                # no trainable parameter reached the loss: every gradient is zero
                loss = float(losses)
                acc  = float(objective.accuracy(predictions, batch_label))
                for parameter in parameters:
                    if parameter.trainable:
                        parameter.grad = B.zeros_like(parameter.value)
        finally:
            del predictions, losses

        return loss, acc

    def release(self, model):
        """ replace the Variables that the layers kept from the forward pass (backward caches) by their plain arrays """

        for top_layer in model.layers:
            for layer in top_layer.iter_layers(): # the sublayers keep traced values too
                for name, value in list(vars(layer).items()):
                    plain = self.plain_state(value)
                    if plain is not value:
                        setattr(layer, name, plain)

    @staticmethod
    def plain_state(value):
        """ value with every Variable inside it (also in lists, tuples and dicts) replaced by its plain array """

        if isinstance(value, autodiff.Variable):
            return value.value
        if isinstance(value, (list, tuple)):
            return type(value)(TapeEngine.plain_state(item) for item in value)
        if isinstance(value, dict):
            return {key: TapeEngine.plain_state(item) for key, item in value.items()}
        return value
