# -*- coding: utf-8 -*-

import torch


class TorchEngine:
    """ gradients from torch.autograd, which records the forward pass of the model and the objective """

    def gradients(self, model, objective, batch_data, batch_label):
        trainable = [parameter for parameter in model.parameters() if parameter.trainable]
        values    = [parameter.value for parameter in trainable]

        try:
            # each trainable parameter reads as a leaf that shares storage with its value and requires grad
            leaves = [value.detach().requires_grad_(True) for value in values]
            for parameter, leaf in zip(trainable, leaves):
                parameter.value = leaf

            with torch.enable_grad():
                predictions = model.forward(batch_data, training = True)
                losses      = torch.mean(objective.forward(predictions, batch_label))

                loss = float(losses.detach())
                acc  = float(objective.accuracy(predictions.detach(), batch_label))

                if losses.requires_grad:
                    grads = torch.autograd.grad(losses, leaves, allow_unused = True)
                else:
                    grads = [None] * len(leaves)
        finally:
            for parameter, value in zip(trainable, values):
                parameter.value = value
            self.release(model)

        for parameter, value, grad in zip(trainable, values, grads):
            parameter.grad = torch.zeros_like(value) if grad is None else grad.detach().to(value.dtype).clone()

        return loss, acc

    def release(self, model):
        """ replace every tensor that a layer kept from the forward pass and that holds a graph by a plain detached tensor """

        for top_layer in model.layers:
            for layer in top_layer.iter_layers(): # the sublayers keep traced values too
                for name, value in list(vars(layer).items()):
                    plain = self.plain_state(value)
                    if plain is not value:
                        setattr(layer, name, plain)

    @staticmethod
    def plain_state(value):
        """ value with every tensor inside it (also in lists, tuples and dicts) that requires grad or has a grad_fn detached """

        if isinstance(value, torch.Tensor):
            return value.detach() if (value.requires_grad or value.grad_fn is not None) else value
        if isinstance(value, (list, tuple)):
            items = [TorchEngine.plain_state(item) for item in value]
            return value if all(new is old for new, old in zip(items, value)) else type(value)(items)
        if isinstance(value, dict):
            items = {key: TorchEngine.plain_state(item) for key, item in value.items()}
            return value if all(items[key] is old for key, old in value.items()) else items
        return value
