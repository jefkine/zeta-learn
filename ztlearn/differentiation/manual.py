# -*- coding: utf-8 -*-

from ztlearn import backend as B


class ManualEngine:
    """ gradients from the hand-written backward passes of the layers and of the objective """

    def gradients(self, model, objective, batch_data, batch_label):
        predictions = model.forward(batch_data, training = True)

        loss = float(B.mean(objective.forward(predictions, batch_label)))
        acc  = float(objective.accuracy(predictions, batch_label))

        model.backward(objective.backward(predictions, batch_label))

        return loss, acc

    def release(self, model):
        """ nothing to release: this engine keeps no traced values """
        return None
