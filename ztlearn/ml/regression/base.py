# -*- coding: utf-8 -*-

from ztlearn import backend as B
from ztlearn.parameter import Parameter
from ztlearn.utils import LogIfBusy
from ztlearn.utils import computebar
from ztlearn.initializers import InitializeWeights as init
from ztlearn.objectives import ObjectiveFunction as objective
from ztlearn.optimizers import OptimizationFunction as optimize
from ztlearn.regularizers import RegularizationFunction as regularize


class Regression(object):

    def __init__(self,
                       epochs,
                       loss           = 'mean_squared_error',
                       init_method    = 'he_uniform',
                       optimizer      = {},
                       penalty        = 'ridge',
                       penalty_weight = 0.5,
                       l1_ratio       = 0.5):

        self.epochs         = epochs
        self.loss           = objective(loss)
        self.init_method    = init(init_method)
        self.optimizer      = optimize.resolve(optimizer)
        self.regularization = regularize(penalty, penalty_weight, l1_ratio = l1_ratio)

    @LogIfBusy
    def fit(self, inputs, targets, verbose = False):
        fit_stats    = {"train_loss": [], "train_acc": [], "valid_loss": [], "valid_acc": []}
        inputs       = B.asarray(inputs,  dtype = B.floatx())
        targets      = B.asarray(targets, dtype = B.floatx())
        inputs       = B.column_stack((B.ones((inputs.shape[0],)), inputs))
        self.weights = Parameter(self.init_method.initialize_weights((inputs.shape[1], )), 'regression/weights')
        self.optimizer.parameter_states = {} # fresh optimizer state for fresh weights

        for i in range(self.epochs):
            predictions = inputs @ self.weights.value
            mse         = B.sum(B.asarray(
                             [
                                self.loss.forward(
                                     B.expand_dims(predictions, axis = 1),
                                     B.expand_dims(targets, axis = 1)
                                ),
                                self.regularization.regulate(self.weights.value)
                             ]
                          ))
            acc         = self.loss.accuracy(predictions, targets)

            fit_stats["train_loss"].append(B.mean(mse))
            fit_stats["train_acc"].append(B.mean(acc))

            # objective gradient carries the 1 / N of the mean loss
            cost_gradient     = self.loss.backward(B.expand_dims(predictions, axis = 1), B.expand_dims(targets, axis = 1))[:, 0]
            self.weights.grad = cost_gradient @ inputs + self.regularization.derivative(self.weights.value)
            self.optimizer.step([self.weights], i)

            if verbose:
                print('TRAINING: Epoch-{} loss: {:2.4f} acc: {:2.4f}'.format(i+1, mse, acc))
            else:
                computebar(self.epochs, i)

        return fit_stats

    def predict(self, inputs):
        inputs = B.asarray(inputs, dtype = B.floatx())
        inputs = B.column_stack((B.ones((inputs.shape[0],)), inputs))

        return inputs @ self.weights.value
