# -*- coding: utf-8 -*-

from ztlearn import backend as B
from ztlearn.parameter import Parameter
from ztlearn.utils import LogIfBusy
from ztlearn.utils import computebar
from ztlearn.initializers import InitializeWeights as init
from ztlearn.objectives import ObjectiveFunction as objective
from ztlearn.activations import ActivationFunction as activate
from ztlearn.optimizers import OptimizationFunction as optimize
from ztlearn.regularizers import RegularizationFunction as regularize


class Perceptron:

    def __init__(self,
                       epochs,
                       activation     = 'sigmoid',
                       loss           = 'categorical_crossentropy',
                       init_method    = 'he_normal',
                       optimizer      = {},
                       penalty        = 'lasso',
                       penalty_weight = 0,
                       l1_ratio       = 0.5):

        self.epochs         = epochs
        self.activate       = activate(activation)
        self.loss           = objective(loss)
        self.init_method    = init(init_method)
        self.optimizer      = optimize.resolve(optimizer)
        self.regularization = regularize(penalty, penalty_weight, l1_ratio = l1_ratio)

    @LogIfBusy
    def fit(self, inputs, targets, verbose = False):
        fit_stats = {"train_loss": [], "train_acc": [], "valid_loss": [], "valid_acc": []}
        inputs    = B.asarray(inputs,  dtype = B.floatx())
        targets   = B.asarray(targets, dtype = B.floatx())

        self.weights = Parameter(self.init_method.initialize_weights((inputs.shape[1], targets.shape[1])), 'perceptron/weights')
        self.bias    = Parameter(B.zeros((1, targets.shape[1])), 'perceptron/bias')
        self.optimizer.parameter_states = {} # fresh optimizer state for fresh parameters

        for i in range(self.epochs):
            linear_predictions = inputs @ self.weights.value + self.bias.value
            predictions        = self.activate.forward(linear_predictions)

            loss = self.loss.forward(predictions, targets) + self.regularization.regulate(self.weights.value)
            acc  = self.loss.accuracy(predictions, targets)

            fit_stats["train_loss"].append(B.mean(loss))
            fit_stats["train_acc"].append(B.mean(acc))

            # objective gradient carries the 1 / N of the mean loss
            grad = self.activate.backward(linear_predictions, self.loss.backward(predictions, targets))

            self.weights.grad = B.transpose(inputs) @ grad + self.regularization.derivative(self.weights.value)
            self.bias.grad    = B.sum(grad, axis = 0, keepdims = True) + self.regularization.derivative(self.bias.value)

            self.optimizer.step([self.weights, self.bias], i)

            if verbose:
                print('TRAINING: Epoch-{} loss: {:2.4f} acc: {:2.4f}'.format(i+1, loss, acc))
            else:
                computebar(self.epochs, i)

        return fit_stats

    def predict(self, inputs):
        inputs = B.asarray(inputs, dtype = B.floatx())
        return inputs @ self.weights.value + self.bias.value

    @property
    def model_weights(self):
        return self.weights.value
