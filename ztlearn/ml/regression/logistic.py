# -*- coding: utf-8 -*-

from ztlearn import backend as B
from ztlearn.parameter import Parameter
from ztlearn.utils import LogIfBusy
from ztlearn.utils import computebar
from ztlearn.initializers import InitializeWeights as init
from ztlearn.objectives import ObjectiveFunction as objective
from ztlearn.optimizers import OptimizationFunction as optimize
from ztlearn.activations import ActivationFunction as activation
from ztlearn.regularizers import RegularizationFunction as regularize


class LogisticRegression:

    def __init__(self,
                       epochs,
                       loss           = 'binary_crossentropy',
                       init_method    = 'he_normal',
                       optimizer      = {},
                       penalty        = 'lasso',
                       penalty_weight = 0,
                       l1_ratio       = 0.5):

        self.epochs         = epochs
        self.loss           = objective(loss)
        self.init_method    = init(init_method)
        self.optimizer      = optimize.resolve(optimizer)
        self.activate       = activation('sigmoid')
        self.regularization = regularize(penalty, penalty_weight, l1_ratio = l1_ratio)

    @LogIfBusy
    def fit(self, inputs, targets, verbose = False):
        fit_stats    = {"train_loss": [], "train_acc": [], "valid_loss": [], "valid_acc": []}
        inputs       = B.asarray(inputs,  dtype = B.floatx())
        targets      = B.asarray(targets, dtype = B.floatx())
        self.weights = Parameter(self.init_method.initialize_weights((inputs.shape[1], )), 'logistic_regression/weights')

        self.optimizer.parameter_states = {} # fresh optimizer state for fresh weights

        for i in range(self.epochs):
            predictions = self.activate.forward(inputs @ self.weights.value)
            cost        = B.sum(B.asarray(
                             [
                                self.loss.forward(
                                     B.expand_dims(predictions, axis = 1),
                                     B.expand_dims(targets, axis = 1)
                                ),
                                self.regularization.regulate(self.weights.value)
                             ]
                          ))
            acc         = self.loss.accuracy(predictions, targets)

            fit_stats["train_loss"].append(B.mean(cost))
            fit_stats["train_acc"].append(B.mean(acc))

            # objective gradient carries the 1 / N of the mean loss; the sigmoid maps it back to the logits
            cost_gradient     = self.loss.backward(B.expand_dims(predictions, axis = 1), B.expand_dims(targets, axis = 1))[:, 0]
            logit_gradient    = self.activate.backward(inputs @ self.weights.value, cost_gradient)
            self.weights.grad = B.transpose(inputs) @ logit_gradient + self.regularization.derivative(self.weights.value)
            self.optimizer.step([self.weights], i)

            if verbose:
                print('TRAINING: Epoch-{} loss: {:.2f} acc: {:.2f}'.format(i+1, cost, acc))
            else:
                computebar(self.epochs, i)

        return fit_stats

    @LogIfBusy
    def fit_NR(self, inputs, targets, verbose = False):
        ''' Newton-Raphson Method '''
        fit_stats = {"train_loss": [], "train_acc": [], "valid_loss": [], "valid_acc": []}
        inputs    = B.asarray(inputs,  dtype = B.floatx())
        targets   = B.asarray(targets, dtype = B.floatx())
        self.weights = Parameter(self.init_method.initialize_weights((inputs.shape[1], )), 'logistic_regression/weights')

        for i in range(self.epochs):
            predictions = self.activate.forward(inputs @ self.weights.value)
            cost        = B.sum(B.asarray(
                            [
                                self.loss.forward(
                                     B.expand_dims(predictions, axis = 1),
                                     B.expand_dims(targets, axis = 1)
                                ),
                                self.regularization.regulate(self.weights.value)
                            ]
                          ))
            acc         = self.loss.accuracy(predictions, targets)

            fit_stats["train_loss"].append(B.mean(cost))
            fit_stats["train_acc"].append(B.mean(acc))

            logits        = inputs @ self.weights.value
            diag_grad     = B.diag(self.activate.backward(logits, B.ones_like(logits)))
            self.weights.value = self.weights.value + B.linalg_pinv(B.transpose(inputs) @ diag_grad @ inputs +
                            self.regularization.derivative(self.weights.value)) @ (B.transpose(inputs) @ diag_grad) @ (targets - predictions)

            if verbose:
                print('TRAINING: Epoch-{} loss: {:2.4f} acc: {:2.4f}'.format(i+1, cost, acc))
            else:
                computebar(self.epochs, i)

        return fit_stats

    def predict(self, inputs):
        inputs = B.asarray(inputs, dtype = B.floatx())

        return B.round(self.activate.forward(inputs @ self.weights.value))
