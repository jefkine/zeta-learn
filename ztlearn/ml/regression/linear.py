# -*- coding: utf-8 -*-

from ztlearn import backend as B

from .base import Regression
from ztlearn.parameter import Parameter
from ztlearn.utils import LogIfBusy


class LinearRegression(Regression):

    def __init__(self,
                       epochs         = 100,
                       loss           = 'mean_squared_error',
                       init_method    = 'random_normal',
                       optimizer      = {},
                       penalty        = 'ridge',
                       penalty_weight = 0.5,
                       l1_ratio       = 0.5):

        super(LinearRegression, self).__init__(epochs         = epochs,
                                               loss           = loss,
                                               init_method    = init_method,
                                               optimizer      = optimizer,
                                               penalty        = penalty,
                                               penalty_weight = penalty_weight,
                                               l1_ratio       = l1_ratio)

    def fit(self, inputs, targets, verbose =  False):
        fit_stats = super(LinearRegression, self).fit(inputs, targets, verbose)

        return fit_stats

    @LogIfBusy
    def fit_OLS(self, inputs, targets, verbose = True):
        fit_stats    = {"train_loss": [], "train_acc": [], "valid_loss": [], "valid_acc": []}
        inputs       = B.asarray(inputs,  dtype = B.floatx())
        targets      = B.asarray(targets, dtype = B.floatx())
        inputs       = B.column_stack((B.ones((inputs.shape[0],)), inputs))
        self.weights = Parameter(B.linalg_inv(B.transpose(inputs) @ inputs) @ B.transpose(inputs) @ targets, 'regression/weights')

        return fit_stats
