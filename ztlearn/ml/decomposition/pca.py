# -*- coding: utf-8 -*-

from ztlearn import backend as B


class PCA(object):

    def __init__(self, n_components = 2):
        self.n_components = n_components

    def fit(self, inputs):
        self.n_samples, self.n_features = B.shape(inputs)

        self.mean = B.mean(inputs, axis = 0)
        self.standardized_inputs = B.subtract(inputs, self.mean)

        self.U, self.S, self.V = B.linalg_svd(self.standardized_inputs, full_matrices = False)

        self.components          = self.V[:self.n_components]
        components_variance      = B.divide(B.square(self.S), (self.n_samples - 1))
        self.components_variance = components_variance[:self.n_components]

        return self

    def fit_transform(self, inputs):
        self.n_samples, self.n_features = B.shape(inputs)

        self.mean = B.mean(inputs, axis = 0)
        self.standardized_inputs = B.subtract(inputs, self.mean)

        U, S, V = B.linalg_svd(self.standardized_inputs, full_matrices = False)

        self.components    = V[:self.n_components]
        transformed_inputs = B.multiply(U[:, :self.n_components],
                                         S[:self.n_components])

        components_variance      = B.divide(B.square(S), (self.n_samples - 1))
        self.components_variance = components_variance[:self.n_components]

        return transformed_inputs

    @property
    def transform(self):
        transformed_inputs = B.multiply(self.U[:, :self.n_components],
                                         self.S[:self.n_components])

        return transformed_inputs

    def inverse_transform(self, transformed_inputs):
        return transformed_inputs @ self.components + self.mean
