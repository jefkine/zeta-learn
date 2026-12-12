# -*- coding: utf-8 -*-

import numpy as np

from ..base import Layer
from ztlearn.activations import ActivationFunction as activate


class GRU(Layer):

    """
    **Gated Recurrent Unit**

    With z_t = [x_t, h_(t-1)]:
        u_t = gate(z_t W_update + b_update),  r_t = gate(z_t W_reset + b_reset)
        c_t = activation([x_t, r_t * h_(t-1)] W_cell + b_cell)
        h_t = (1 - u_t) * h_(t-1) + u_t * c_t,  out_t = h_t W_final + b_final
    The hidden state starts at zero and is carried between time steps; the backward pass is
    full backpropagation through time.

    References:
        [1] Learning Phrase Representations using RNN Encoder-Decoder for Statistical Machine Translation
            * [https://arxiv.org/abs/1406.1078]
        [2] Empirical Evaluation of Gated Recurrent Neural Networks on Sequence Modeling
            * [https://arxiv.org/abs/1412.3555]
    """

    def __init__(self, h_units, activation = None, input_shape = None, gate_activation = 'sigmoid'):
        self.h_units         = h_units # number of hidden states
        self.activation      = activation # tanh is used inside the layer when None; a name also appends that Activation layer
        self.input_shape     = input_shape
        self.gate_activation = gate_activation

        self.init_method = None

    @property
    def weight_initializer(self):
        return self.init_method

    @weight_initializer.setter
    def weight_initializer(self, init_method):
        self.init_method = init_method

    @property
    def layer_activation(self):
        return self.activation

    @layer_activation.setter
    def layer_activation(self, activation):
        self.activation = activation

    @property
    def output_shape(self):
        return self.input_shape

    def create_parameters(self):
        _, input_dim = self.input_shape
        z_dim        = self.h_units + input_dim # concatenate (input_dim, h_units) vector

        # gate weights
        self.add_parameter('W_update', self.initial_weights((z_dim, self.h_units)))
        self.add_parameter('W_reset',  self.initial_weights((z_dim, self.h_units)))
        self.add_parameter('W_cell',   self.initial_weights((z_dim, self.h_units)))

        # final output to nodes weights (input_dim is the vocab size and also the ouput size)
        self.add_parameter('W_final',  self.initial_weights((self.h_units, input_dim)))

        # gate hidden bias
        self.add_parameter('b_update', np.zeros((self.h_units,)))
        self.add_parameter('b_reset',  np.zeros((self.h_units,)))
        self.add_parameter('b_cell',   np.zeros((self.h_units,)))

        # final output to nodes bias
        self.add_parameter('b_final',  np.zeros((input_dim,)))

    def forward(self, inputs, training = False):
        self.inputs = inputs
        batch_size, time_steps, input_dim = inputs.shape

        gate = activate(self.gate_activation)
        act  = activate(self.activation or 'tanh')

        self.update_in = np.zeros((batch_size, time_steps, self.h_units))
        self.reset_in  = np.zeros((batch_size, time_steps, self.h_units))
        self.cell_in   = np.zeros((batch_size, time_steps, self.h_units))

        self.update = np.zeros((batch_size, time_steps, self.h_units))
        self.reset  = np.zeros((batch_size, time_steps, self.h_units))
        self.cell   = np.zeros((batch_size, time_steps, self.h_units))
        self.states = np.zeros((batch_size, time_steps + 1, self.h_units)) # states[:, t + 1] is h_t, states[:, 0] is the zero initial state
        self.final  = np.zeros((batch_size, time_steps, input_dim))

        self.z       = np.zeros((batch_size, time_steps, input_dim + self.h_units))
        self.z_tilde = np.zeros_like(self.z)

        for t in range(time_steps):
            h_prev = self.states[:, t]

            self.z[:, t]         = np.concatenate((inputs[:, t], h_prev), axis = 1)
            self.update_in[:, t] = self.z[:, t] @ self.W_update.value + self.b_update.value
            self.reset_in[:, t]  = self.z[:, t] @ self.W_reset.value + self.b_reset.value
            self.update[:, t]    = gate.forward(self.update_in[:, t])
            self.reset[:, t]     = gate.forward(self.reset_in[:, t])
            self.z_tilde[:, t]   = np.concatenate((inputs[:, t], self.reset[:, t] * h_prev), axis = 1)
            self.cell_in[:, t]   = self.z_tilde[:, t] @ self.W_cell.value + self.b_cell.value
            self.cell[:, t]      = act.forward(self.cell_in[:, t])
            self.states[:, t + 1] = (1. - self.update[:, t]) * h_prev + self.update[:, t] * self.cell[:, t]

            self.final[:, t] = self.states[:, t + 1] @ self.W_final.value + self.b_final.value # logits

        return self.final

    def backward(self, grad):
        _, time_steps, input_dim = grad.shape
        next_grad = np.zeros(self.inputs.shape)

        gate = activate(self.gate_activation)
        act  = activate(self.activation or 'tanh')

        if self.trainable:
            dW_update = np.zeros_like(self.W_update.value)
            dW_reset  = np.zeros_like(self.W_reset.value)
            dW_cell   = np.zeros_like(self.W_cell.value)
            dW_final  = np.zeros_like(self.W_final.value)

            db_update = np.zeros_like(self.b_update.value)
            db_reset  = np.zeros_like(self.b_reset.value)
            db_cell   = np.zeros_like(self.b_cell.value)
            db_final  = np.zeros_like(self.b_final.value)

        dstates_next = np.zeros_like(self.states[:, 0])

        for t in np.arange(time_steps)[::-1]: # reversed
            h_prev = self.states[:, t]

            dstates = grad[:, t] @ self.W_final.value.T + dstates_next

            # h_t = (1 - u) * h_prev + u * c
            dcell    = self.update[:, t] * dstates
            dupdate  = (self.cell[:, t] - h_prev) * dstates
            dh_prev  = (1. - self.update[:, t]) * dstates

            dcell_in = act.backward(self.cell_in[:, t], dcell)
            dz_tilde = dcell_in @ self.W_cell.value.T

            next_grad[:, t] += dz_tilde[:, :input_dim]
            dreset_h         = dz_tilde[:, input_dim:] # gradient of (r * h_prev)
            dh_prev         += self.reset[:, t] * dreset_h
            dreset           = h_prev * dreset_h

            dreset_in  = gate.backward(self.reset_in[:, t], dreset)
            dupdate_in = gate.backward(self.update_in[:, t], dupdate)

            dz = dreset_in @ self.W_reset.value.T + dupdate_in @ self.W_update.value.T

            next_grad[:, t] += dz[:, :input_dim]
            dh_prev         += dz[:, input_dim:]

            if self.trainable:
                dW_final  += self.states[:, t + 1].T @ grad[:, t]
                db_final  += np.sum(grad[:, t], axis = 0)

                dW_cell   += self.z_tilde[:, t].T @ dcell_in
                db_cell   += np.sum(dcell_in, axis = 0)

                dW_reset  += self.z[:, t].T @ dreset_in
                db_reset  += np.sum(dreset_in, axis = 0)

                dW_update += self.z[:, t].T @ dupdate_in
                db_update += np.sum(dupdate_in, axis = 0)

            dstates_next = dh_prev

        if self.trainable:
            self.W_update.grad = dW_update
            self.W_reset.grad  = dW_reset
            self.W_cell.grad   = dW_cell
            self.W_final.grad  = dW_final

            self.b_update.grad = db_update
            self.b_reset.grad  = db_reset
            self.b_cell.grad   = db_cell
            self.b_final.grad  = db_final

        return next_grad
