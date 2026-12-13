# -*- coding: utf-8 -*-

from ztlearn import backend as B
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

    def activation_objects(self):
        # the gate and cell activation objects, built on first use and again only when a name changes
        names = (self.gate_activation, self.activation or 'tanh')
        if getattr(self, '_activation_names', None) != names:
            self._activation_objects = (activate(names[0]), activate(names[1]))
            self._activation_names   = names

        return self._activation_objects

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
        self.add_parameter('b_update', B.zeros((self.h_units,)))
        self.add_parameter('b_reset',  B.zeros((self.h_units,)))
        self.add_parameter('b_cell',   B.zeros((self.h_units,)))

        # final output to nodes bias
        self.add_parameter('b_final',  B.zeros((input_dim,)))

    def forward(self, inputs, training = False):
        self.inputs = inputs
        batch_size, time_steps, input_dim = inputs.shape
        h_size = self.h_units
        rows   = batch_size * time_steps

        gate, act = self.activation_objects()

        # The update and reset gates read the same z_t, so their weights are used side by side:
        # W_ur = [W_update, W_reset] and one product gives both pre-activations.
        w_ur = B.concatenate((self.W_update.value, self.W_reset.value), axis = 1)
        b_ur = B.concatenate((self.b_update.value, self.b_reset.value), axis = 0)

        # per-step results, stacked along the time axis after the loop
        gates_in, gates, reset_h, cell_in, cell = [], [], [], [], []

        h_prev = B.zeros((batch_size, self.h_units)) # zero initial state
        states = [h_prev]

        for t in range(time_steps):
            z     = B.concatenate((inputs[:, t], h_prev), axis = 1)
            ur_in = z @ w_ur + b_ur
            ur    = gate.forward(ur_in) # [u_t, r_t] side by side: one call of the gate activation
            u     = ur[:, :h_size]
            r     = ur[:, h_size:]

            rh     = r * h_prev
            c_in   = B.concatenate((inputs[:, t], rh), axis = 1) @ self.W_cell.value + self.b_cell.value # z~_t = [x_t, r_t * h_(t-1)]
            c      = act.forward(c_in)
            h_prev = (1. - u) * h_prev + u * c

            gates_in.append(ur_in)
            gates.append(ur)
            reset_h.append(rh)
            cell_in.append(c_in)
            cell.append(c)
            states.append(h_prev)

        self.gates_in = B.stack(gates_in, axis = 1) # (batch, time, 2 * h_units): pre-activations of u_t and r_t
        self.gates    = B.stack(gates, axis = 1)    # (batch, time, 2 * h_units): u_t then r_t
        self.reset_h  = B.stack(reset_h, axis = 1)  # r_t * h_(t-1)
        self.cell_in  = B.stack(cell_in, axis = 1)
        self.cell     = B.stack(cell, axis = 1)
        self.states   = B.stack(states, axis = 1)   # states[:, t + 1] is h_t, states[:, 0] is the zero initial state

        # logits: out_t = h_t W_final + b_final does not depend on the recurrence: one product for all steps
        hidden     = B.reshape(self.states[:, 1:], (rows, h_size))
        self.final = B.reshape(hidden @ self.W_final.value + self.b_final.value, (batch_size, time_steps, input_dim))

        return self.final

    def backward(self, grad):
        batch_size, time_steps, input_dim = grad.shape
        h_size = self.h_units
        rows   = batch_size * time_steps

        gate, act = self.activation_objects()

        # the activation derivatives for all steps at once, from the outputs the forward pass stored
        gate_slope = gate.elementwise_derivative(self.gates_in, self.gates)
        cell_slope = act.elementwise_derivative(self.cell_in, self.cell)

        update = self.gates[:, :, :h_size]
        reset  = self.gates[:, :, h_size:]

        # the gradient reaching h_t from out_t, for all steps at once
        grad_flat = B.reshape(grad, (rows, input_dim))
        dfinal    = B.reshape(grad_flat @ B.transpose(self.W_final.value), (batch_size, time_steps, h_size))

        # only the h parts of the weights are needed inside the loop (the x parts are applied to all steps afterwards)
        w_ur       = B.concatenate((self.W_update.value, self.W_reset.value), axis = 1)
        w_ur_h_t   = B.transpose(w_ur[input_dim:])
        w_cell_h_t = B.transpose(self.W_cell.value[input_dim:])

        dnext   = B.zeros_like(self.states[:, 0])
        dcell_in_steps, dgates_in_steps = [], [] # per-step results, latest step first

        for t in range(time_steps - 1, -1, -1): # reversed
            h_prev  = self.states[:, t]
            u       = update[:, t]
            dstates = dfinal[:, t] + dnext

            # h_t = (1 - u) * h_prev + u * c
            dcell_in = cell_slope[:, t] * (u * dstates)
            dh_prev  = (1. - u) * dstates

            dreset_h = dcell_in @ w_cell_h_t # gradient of (r * h_prev)
            dh_prev  = dh_prev + reset[:, t] * dreset_h

            # gradients of the pre-activations of [u, r] side by side
            dgates_in = gate_slope[:, t] * B.concatenate(((self.cell[:, t] - h_prev) * dstates, h_prev * dreset_h), axis = 1)
            dnext     = dh_prev + dgates_in @ w_ur_h_t

            dcell_in_steps.append(dcell_in)
            dgates_in_steps.append(dgates_in)

        dcell_flat  = B.reshape(B.stack(dcell_in_steps[::-1], axis = 1), (rows, h_size))
        dgates_flat = B.reshape(B.stack(dgates_in_steps[::-1], axis = 1), (rows, 2 * h_size))

        # the x_t rows of the weights: input gradient for all steps at once
        w_ur_x_t  = B.transpose(w_ur[:input_dim])
        next_grad = B.reshape(dcell_flat @ B.transpose(self.W_cell.value[:input_dim]) + dgates_flat @ w_ur_x_t,
                              (batch_size, time_steps, input_dim))

        if self.trainable:
            # weight gradients: one product over the stacked (batch * time) rows instead of a sum of per-step products
            x_flat      = B.reshape(self.inputs, (rows, input_dim))
            h_prev_flat = B.reshape(self.states[:, :time_steps], (rows, h_size))
            z_flat      = B.concatenate((x_flat, h_prev_flat), axis = 1)                              # z_t
            z_tilde     = B.concatenate((x_flat, B.reshape(self.reset_h, (rows, h_size))), axis = 1) # z~_t

            dw_ur = B.transpose(z_flat) @ dgates_flat
            db_ur = B.sum(dgates_flat, axis = 0)

            self.W_update.grad = B.copy(dw_ur[:, :h_size])
            self.W_reset.grad  = B.copy(dw_ur[:, h_size:])
            self.W_cell.grad   = B.transpose(z_tilde) @ dcell_flat
            self.W_final.grad  = B.transpose(B.reshape(self.states[:, 1:], (rows, h_size))) @ grad_flat

            self.b_update.grad = B.copy(db_ur[:h_size])
            self.b_reset.grad  = B.copy(db_ur[h_size:])
            self.b_cell.grad   = B.sum(dcell_flat, axis = 0)
            self.b_final.grad  = B.sum(grad_flat, axis = 0)

        return next_grad
