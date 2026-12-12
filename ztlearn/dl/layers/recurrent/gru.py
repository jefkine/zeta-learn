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

        gate, act = self.activation_objects()

        # per-step results, stacked along the time axis after the loop
        update_in, reset_in, cell_in = [], [], []
        update, reset, cell          = [], [], []
        z_steps, z_tilde_steps       = [], []
        final                        = []

        h_prev = B.zeros((batch_size, self.h_units)) # zero initial state
        states = [h_prev]

        for t in range(time_steps):
            z = B.concatenate((inputs[:, t], h_prev), axis = 1)

            u_in = z @ self.W_update.value + self.b_update.value
            r_in = z @ self.W_reset.value + self.b_reset.value
            u    = gate.forward(u_in)
            r    = gate.forward(r_in)

            z_tilde = B.concatenate((inputs[:, t], r * h_prev), axis = 1)
            c_in    = z_tilde @ self.W_cell.value + self.b_cell.value
            c       = act.forward(c_in)
            h_prev  = (1. - u) * h_prev + u * c

            z_steps.append(z)
            z_tilde_steps.append(z_tilde)
            update_in.append(u_in)
            reset_in.append(r_in)
            cell_in.append(c_in)
            update.append(u)
            reset.append(r)
            cell.append(c)
            states.append(h_prev)

            final.append(h_prev @ self.W_final.value + self.b_final.value) # logits

        self.z        = B.stack(z_steps, axis = 1)
        self.z_tilde  = B.stack(z_tilde_steps, axis = 1)
        self.update_in = B.stack(update_in, axis = 1)
        self.reset_in  = B.stack(reset_in, axis = 1)
        self.cell_in   = B.stack(cell_in, axis = 1)
        self.update    = B.stack(update, axis = 1)
        self.reset     = B.stack(reset, axis = 1)
        self.cell      = B.stack(cell, axis = 1)
        self.states    = B.stack(states, axis = 1) # states[:, t + 1] is h_t, states[:, 0] is the zero initial state
        self.final     = B.stack(final, axis = 1)

        return self.final

    def backward(self, grad):
        _, time_steps, input_dim = grad.shape

        gate, act = self.activation_objects()

        if self.trainable:
            dW_update = B.zeros_like(self.W_update.value)
            dW_reset  = B.zeros_like(self.W_reset.value)
            dW_cell   = B.zeros_like(self.W_cell.value)
            dW_final  = B.zeros_like(self.W_final.value)

            db_update = B.zeros_like(self.b_update.value)
            db_reset  = B.zeros_like(self.b_reset.value)
            db_cell   = B.zeros_like(self.b_cell.value)
            db_final  = B.zeros_like(self.b_final.value)

        dstates_next = B.zeros_like(self.states[:, 0])
        next_grads   = [] # per-step input gradients, latest step first

        for t in range(time_steps - 1, -1, -1): # reversed
            h_prev = self.states[:, t]

            dstates = grad[:, t] @ B.transpose(self.W_final.value) + dstates_next

            # h_t = (1 - u) * h_prev + u * c
            dcell    = self.update[:, t] * dstates
            dupdate  = (self.cell[:, t] - h_prev) * dstates
            dh_prev  = (1. - self.update[:, t]) * dstates

            dcell_in = act.backward(self.cell_in[:, t], dcell)
            dz_tilde = dcell_in @ B.transpose(self.W_cell.value)

            dreset_h = dz_tilde[:, input_dim:] # gradient of (r * h_prev)
            dh_prev  = dh_prev + self.reset[:, t] * dreset_h
            dreset   = h_prev * dreset_h

            dreset_in  = gate.backward(self.reset_in[:, t], dreset)
            dupdate_in = gate.backward(self.update_in[:, t], dupdate)

            dz = dreset_in @ B.transpose(self.W_reset.value) + dupdate_in @ B.transpose(self.W_update.value)

            next_grads.append(dz_tilde[:, :input_dim] + dz[:, :input_dim])
            dh_prev = dh_prev + dz[:, input_dim:]

            if self.trainable:
                dW_final  = dW_final + B.transpose(self.states[:, t + 1]) @ grad[:, t]
                db_final  = db_final + B.sum(grad[:, t], axis = 0)

                dW_cell   = dW_cell + B.transpose(self.z_tilde[:, t]) @ dcell_in
                db_cell   = db_cell + B.sum(dcell_in, axis = 0)

                dW_reset  = dW_reset + B.transpose(self.z[:, t]) @ dreset_in
                db_reset  = db_reset + B.sum(dreset_in, axis = 0)

                dW_update = dW_update + B.transpose(self.z[:, t]) @ dupdate_in
                db_update = db_update + B.sum(dupdate_in, axis = 0)

            dstates_next = dh_prev

        next_grad = B.stack(next_grads[::-1], axis = 1)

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
