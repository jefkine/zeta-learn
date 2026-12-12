# -*- coding: utf-8 -*-

import numpy as np

from ..base import Layer
from ztlearn.activations import ActivationFunction as activate


class LSTM(Layer):

    """
    **Long Short-Term Memory**

    With z_t = [x_t, h_(t-1)]:
        f_t = gate(z_t W_forget + b_forget),  i_t = gate(z_t W_input + b_input),  o_t = gate(z_t W_output + b_output)
        c~_t = activation(z_t W_cell + b_cell),  c_t = f_t * c_(t-1) + i_t * c~_t
        h_t = o_t * activation(c_t),  out_t = h_t W_final + b_final
    The hidden and cell states start at zero and are carried between time steps; the backward
    pass is full backpropagation through time.

    References:
        [1] Long Short-Term Memory, Sepp Hochreiter and Jurgen Schmidhuber
            * [http://www.bioinf.jku.at/publications/older/2604.pdf]
        [2] Learning to Forget: Continual Prediction with LSTM
            * [https://www.researchgate.net/publication/12292425]
    """

    # (time_steps, input_dim) = input_shape
    # input_dim ==> vocabulary size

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
        self.add_parameter('W_input',  self.initial_weights((z_dim, self.h_units)))
        self.add_parameter('W_forget', self.initial_weights((z_dim, self.h_units)))
        self.add_parameter('W_output', self.initial_weights((z_dim, self.h_units)))

        # cell weights
        self.add_parameter('W_cell',   self.initial_weights((z_dim, self.h_units)))

        # final output weights
        self.add_parameter('W_final',  self.initial_weights((self.h_units, input_dim)))

        # gate bias
        self.add_parameter('b_input',  np.zeros((self.h_units,)))
        self.add_parameter('b_forget', np.zeros((self.h_units,)))
        self.add_parameter('b_output', np.zeros((self.h_units,)))

        # cell bias
        self.add_parameter('b_cell',   np.zeros((self.h_units,)))

        # final output bias
        self.add_parameter('b_final',  np.zeros((input_dim,)))

    def forward(self, inputs, training = False):
        self.inputs = inputs
        batch_size, time_steps, input_dim = inputs.shape

        gate = activate(self.gate_activation)
        act  = activate(self.activation or 'tanh')

        shape = (batch_size, time_steps, self.h_units)

        self.forget_in, self.input_in, self.output_in, self.cell_tilde_in = (np.zeros(shape) for _ in range(4))
        self.forget, self.input, self.output, self.cell_tilde              = (np.zeros(shape) for _ in range(4))

        self.cell   = np.zeros((batch_size, time_steps + 1, self.h_units)) # cell[:, t + 1] is c_t, cell[:, 0] is the zero initial cell
        self.states = np.zeros((batch_size, time_steps + 1, self.h_units)) # states[:, t + 1] is h_t, states[:, 0] is the zero initial state
        self.final  = np.zeros((batch_size, time_steps, input_dim))
        self.z      = np.zeros((batch_size, time_steps, input_dim + self.h_units))

        for t in range(time_steps):
            self.z[:, t] = np.concatenate((inputs[:, t], self.states[:, t]), axis = 1)

            self.forget_in[:, t]     = self.z[:, t] @ self.W_forget.value + self.b_forget.value
            self.input_in[:, t]      = self.z[:, t] @ self.W_input.value + self.b_input.value
            self.output_in[:, t]     = self.z[:, t] @ self.W_output.value + self.b_output.value
            self.cell_tilde_in[:, t] = self.z[:, t] @ self.W_cell.value + self.b_cell.value

            self.forget[:, t]     = gate.forward(self.forget_in[:, t])
            self.input[:, t]      = gate.forward(self.input_in[:, t])
            self.output[:, t]     = gate.forward(self.output_in[:, t])
            self.cell_tilde[:, t] = act.forward(self.cell_tilde_in[:, t])

            self.cell[:, t + 1]   = self.forget[:, t] * self.cell[:, t] + self.input[:, t] * self.cell_tilde[:, t]
            self.states[:, t + 1] = self.output[:, t] * act.forward(self.cell[:, t + 1])

            # logits
            self.final[:, t] = self.states[:, t + 1] @ self.W_final.value + self.b_final.value

        return self.final

    def backward(self, grad):
        _, time_steps, input_dim = grad.shape
        next_grad = np.zeros(self.inputs.shape)

        gate = activate(self.gate_activation)
        act  = activate(self.activation or 'tanh')

        if self.trainable:
            dW_forget = np.zeros_like(self.W_forget.value)
            dW_input  = np.zeros_like(self.W_input.value)
            dW_output = np.zeros_like(self.W_output.value)
            dW_cell   = np.zeros_like(self.W_cell.value)
            dW_final  = np.zeros_like(self.W_final.value)

            db_forget = np.zeros_like(self.b_forget.value)
            db_input  = np.zeros_like(self.b_input.value)
            db_output = np.zeros_like(self.b_output.value)
            db_cell   = np.zeros_like(self.b_cell.value)
            db_final  = np.zeros_like(self.b_final.value)

        dstates_next = np.zeros_like(self.states[:, 0])
        dcell_next   = np.zeros_like(self.cell[:, 0])

        for t in np.arange(time_steps)[::-1]: # reversed
            dstates = grad[:, t] @ self.W_final.value.T + dstates_next

            # h_t = o * act(c_t)
            doutput = act.forward(self.cell[:, t + 1]) * dstates
            dcell   = act.backward(self.cell[:, t + 1], self.output[:, t] * dstates) + dcell_next

            # c_t = f * c_(t-1) + i * c~
            dcell_tilde = self.input[:, t] * dcell
            dinput      = self.cell_tilde[:, t] * dcell
            dforget     = self.cell[:, t] * dcell
            dcell_next  = self.forget[:, t] * dcell

            doutput_in     = gate.backward(self.output_in[:, t], doutput)
            dinput_in      = gate.backward(self.input_in[:, t], dinput)
            dforget_in     = gate.backward(self.forget_in[:, t], dforget)
            dcell_tilde_in = act.backward(self.cell_tilde_in[:, t], dcell_tilde)

            dz = (dforget_in @ self.W_forget.value.T + dinput_in @ self.W_input.value.T +
                  doutput_in @ self.W_output.value.T + dcell_tilde_in @ self.W_cell.value.T)

            next_grad[:, t] = dz[:, :input_dim]
            dstates_next    = dz[:, input_dim:]

            if self.trainable:
                dW_final  += self.states[:, t + 1].T @ grad[:, t]
                db_final  += np.sum(grad[:, t], axis = 0)

                dW_output += self.z[:, t].T @ doutput_in
                db_output += np.sum(doutput_in, axis = 0)

                dW_cell   += self.z[:, t].T @ dcell_tilde_in
                db_cell   += np.sum(dcell_tilde_in, axis = 0)

                dW_input  += self.z[:, t].T @ dinput_in
                db_input  += np.sum(dinput_in, axis = 0)

                dW_forget += self.z[:, t].T @ dforget_in
                db_forget += np.sum(dforget_in, axis = 0)

        if self.trainable:
            self.W_input.grad  = dW_input
            self.W_forget.grad = dW_forget
            self.W_output.grad = dW_output
            self.W_cell.grad   = dW_cell
            self.W_final.grad  = dW_final

            self.b_input.grad  = db_input
            self.b_forget.grad = db_forget
            self.b_output.grad = db_output
            self.b_cell.grad   = db_cell
            self.b_final.grad  = db_final

        return next_grad
