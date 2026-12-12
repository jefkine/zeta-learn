# -*- coding: utf-8 -*-

import numpy as np

from ..base import Layer
from ztlearn.activations import ActivationFunction as activate


class RNN(Layer):

    """
    **Recurrent Neural Network (Elman)**

    h_t = activation(x_t W_input^T + h_(t-1) W_recur^T + b_input),  out_t = h_t W_output^T + b_output.
    The hidden state starts at zero and is carried between time steps. The backward pass is
    truncated backpropagation through time: the gradient of the output at step t flows back
    through at most ``bptt_truncate`` earlier steps.

    References:
        [1] Finding Structure in Time, Jeffrey L. Elman
            * [https://crl.ucsd.edu/~elman/Papers/fsit.pdf]
        [2] RNN tutorial: https://github.com/dennybritz/rnn-tutorial-rnnlm/blob/master/RNNLM.ipynb
    """

    def __init__(self, h_units, activation = None, bptt_truncate = 5, input_shape = None):
        self.h_units       = h_units # number of hidden states
        self.activation    = activation # tanh is used inside the layer when None; a name also appends that Activation layer
        self.bptt_truncate = bptt_truncate
        self.input_shape   = input_shape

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

        self.add_parameter('W_input',  self.initial_weights((self.h_units, input_dim)))
        self.add_parameter('W_output', self.initial_weights((input_dim, self.h_units)))
        self.add_parameter('W_recur',  self.initial_weights((self.h_units, self.h_units)))

        self.add_parameter('b_input',  np.zeros((self.h_units,)))
        self.add_parameter('b_output', np.zeros((input_dim,)))

    def forward(self, inputs, training = False):
        self.inputs = inputs
        batch_size, time_steps, input_dim = inputs.shape

        self.state_inputs  = np.zeros((batch_size, time_steps, self.h_units))
        self.states        = np.zeros((batch_size, time_steps + 1, self.h_units)) # states[:, t + 1] is h_t, states[:, 0] is the zero initial state
        self.state_outputs = np.zeros((batch_size, time_steps, input_dim))

        for t in range(time_steps):
            self.state_inputs[:, t]  = inputs[:, t] @ self.W_input.value.T + self.states[:, t] @ self.W_recur.value.T + self.b_input.value
            self.states[:, t + 1]    = activate(self.activation or 'tanh').forward(self.state_inputs[:, t])
            self.state_outputs[:, t] = self.states[:, t + 1] @ self.W_output.value.T + self.b_output.value

        return self.state_outputs

    def backward(self, grad):
        _, time_steps, _ = grad.shape
        next_grad        = np.zeros(self.inputs.shape)
        act              = activate(self.activation or 'tanh')

        if self.trainable:
            dW_input  = np.zeros_like(self.W_input.value)
            dW_recur  = np.zeros_like(self.W_recur.value)
            dW_output = np.zeros_like(self.W_output.value)

            db_input  = np.zeros_like(self.b_input.value)
            db_output = np.zeros_like(self.b_output.value)

        for t in np.arange(time_steps)[::-1]: # reversed
            if self.trainable:
                dW_output += grad[:, t].T @ self.states[:, t + 1]
                db_output += np.sum(grad[:, t], axis = 0)

            dstate = act.backward(self.state_inputs[:, t], grad[:, t] @ self.W_output.value)

            for tt in np.arange(max(0, t - self.bptt_truncate), t + 1)[::-1]: # reversed
                if self.trainable:
                    dW_input += dstate.T @ self.inputs[:, tt]
                    dW_recur += dstate.T @ self.states[:, tt]
                    db_input += np.sum(dstate, axis = 0)

                next_grad[:, tt] += dstate @ self.W_input.value

                if tt == 0:
                    break
                dstate = act.backward(self.state_inputs[:, tt - 1], dstate @ self.W_recur.value)

        if self.trainable:
            self.W_input.grad  = dW_input
            self.W_output.grad = dW_output
            self.W_recur.grad  = dW_recur

            self.b_input.grad  = db_input
            self.b_output.grad = db_output

        return next_grad
