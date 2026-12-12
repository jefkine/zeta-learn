# -*- coding: utf-8 -*-

from ztlearn import backend as B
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

    def activation_object(self):
        # the activation object, built on first use and again only when the name changes
        name = self.activation or 'tanh'
        if getattr(self, '_activation_name', None) != name:
            self._activation_object = activate(name)
            self._activation_name   = name

        return self._activation_object

    def create_parameters(self):
        _, input_dim = self.input_shape

        self.add_parameter('W_input',  self.initial_weights((self.h_units, input_dim)))
        self.add_parameter('W_output', self.initial_weights((input_dim, self.h_units)))
        self.add_parameter('W_recur',  self.initial_weights((self.h_units, self.h_units)))

        self.add_parameter('b_input',  B.zeros((self.h_units,)))
        self.add_parameter('b_output', B.zeros((input_dim,)))

    def forward(self, inputs, training = False):
        self.inputs = inputs
        batch_size, time_steps, input_dim = inputs.shape

        act = self.activation_object()

        h_prev        = B.zeros((batch_size, self.h_units)) # zero initial state
        states        = [h_prev]
        state_inputs  = []
        state_outputs = []

        for t in range(time_steps):
            state_input = inputs[:, t] @ B.transpose(self.W_input.value) + h_prev @ B.transpose(self.W_recur.value) + self.b_input.value
            h_prev      = act.forward(state_input)

            state_inputs.append(state_input)
            states.append(h_prev)
            state_outputs.append(h_prev @ B.transpose(self.W_output.value) + self.b_output.value)

        self.state_inputs  = B.stack(state_inputs, axis = 1)
        self.states        = B.stack(states, axis = 1) # states[:, t + 1] is h_t, states[:, 0] is the zero initial state
        self.state_outputs = B.stack(state_outputs, axis = 1)

        return self.state_outputs

    def backward(self, grad):
        _, time_steps, _ = grad.shape
        act              = self.activation_object()
        contributions    = [[] for _ in range(time_steps)] # gradient pieces for each input step, in order of arrival

        if self.trainable:
            dW_input  = B.zeros_like(self.W_input.value)
            dW_recur  = B.zeros_like(self.W_recur.value)
            dW_output = B.zeros_like(self.W_output.value)

            db_input  = B.zeros_like(self.b_input.value)
            db_output = B.zeros_like(self.b_output.value)

        for t in range(time_steps - 1, -1, -1): # reversed
            if self.trainable:
                dW_output = dW_output + B.transpose(grad[:, t]) @ self.states[:, t + 1]
                db_output = db_output + B.sum(grad[:, t], axis = 0)

            dstate = act.backward(self.state_inputs[:, t], grad[:, t] @ self.W_output.value)

            for tt in range(t, max(0, t - self.bptt_truncate) - 1, -1): # reversed
                if self.trainable:
                    dW_input = dW_input + B.transpose(dstate) @ self.inputs[:, tt]
                    dW_recur = dW_recur + B.transpose(dstate) @ self.states[:, tt]
                    db_input = db_input + B.sum(dstate, axis = 0)

                contributions[tt].append(dstate @ self.W_input.value)

                if tt == 0:
                    break
                dstate = act.backward(self.state_inputs[:, tt - 1], dstate @ self.W_recur.value)

        step_grads = []
        for pieces in contributions:
            total = B.zeros_like(self.inputs[:, 0])
            for piece in pieces:
                total = total + piece
            step_grads.append(total)
        next_grad = B.stack(step_grads, axis = 1)

        if self.trainable:
            self.W_input.grad  = dW_input
            self.W_output.grad = dW_output
            self.W_recur.grad  = dW_recur

            self.b_input.grad  = db_input
            self.b_output.grad = db_output

        return next_grad
