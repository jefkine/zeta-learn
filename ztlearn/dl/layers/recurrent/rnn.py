# -*- coding: utf-8 -*-

from ztlearn import backend as B
from ..base import Layer
from ztlearn.activations import ActivationFunction as activate


class RNN(Layer):

    """
    **Recurrent Neural Network (Elman)**

    h_t = activation(x_t W_input^T + h_(t-1) W_recur^T + b_input),  out_t = h_t W_output^T + b_output.
    The hidden state starts at zero and is carried between time steps. The hand-written backward pass is
    truncated backpropagation through time: the gradient of the output at step t flows back
    through at most ``bptt_truncate`` earlier steps.

    ``bptt_truncate`` applies in ``manual`` differentiation mode only, because only ``backward`` uses it.
    In ``auto`` mode no ``backward`` is called and the gradient comes from differentiating the forward
    pass, which has no cut, so it is the full gradient and ``bptt_truncate`` has no effect. The two modes
    give the same gradients (to rounding) when ``time_steps - 1 <= bptt_truncate`` and different ones
    otherwise. To get the full gradient in ``manual`` mode, set ``bptt_truncate >= time_steps - 1``.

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

        w_input_t = B.transpose(self.W_input.value)
        w_recur_t = B.transpose(self.W_recur.value)

        h_prev       = B.zeros((batch_size, self.h_units)) # zero initial state
        states       = [h_prev]
        state_inputs = []

        for t in range(time_steps):
            state_input = inputs[:, t] @ w_input_t + h_prev @ w_recur_t + self.b_input.value
            h_prev      = act.forward(state_input)

            state_inputs.append(state_input)
            states.append(h_prev)

        self.state_inputs = B.stack(state_inputs, axis = 1)
        self.states       = B.stack(states, axis = 1) # states[:, t + 1] is h_t, states[:, 0] is the zero initial state

        # out_t = h_t W_output^T + b_output does not depend on the recurrence either: one product for all steps
        hidden             = B.reshape(self.states[:, 1:], (batch_size * time_steps, self.h_units))
        self.state_outputs = B.reshape(hidden @ B.transpose(self.W_output.value) + self.b_output.value,
                                       (batch_size, time_steps, input_dim))

        return self.state_outputs

    def backward(self, grad):
        batch_size, time_steps, input_dim = grad.shape
        act    = self.activation_object()
        h_size = self.h_units
        rows   = batch_size * time_steps

        hidden      = self.states[:, 1:]        # h_t for every t
        hidden_prev = self.states[:, :time_steps] # h_(t-1) for every t

        # the gradient arriving at h_t from out_t, for every t
        grad_flat = B.reshape(grad, (rows, input_dim))
        dhidden   = B.reshape(grad_flat @ self.W_output.value, (batch_size, time_steps, h_size))

        # step(n, g) applies the activation derivative at steps 0..n-1 to g. For sigmoid and tanh the derivative is
        # computed once from the stored outputs and reused at every depth; other elementwise activations use the stored
        # pre-activations (derivative at the inputs); a full-Jacobian activation (softmax) calls backward at every depth.
        if act.is_elementwise:
            slope = act.elementwise_derivative(self.state_inputs, hidden)
            step  = lambda n, g: slope[:, :n] * g
        else:
            step  = lambda n, g: act.backward(self.state_inputs[:, :n], g)

        # Truncated BPTT for all output steps at once. At depth k, row j of `dstate` is the gradient that the output at
        # step j + k sends to the pre-activation of step j, so one product with W_recur moves every output step one step
        # back: dstate_(k+1)[j] = f'(a_j) * (dstate_k[j + 1] W_recur). `total` collects, for every step j, the sum over the
        # depths k = 0..bptt_truncate (the same sum the nested loop built one (output step, depth) pair at a time).
        dstate = step(time_steps, dhidden)
        total  = dstate
        for depth in range(1, min(self.bptt_truncate, time_steps - 1) + 1):
            n      = time_steps - depth
            moved  = B.reshape(B.reshape(dstate[:, 1:], (batch_size * n, h_size)) @ self.W_recur.value, (batch_size, n, h_size))
            dstate = step(n, moved)
            total  = B.concatenate((total[:, :n] + dstate, total[:, n:]), axis = 1)

        total_flat = B.reshape(total, (rows, h_size))
        next_grad  = B.reshape(total_flat @ self.W_input.value, (batch_size, time_steps, input_dim))

        if self.trainable:
            # weight gradients: one product over the stacked (batch * time) rows instead of a sum of per-step products
            self.W_input.grad  = B.transpose(total_flat) @ B.reshape(self.inputs, (rows, input_dim))
            self.W_recur.grad  = B.transpose(total_flat) @ B.reshape(hidden_prev, (rows, h_size))
            self.W_output.grad = B.transpose(grad_flat) @ B.reshape(hidden, (rows, h_size))

            self.b_input.grad  = B.sum(total_flat, axis = 0)
            self.b_output.grad = B.sum(grad_flat, axis = 0)

        return next_grad
