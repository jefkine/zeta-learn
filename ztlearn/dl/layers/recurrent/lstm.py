# -*- coding: utf-8 -*-

from ztlearn import backend as B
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
        self.add_parameter('W_input',  self.initial_weights((z_dim, self.h_units)))
        self.add_parameter('W_forget', self.initial_weights((z_dim, self.h_units)))
        self.add_parameter('W_output', self.initial_weights((z_dim, self.h_units)))

        # cell weights
        self.add_parameter('W_cell',   self.initial_weights((z_dim, self.h_units)))

        # final output weights
        self.add_parameter('W_final',  self.initial_weights((self.h_units, input_dim)))

        # gate bias
        self.add_parameter('b_input',  B.zeros((self.h_units,)))
        self.add_parameter('b_forget', B.zeros((self.h_units,)))
        self.add_parameter('b_output', B.zeros((self.h_units,)))

        # cell bias
        self.add_parameter('b_cell',   B.zeros((self.h_units,)))

        # final output bias
        self.add_parameter('b_final',  B.zeros((input_dim,)))

    def forward(self, inputs, training = False):
        self.inputs = inputs
        batch_size, time_steps, input_dim = inputs.shape
        h_size = self.h_units
        rows   = batch_size * time_steps

        gate, act = self.activation_objects()

        # The four pre-activations read the same z_t, so the weights are used side by side, in the order
        # [forget, input, output, cell]: W_all = [W_forget, W_input, W_output, W_cell] gives all four in one product.
        w_all = B.concatenate((self.W_forget.value, self.W_input.value, self.W_output.value, self.W_cell.value), axis = 1)
        b_all = B.concatenate((self.b_forget.value, self.b_input.value, self.b_output.value, self.b_cell.value), axis = 0)

        # per-step results, stacked along the time axis after the loop
        pre_acts, gates, cell_tilde, cell_act = [], [], [], []

        h_prev = B.zeros((batch_size, self.h_units)) # zero initial state
        c_prev = B.zeros((batch_size, self.h_units)) # zero initial cell
        states = [h_prev]
        cells  = [c_prev]

        for t in range(time_steps):
            pre = B.concatenate((inputs[:, t], h_prev), axis = 1) @ w_all + b_all
            g   = gate.forward(pre[:, :3 * h_size]) # [f_t, i_t, o_t] side by side: one call of the gate activation
            f   = g[:, :h_size]
            i   = g[:, h_size:2 * h_size]
            o   = g[:, 2 * h_size:]

            c_tilde = act.forward(pre[:, 3 * h_size:])
            c_prev  = f * c_prev + i * c_tilde
            c_act   = act.forward(c_prev)
            h_prev  = o * c_act

            pre_acts.append(pre)
            gates.append(g)
            cell_tilde.append(c_tilde)
            cell_act.append(c_act)
            cells.append(c_prev)
            states.append(h_prev)

        self.pre_acts   = B.stack(pre_acts, axis = 1)   # (batch, time, 4 * h_units): pre-activations of f_t, i_t, o_t, c~_t
        self.gates      = B.stack(gates, axis = 1)      # (batch, time, 3 * h_units): f_t, i_t, o_t
        self.cell_tilde = B.stack(cell_tilde, axis = 1)
        self.cell_act   = B.stack(cell_act, axis = 1)   # activation(c_t)
        self.cell       = B.stack(cells, axis = 1)      # cell[:, t + 1] is c_t, cell[:, 0] is the zero initial cell
        self.states     = B.stack(states, axis = 1)     # states[:, t + 1] is h_t, states[:, 0] is the zero initial state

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
        gate_slope = gate.elementwise_derivative(self.pre_acts[:, :, :3 * h_size], self.gates)
        tilde_slope = act.elementwise_derivative(self.pre_acts[:, :, 3 * h_size:], self.cell_tilde)
        act_slope   = act.elementwise_derivative(self.cell[:, 1:], self.cell_act)

        forget = self.gates[:, :, :h_size]
        input_ = self.gates[:, :, h_size:2 * h_size]
        output = self.gates[:, :, 2 * h_size:]

        # the gradient reaching h_t from out_t, for all steps at once
        grad_flat = B.reshape(grad, (rows, input_dim))
        dfinal    = B.reshape(grad_flat @ B.transpose(self.W_final.value), (batch_size, time_steps, h_size))

        w_all   = B.concatenate((self.W_forget.value, self.W_input.value, self.W_output.value, self.W_cell.value), axis = 1)
        w_h_t   = B.transpose(w_all[input_dim:]) # only the h part of the weights is needed inside the loop

        dnext      = B.zeros_like(self.states[:, 0])
        dcell_next = B.zeros_like(self.cell[:, 0])
        dpre_steps = [] # per-step gradients of the four pre-activations, latest step first

        for t in range(time_steps - 1, -1, -1): # reversed
            dstates = dfinal[:, t] + dnext

            # h_t = o * act(c_t)
            dcell = act_slope[:, t] * (output[:, t] * dstates) + dcell_next

            # c_t = f * c_(t-1) + i * c~
            dcell_next = forget[:, t] * dcell
            dtilde_in  = tilde_slope[:, t] * (input_[:, t] * dcell)

            # gradients of the pre-activations of [f, i, o] side by side, then of c~
            dgates_in = gate_slope[:, t] * B.concatenate((self.cell[:, t] * dcell, self.cell_tilde[:, t] * dcell,
                                                          self.cell_act[:, t] * dstates), axis = 1)
            dpre      = B.concatenate((dgates_in, dtilde_in), axis = 1)
            dnext     = dpre @ w_h_t

            dpre_steps.append(dpre)

        dpre_flat = B.reshape(B.stack(dpre_steps[::-1], axis = 1), (rows, 4 * h_size))

        # the x_t rows of the weights: input gradient for all steps at once
        next_grad = B.reshape(dpre_flat @ B.transpose(w_all[:input_dim]), (batch_size, time_steps, input_dim))

        if self.trainable:
            # weight gradients: one product over the stacked (batch * time) rows instead of a sum of per-step products
            z_flat = B.concatenate((B.reshape(self.inputs, (rows, input_dim)),
                                    B.reshape(self.states[:, :time_steps], (rows, h_size))), axis = 1) # z_t
            dw_all = B.transpose(z_flat) @ dpre_flat
            db_all = B.sum(dpre_flat, axis = 0)

            self.W_forget.grad = B.copy(dw_all[:, :h_size])
            self.W_input.grad  = B.copy(dw_all[:, h_size:2 * h_size])
            self.W_output.grad = B.copy(dw_all[:, 2 * h_size:3 * h_size])
            self.W_cell.grad   = B.copy(dw_all[:, 3 * h_size:])
            self.W_final.grad  = B.transpose(B.reshape(self.states[:, 1:], (rows, h_size))) @ grad_flat

            self.b_forget.grad = B.copy(db_all[:h_size])
            self.b_input.grad  = B.copy(db_all[h_size:2 * h_size])
            self.b_output.grad = B.copy(db_all[2 * h_size:3 * h_size])
            self.b_cell.grad   = B.copy(db_all[3 * h_size:])
            self.b_final.grad  = B.sum(grad_flat, axis = 0)

        return next_grad
