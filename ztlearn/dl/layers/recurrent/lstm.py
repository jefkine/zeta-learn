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

        gate, act = self.activation_objects()

        # per-step results, stacked along the time axis after the loop
        forget_in, input_in, output_in, cell_tilde_in = [], [], [], []
        forget, input_gate, output, cell_tilde        = [], [], [], []
        z_steps, final                                = [], []

        h_prev = B.zeros((batch_size, self.h_units)) # zero initial state
        c_prev = B.zeros((batch_size, self.h_units)) # zero initial cell
        states = [h_prev]
        cells  = [c_prev]

        for t in range(time_steps):
            z = B.concatenate((inputs[:, t], h_prev), axis = 1)

            f_in = z @ self.W_forget.value + self.b_forget.value
            i_in = z @ self.W_input.value + self.b_input.value
            o_in = z @ self.W_output.value + self.b_output.value
            c_in = z @ self.W_cell.value + self.b_cell.value

            f       = gate.forward(f_in)
            i       = gate.forward(i_in)
            o       = gate.forward(o_in)
            c_tilde = act.forward(c_in)

            c_prev = f * c_prev + i * c_tilde
            h_prev = o * act.forward(c_prev)

            z_steps.append(z)
            forget_in.append(f_in)
            input_in.append(i_in)
            output_in.append(o_in)
            cell_tilde_in.append(c_in)
            forget.append(f)
            input_gate.append(i)
            output.append(o)
            cell_tilde.append(c_tilde)
            cells.append(c_prev)
            states.append(h_prev)

            # logits
            final.append(h_prev @ self.W_final.value + self.b_final.value)

        self.z             = B.stack(z_steps, axis = 1)
        self.forget_in     = B.stack(forget_in, axis = 1)
        self.input_in      = B.stack(input_in, axis = 1)
        self.output_in     = B.stack(output_in, axis = 1)
        self.cell_tilde_in = B.stack(cell_tilde_in, axis = 1)
        self.forget        = B.stack(forget, axis = 1)
        self.input         = B.stack(input_gate, axis = 1)
        self.output        = B.stack(output, axis = 1)
        self.cell_tilde    = B.stack(cell_tilde, axis = 1)
        self.cell          = B.stack(cells, axis = 1)  # cell[:, t + 1] is c_t, cell[:, 0] is the zero initial cell
        self.states        = B.stack(states, axis = 1) # states[:, t + 1] is h_t, states[:, 0] is the zero initial state
        self.final         = B.stack(final, axis = 1)

        return self.final

    def backward(self, grad):
        _, time_steps, input_dim = grad.shape

        gate, act = self.activation_objects()

        if self.trainable:
            dW_forget = B.zeros_like(self.W_forget.value)
            dW_input  = B.zeros_like(self.W_input.value)
            dW_output = B.zeros_like(self.W_output.value)
            dW_cell   = B.zeros_like(self.W_cell.value)
            dW_final  = B.zeros_like(self.W_final.value)

            db_forget = B.zeros_like(self.b_forget.value)
            db_input  = B.zeros_like(self.b_input.value)
            db_output = B.zeros_like(self.b_output.value)
            db_cell   = B.zeros_like(self.b_cell.value)
            db_final  = B.zeros_like(self.b_final.value)

        dstates_next = B.zeros_like(self.states[:, 0])
        dcell_next   = B.zeros_like(self.cell[:, 0])
        next_grads   = [] # per-step input gradients, latest step first

        for t in range(time_steps - 1, -1, -1): # reversed
            dstates = grad[:, t] @ B.transpose(self.W_final.value) + dstates_next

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

            dz = (dforget_in @ B.transpose(self.W_forget.value) + dinput_in @ B.transpose(self.W_input.value) +
                  doutput_in @ B.transpose(self.W_output.value) + dcell_tilde_in @ B.transpose(self.W_cell.value))

            next_grads.append(dz[:, :input_dim])
            dstates_next = dz[:, input_dim:]

            if self.trainable:
                dW_final  = dW_final + B.transpose(self.states[:, t + 1]) @ grad[:, t]
                db_final  = db_final + B.sum(grad[:, t], axis = 0)

                dW_output = dW_output + B.transpose(self.z[:, t]) @ doutput_in
                db_output = db_output + B.sum(doutput_in, axis = 0)

                dW_cell   = dW_cell + B.transpose(self.z[:, t]) @ dcell_tilde_in
                db_cell   = db_cell + B.sum(dcell_tilde_in, axis = 0)

                dW_input  = dW_input + B.transpose(self.z[:, t]) @ dinput_in
                db_input  = db_input + B.sum(dinput_in, axis = 0)

                dW_forget = dW_forget + B.transpose(self.z[:, t]) @ dforget_in
                db_forget = db_forget + B.sum(dforget_in, axis = 0)

        next_grad = B.stack(next_grads[::-1], axis = 1)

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
