# -*- coding: utf-8 -*-

import numbers

from ztlearn import backend as B

from ..base import Layer
from ..core import Dense
from ..attention.functions import masked_softmax
from .feedforward import FeedForward, check_units, check_activation


class MixtureOfExperts(Layer):

    """
    **Mixture of Experts**

    A replacement for the ``FeedForward`` network of a transformer. It holds ``num_experts`` feed-forward
    networks (the *experts*) and a small *gate* that decides, at every position on its own, how much each
    expert contributes to the output. The layer acts on the last axis of an input of any rank from 2 and
    keeps the shape. All weights are in sublayers, in this order: ``gate`` (``Dense(num_experts)``), then
    ``expert_0`` ... ``expert_<E-1>`` (each ``FeedForward(units, activation)``). The layer has no parameter
    of its own.

    The gate scores ``s = gate(x)`` have one entry per expert. A softmax over the experts turns them into
    the weights ``w``, which are positive and sum to 1 at each position. With ``top_k = None`` every expert
    contributes. With ``top_k = k`` only the ``k`` experts with the largest scores are kept at a position,
    the lower index first when two scores are equal; the softmax is taken over those ``k`` and every other
    expert gets the weight 0 exactly. The choice of the kept set is a constant: no gradient flows through
    it, only through the weights of the kept experts. After a forward pass ``gate_weights`` holds ``w`` as
    a plain array of shape ``(..., E)`` that is not traced and not saved (``None`` before the first pass),
    so a user can see which experts are used.

    Forward, with ``y_i = expert_i(x)``:

    ``w = softmax of s over the kept experts, 0 for the others``

    ``y = sum over i of w[i] * y_i``

    Backward, for the upstream gradient ``g`` (the kept set is treated as a constant):

    ``g_i    = w[i] * g``                                       gradient for the output of expert i

    ``g_w[i] = sum over the last axis of g * y_i``              gradient for the weight w[i]

    ``g_s    = w * (g_w - sum over i of w[i] * g_w[i])``        softmax over the kept experts

    ``dx     = gate.backward(g_s) + sum over i of expert_i.backward(g_i)``

    This layer is written for teaching and computes every expert for every position, also with ``top_k``:
    the experts that are not kept are computed and then multiplied by 0. The cost is ``num_experts`` times
    that of one ``FeedForward``. A production mixture of experts instead dispatches each position only to
    its kept experts (gathering the rows of each expert and scattering the results back), so that the cost
    grows with ``top_k`` and not with ``num_experts``, and adds an auxiliary loss that balances the load
    over the experts so that the gate does not send everything to a few of them. Both are left out here.

    References:
        [1] Adaptive Mixtures of Local Experts
            * [Robert A. Jacobs et al., 1991] https://www.cs.toronto.edu/~fritz/absps/jjnh91.pdf
        [2] Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer
            * [Noam Shazeer et al., 2017] https://arxiv.org/abs/1701.06538
        [3] Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity
            * [William Fedus et al., 2021] https://arxiv.org/abs/2101.03961
    """

    def __init__(self, num_experts, top_k = None, units = None, activation = 'gelu'):
        if isinstance(num_experts, bool) or not isinstance(num_experts, numbers.Integral) or num_experts < 1:
            raise ValueError('num_experts must be an integer of at least 1, got {!r}'.format(num_experts))

        if top_k is not None:
            if isinstance(top_k, bool) or not isinstance(top_k, numbers.Integral) or top_k < 1:
                raise ValueError('top_k must be None or an integer of at least 1, got {!r}'.format(top_k))

            if top_k > num_experts:
                raise ValueError('top_k ({}) must not be larger than num_experts ({})'.format(top_k, num_experts))

        self.num_experts = int(num_experts)
        self.top_k       = int(top_k) if top_k is not None else None
        self.units       = check_units(units)
        self.activation  = check_activation(activation)

        self.gate_weights = None

        self.weights = None
        self.outputs = None

    def create_parameters(self):
        self.gate_weights = None
        self.weights      = None
        self.outputs      = None

        self.gate_layer     = self.build_sublayer('gate', Dense(self.num_experts), self.input_shape)
        self.expert_layers  = [self.build_sublayer('expert_{}'.format(i), FeedForward(self.units, self.activation), self.input_shape)
                               for i in range(self.num_experts)]

    def kept_mask(self, scores):
        """ a constant array like scores with 1 on the top_k largest scores of each row (the lower index first on a tie) and 0 elsewhere; None when every expert is kept """

        if self.top_k is None or self.top_k == self.num_experts:
            return None

        plain  = B.detach(scores)
        order  = B.argsort(plain, axis = -1, descending = True)
        chosen = B.expand_dims(order[..., :self.top_k], -1) == B.arange(self.num_experts)
        kept   = B.any(chosen, axis = -2)

        return B.detach(B.where(kept, B.ones_like(plain), B.zeros_like(plain)))

    def forward(self, inputs, training = False):
        scores  = self.gate_layer.forward(inputs, training)
        weights = masked_softmax(scores, self.kept_mask(scores))
        outputs = [expert.forward(inputs, training) for expert in self.expert_layers]

        self.weights = weights
        self.outputs = outputs

        self.gate_weights = B.copy(B.detach(weights))

        mixed = weights[..., 0:1] * outputs[0]
        for i in range(1, self.num_experts):
            mixed = mixed + weights[..., i:i + 1] * outputs[i]

        return mixed

    def backward(self, grad):
        weights = self.weights
        grad_w  = B.stack([B.sum(grad * output, axis = -1) for output in self.outputs], axis = -1)
        grad_s  = weights * (grad_w - B.sum(weights * grad_w, axis = -1, keepdims = True))

        grad_inputs = self.gate_layer.backward(grad_s)
        for i, expert in enumerate(self.expert_layers):
            grad_inputs = grad_inputs + expert.backward(weights[..., i:i + 1] * grad)

        return grad_inputs
