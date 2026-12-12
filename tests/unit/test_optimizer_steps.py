# -*- coding: utf-8 -*-

"""
Three consecutive optimizer steps against hand-computed values.

Updates are applied the way the layers apply them: for every step a fresh
OptimizationFunction wrapper is built from the same specification and its update is called
on the array returned by the previous step. A fresh wrapper starts with empty state, so an
optimizer that keeps its state on an object the layers discard gives other values from the
second step on.

Setup shared by all cases. The weights are w0 = [1, -2]. The gradients handed to the
update on steps 1, 2 and 3 are
    g1 = [ 0.5, -1.0]    g2 = [-0.25, 2.0]    g3 = [ 1.0, 0.5]
and the update is called with epoch_num = 0, batch_num = step and batch_size = 2.
Learning-rate decay is disabled (decay_lr = False). The library convention checked for
adamax, adagrad, rmsprop and adadelta is that the gradient handed to update is a sum over
the batch, so the rule is applied to g / batch_size = g / 2. sgd, sgd_momentum, nestrov and
adam apply the rule to g unchanged.

The expected values are literals worked out from the published update rules (derivations
above each case). Both weights are independent, so each case lists the state of the weight
with g = 0.5 first (element 0) and of the weight with g = -1.0 (element 1).
"""

import numpy as np
import pytest

from ztlearn.optimizers import OptimizationFunction, register_opt

WEIGHTS    = [1.0, -2.0]
GRADIENTS  = [[0.5, -1.0], [-0.25, 2.0], [1.0, 0.5]]
BATCH_SIZE = 2

# name -> (settings, expected weights after step 1, 2 and 3)
CASES = {}

# sgd: w = w - lr * g, lr = 0.1
#   step 1: [1 - 0.05,   -2 + 0.1]  = [0.95,  -1.9]
#   step 2: [0.95 + 0.025, -1.9 - 0.2] = [0.975, -2.1]
#   step 3: [0.975 - 0.1, -2.1 - 0.05] = [0.875, -2.15]
CASES['sgd'] = ({'lr': 0.1},
                [[0.95, -1.9], [0.975, -2.1], [0.875, -2.15]])

# sgd_momentum (Qian 1999): v = mu * v - lr * g ; w = w + v, with v0 = 0, mu = 0.9, lr = 0.1
#   element 0: v = -0.05, -0.02, -0.118       (v2 = 0.9 * -0.05 + 0.025 = -0.02)
#   element 1: v =  0.10, -0.11, -0.149       (v2 = 0.9 *  0.10 - 0.2   = -0.11)
#   w0 = 1 - 0.05 = 0.95, 0.95 - 0.02 = 0.93, 0.93 - 0.118 = 0.812
#   w1 = -2 + 0.1 = -1.9, -1.9 - 0.11 = -2.01, -2.01 - 0.149 = -2.159
CASES['sgd_momentum'] = ({'lr': 0.1, 'momentum': 0.9},
                         [[0.95, -1.9], [0.93, -2.01], [0.812, -2.159]])

# nestrov (Sutskever form): v_prev = v ; v = mu * v - lr * g ; w = w - mu * v_prev + (1 + mu) * v
# with v0 = 0, mu = 0.9, lr = 0.1. The velocities are those of sgd_momentum.
#   element 0: v = -0.05, -0.02, -0.118
#     w0 = 1 + 1.9 * -0.05                  = 0.905
#     w0 = 0.905 - 0.9 * -0.05 + 1.9 * -0.02 = 0.912
#     w0 = 0.912 - 0.9 * -0.02 + 1.9 * -0.118 = 0.7058
#   element 1: v = 0.10, -0.11, -0.149
#     w1 = -2 + 1.9 * 0.10                   = -1.81
#     w1 = -1.81 - 0.9 * 0.10 + 1.9 * -0.11  = -2.109
#     w1 = -2.109 - 0.9 * -0.11 + 1.9 * -0.149 = -2.2931
CASES['nestrov'] = ({'lr': 0.1, 'momentum': 0.9},
                    [[0.905, -1.81], [0.912, -2.109], [0.7058, -2.2931]])

# adam (Kingma and Ba 2014): m = b1 * m + (1 - b1) * g ; v = b2 * v + (1 - b2) * g^2
#   w = w - lr * (m / (1 - b1^t)) / (sqrt(v / (1 - b2^t)) + eps), t = step
#   b1 = 0.9, b2 = 0.999, eps = 1e-8, lr = 0.1, m0 = v0 = 0
#   element 0: m = 0.05, 0.02, 0.118        v = 0.00025, 0.00031225, 0.0013119378
#   element 1: m = -0.1, 0.11, 0.149        v = 0.001,   0.004999,   0.005244001
#   step 1, element 0: m_hat = 0.05 / 0.1 = 0.5, v_hat = 0.00025 / 0.001 = 0.25
#     w = 1 - 0.1 * 0.5 / (0.5 + 1e-8) = 0.900000002
#   step 2, element 0: m_hat = 0.02 / 0.19 = 0.105263..., v_hat = 0.00031225 / 0.001999 = 0.156203...
#     w = 0.900000002 - 0.1 * 0.105263 / (0.395225 + 1e-8) = 0.873366299
#   step 3 follows the same way from m_hat = 0.118 / 0.271, v_hat = 0.0013119378 / 0.002997001
CASES['adam'] = ({'lr': 0.1, 'beta1': 0.9, 'beta2': 0.999, 'epsilon': 1e-8},
                 [[0.900000002, -1.900000001],
                  [0.873366298708, -1.93661035347],
                  [0.807555139677, -1.97817547315]])

# adamax (Kingma and Ba 2014, section 7), applied to g' = g / 2:
#   m = b1 * m + (1 - b1) * g' ; u = max(b2 * u, |g'|) ; w = w - (lr / (1 - b1^t)) * m / (u + eps)
#   b1 = 0.9, b2 = 0.999, eps = 1e-8, lr = 0.1, m0 = u0 = 0
#   element 0 (g' = 0.25, -0.125, 0.5):  m = 0.025, 0.01, 0.059    u = 0.25, 0.24975, 0.5
#   element 1 (g' = -0.5, 1.0, 0.25):    m = -0.05, 0.055, 0.0745  u = 0.5,  1.0,     0.999
#   step 1, element 0: w = 1 - (0.1 / 0.1) * 0.025 / (0.25 + 1e-8) = 0.900000004
#   step 2, element 0: w = 0.900000004 - (0.1 / 0.19) * 0.01 / (0.24975 + 1e-8) = 0.878926300
CASES['adamax'] = ({'lr': 0.1, 'beta1': 0.9, 'beta2': 0.999, 'epsilon': 1e-8},
                   [[0.900000004, -1.900000002],
                    [0.87892629956, -1.92894737013],
                    [0.835383865006, -1.95646566306]])

# adagrad (Duchi et al. 2011), applied to g' = g / 2: c = c + g'^2 ; w = w - lr * g' / (sqrt(c) + eps)
#   eps = 1e-8, lr = 0.1, c0 = 0
#   element 0 (g' = 0.25, -0.125, 0.5):  c = 0.0625, 0.078125, 0.328125
#   element 1 (g' = -0.5, 1.0, 0.25):    c = 0.25,   1.25,     1.3125
#   step 1, element 0: w = 1 - 0.1 * 0.25 / (0.25 + 1e-8) = 0.900000004
#   step 2, element 0: w = 0.900000004 + 0.1 * 0.125 / (sqrt(0.078125) + 1e-8) = 0.944721362
CASES['adagrad'] = ({'lr': 0.1, 'epsilon': 1e-8},
                    [[0.900000004, -1.900000002],
                     [0.94472136195, -1.9894427203],
                     [0.857434207379, -2.01126450913]])

# rmsprop (Tieleman and Hinton 2012), applied to g' = g / 2:
#   c = rho * c + (1 - rho) * g'^2 ; w = w - lr * g' / (sqrt(c) + eps)
#   rho = 0.9, eps = 1e-6, lr = 0.1, c0 = 0
#   element 0 (g' = 0.25, -0.125, 0.5):  c = 0.00625, 0.0071875, 0.03146875
#   element 1 (g' = -0.5, 1.0, 0.25):    c = 0.025,   0.1225,    0.1165
#   step 1, element 0: w = 1 - 0.1 * 0.25 / (sqrt(0.00625) + 1e-6) = 0.683776234
#   step 2, element 0: w = 0.683776234 + 0.1 * 0.125 / (sqrt(0.0071875) + 1e-6) = 0.831216451
CASES['rmsprop'] = ({'lr': 0.1, 'rho': 0.9, 'epsilon': 1e-6},
                    [[0.683776233933, -1.68377423397],
                     [0.831216450978, -1.96948770336],
                     [0.549360109763, -2.04273233068]])

# adadelta (Zeiler 2012), applied to g' = g / 2:
#   c = rho * c + (1 - rho) * g'^2 ; dx = -(sqrt(d + eps) / sqrt(c + eps)) * g'
#   w = w + lr * dx ; d = rho * d + (1 - rho) * dx^2
#   rho = 0.9, eps = 1e-6, lr = 1.0, c0 = d0 = 0
#   element 0 (g' = 0.25, -0.125, 0.5):  c = 0.00625, 0.0071875, 0.03146875   d = 9.9984e-7, 1.33454e-6, 3.05568e-6
#   element 1 (g' = -0.5, 1.0, 0.25):    c = 0.025,   0.1225,    0.1165       d = 9.9996e-7, 2.53257e-6, 2.46883e-6
#   step 1, element 0: dx = -(sqrt(1e-6) / sqrt(0.00625 + 1e-6)) * 0.25 = -0.003162025 ; w = 0.996837975
#   step 2, element 0: dx = +(sqrt(9.9984e-7 + 1e-6) / sqrt(0.0071875 + 1e-6)) * 0.125 = 0.002084916 ; w = 0.998922891
CASES['adadelta'] = ({'lr': 1.0, 'rho': 0.9, 'epsilon': 1e-6},
                     [[0.996837975292, -1.99683778558],
                      [0.998922891006, -2.00087833886],
                      [0.994616392194, -2.00225497967]])

# Strict expected failures. Each entry was run and seen to fail; see KNOWN_FAILURES.md.
XFAIL = {
    'sgd_momentum' : 'KNOWN-BUG: the optimizer state is lost between steps and the momentum keyword is ignored (optimizers.py:134, 141-142).',
    'nestrov'      : 'KNOWN-BUG: the velocity is kept on an optimizer object that the layers discard after every step (optimizers.py:468-475).',
    'adam'         : 'KNOWN-BUG: m and v are kept on an optimizer object that the layers discard after every step (optimizers.py:195-199).',
    'adagrad'      : 'KNOWN-BUG: the squared-gradient cache is kept on an optimizer object that the layers discard after every step (optimizers.py:312-313).',
    'adadelta'     : 'KNOWN-BUG: the caches are kept on an optimizer object that the layers discard after every step (optimizers.py:363-367).',
    'adamax'       : 'UNLISTED: Adamax never stores the moment estimates it computes, and its state is also lost between steps (optimizers.py:268-269).',
    'rmsprop'      : 'UNLISTED: RMSprop updates its cache as rho * (cache + (1 - rho)) * g^2 instead of rho * cache + (1 - rho) * g^2 (optimizers.py:422).'
}

PARAMS = [pytest.param(name, id = name,
                       marks = [pytest.mark.xfail(strict = True, reason = XFAIL[name])] if name in XFAIL else [])
          for name in OptimizationFunction._optimizers]


def test_every_optimizer_has_a_case():
    assert sorted(CASES) == sorted(OptimizationFunction._optimizers)


@pytest.mark.parametrize('name', PARAMS)
def test_three_steps(name):
    settings, expected = CASES[name]
    spec               = register_opt(optimizer_name = name, decay_lr = False, **settings)

    weights = np.array(WEIGHTS)
    for step in (1, 2, 3):
        # a new wrapper per step, as the layers build one in every backward pass
        weights = OptimizationFunction(spec).update(weights, np.array(GRADIENTS[step - 1]), 0, step, BATCH_SIZE)

        np.testing.assert_allclose(weights, expected[step - 1], rtol = 1e-9, atol = 0,
                                   err_msg = '{} after step {}'.format(name, step))
