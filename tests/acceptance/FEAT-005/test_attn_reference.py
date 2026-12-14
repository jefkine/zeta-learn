# -*- coding: utf-8 -*-
"""FEAT-005 controls of the references themselves (no library layer is used): the loop reference reproduces hand-computed values, its
weights sum to 1 and are 0 where masked, its closed-form gradient agrees with central differences of its own forward pass, with one
head the multi-head reference is the single-head one followed by a projection, and it has the structural properties of section 8."""

import math

import numpy as np
import pytest

import f5common as common


def params_for(kind, d, units = None, seed = 5):
    rng = np.random.RandomState(seed)
    out = {}
    names = ['query', 'key', 'value'] + (['output'] if kind == 'mha' else [])
    for n in names:
        cols = (units or d) if kind == 'attn' and n != 'output' else d
        out[n + '/weights'] = rng.uniform(-0.8, 0.8, (d, cols))
        out[n + '/bias']    = rng.uniform(-0.8, 0.8, (1, cols))
    return out


def test_control_the_reference_reproduces_a_hand_computed_case():
    """Control: Ref of Attention with D = 1, kernels [[1]], biases 0, x = [1, 2]: y = [1 + s(1), 1 + s(2)] (s = logistic: 0.7310585786300049, 0.8807970779778823); causal y = [1, 1 + s(2)]."""
    s1, s2 = 0.7310585786300049, 0.8807970779778823
    p = {n + '/weights': np.array([[1.0]]) for n in ('query', 'key', 'value')}
    p.update({n + '/bias': np.array([[0.0]]) for n in ('query', 'key', 'value')})
    x = np.array([[[1.0], [2.0]]])
    y, w = common.Ref('attn', p, 1, False).forward(x)
    assert abs(y[0, 0, 0] - (1 + s1)) < 1e-12 and abs(y[0, 1, 0] - (1 + s2)) < 1e-12
    assert abs(w[0, 0, 1] - s1) < 1e-12 and abs(w[0, 1, 1] - s2) < 1e-12
    y, w = common.Ref('attn', p, 1, True).forward(x)
    assert y[0, 0, 0] == 1.0 and abs(y[0, 1, 0] - (1 + s2)) < 1e-12
    assert w[0, 0, 1] == 0.0 and w[0, 0, 0] == 1.0


def test_control_the_reference_is_a_two_key_softmax_by_hand():
    """Control: for scores (0, ln 3) the weights are 1/4 and 3/4 (D = 1, query = x_i, key = ln(3) / x_i is not used: a direct head_forward call with Q = [1, 1], K = [0, ln 3])."""
    Q = np.array([[[1.0], [1.0]]])
    K = np.array([[[0.0], [math.log(3.0)]]])
    V = np.array([[[4.0], [8.0]]])
    A, O = common.head_forward(Q, K, V, False)
    assert abs(A[0, 0, 0] - 0.25) < 1e-12 and abs(A[0, 0, 1] - 0.75) < 1e-12
    assert abs(O[0, 0, 0] - 7.0) < 1e-12


@pytest.mark.parametrize('causal', [False, True])
@pytest.mark.parametrize('kind, heads', [('attn', 1), ('mha', 1), ('mha', 2)])
def test_control_reference_weights_sum_to_one_and_are_zero_where_masked(kind, heads, causal):
    """Control: the reference weights are non-negative, rows sum to 1 and, causal, the strict upper triangle is exactly 0."""
    p = params_for(kind, 4)
    _, w = common.Ref(kind, p, heads, causal).forward(common.gaussian((2, 5, 4), 3))
    assert np.all(w >= 0) and np.allclose(w.sum(axis = -1), 1.0, atol = 1e-14, rtol = 0)
    if causal:
        assert np.all(w[..., np.triu(np.ones((5, 5), dtype = bool), 1)] == 0.0)


@pytest.mark.parametrize('causal', [False, True])
@pytest.mark.parametrize('kind, heads, units', [('attn', 1, None), ('attn', 1, 2), ('mha', 2, None), ('mha', 4, None)])
def test_control_reference_gradients_equal_central_differences_of_the_reference(kind, heads, units, causal):
    """Control: the closed-form backward of the reference (input gradient and every parameter gradient) equals central differences of the reference's own forward pass within 1e-6."""
    d = 4
    p = params_for(kind, d, units)
    x = common.gaussian((2, 3, d), 4)
    out_d = units or d
    r = common.gaussian((2, 3, out_d), 5)
    ref = common.Ref(kind, p, heads, causal)
    dx, grads = ref.backward(x, r)
    f = lambda v: float(np.sum(common.Ref(kind, p, heads, causal).forward(v)[0] * r))
    common.assert_close(dx, common.fd_grad(f, x), 1e-6, 'dx')
    assert sorted(grads) == sorted(p)
    for name, g in grads.items():
        def probe(v, name = name):
            q = dict(p)
            q[name] = v
            return float(np.sum(common.Ref(kind, q, heads, causal).forward(x)[0] * r))
        common.assert_close(g, common.fd_grad(probe, p[name]), 1e-6, name)


@pytest.mark.parametrize('causal', [False, True])
def test_control_one_head_multi_head_is_single_head_followed_by_a_projection(causal):
    """Control: Ref('mha', h = 1) equals Ref('attn') followed by the dense reference with the output kernel."""
    p = params_for('mha', 4)
    x = common.gaussian((2, 5, 4), 6)
    y_m, w_m = common.Ref('mha', p, 1, causal).forward(x)
    y_a, w_a = common.Ref('attn', {k: v for k, v in p.items() if not k.startswith('output')}, 1, causal).forward(x)
    common.assert_close(y_m, common.dense_forward_ref(y_a, p['output/weights'], p['output/bias']), 1e-13, 'y')
    common.assert_close(w_m[:, 0], w_a, 1e-13, 'weights')


def test_control_the_reference_is_permutation_equivariant_and_causal():
    """Control: the non-causal reference permutes its output with the time axis; the causal reference gives, at positions up to t, outputs that do not depend on later inputs."""
    p = params_for('mha', 4)
    x = common.gaussian((2, 5, 4), 7)
    perm = [3, 0, 4, 1, 2]
    y, _ = common.Ref('mha', p, 2, False).forward(x)
    yp, _ = common.Ref('mha', p, 2, False).forward(x[:, perm])
    common.assert_close(yp, y[:, perm], 1e-13, 'equivariance')
    x2 = x.copy()
    x2[:, 3:] = common.gaussian((2, 2, 4), 8)
    yc, _ = common.Ref('mha', p, 2, True).forward(x)
    yc2, _ = common.Ref('mha', p, 2, True).forward(x2)
    assert np.array_equal(yc[:, :3], yc2[:, :3]) and not np.allclose(yc[:, 3:], yc2[:, 3:])


def test_control_scaled_inputs_give_nearly_one_hot_reference_weights():
    """Control (premise of the numerical-safety tests): with the inputs of section 8 scaled by 1000 every reference row has a weight of at least 0.99."""
    p = params_for('attn', 4)
    _, w = common.Ref('attn', p, 1, False).forward(common.gaussian((2, 5, 4), 87, 1000.0))
    assert np.all(w.max(axis = -1) >= 0.99)


def test_control_the_task_of_ac12_cannot_be_solved_by_one_position():
    """Control: on the data of AC-12 the best one-position rule is far below 0.9, labels are monotone in t and both classes occur."""
    x, y = common.task_data(common.EVAL_N, 72)
    assert np.all(np.diff(y, axis = 1) >= 0)
    assert 0.2 < y.mean() < 0.8
    best = common.one_position_best(x, y)
    assert 0.5 < best < 0.8, best


def test_control_one_position_best_is_exact_on_a_tiny_case():
    """Control: the one-position rule helper gives 1.0 on a task a single position solves (label = token at the same position is marked) and 0.5 for labels independent of every token."""
    x = np.array([[0, 5], [1, 5], [5, 0], [5, 1]] * 2, dtype = np.int64)
    y = (x == common.MARK).astype(np.int64)
    assert common.one_position_best(x, y) == 1.0
    rng = np.random.RandomState(0)
    x2 = np.zeros((8, 2), dtype = np.int64)
    y2 = np.array([[0, 0]] * 4 + [[1, 1]] * 4, dtype = np.int64)
    assert common.one_position_best(x2, y2) == 0.5
