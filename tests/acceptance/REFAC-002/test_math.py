# -*- coding: utf-8 -*-
"""REFAC-002 acceptance tests: optimizers, activations, objectives (AC-07 .. AC-12)."""

import importlib.util
import math
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location('refac002_helpers', str(HERE / 'helpers.py'))
H     = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(H)

def Parameter(*args, **kwargs):
    """ lazy import so that a missing ztlearn.parameter fails the tests, not the collection """
    from ztlearn.parameter import Parameter as P
    return P(*args, **kwargs)


from ztlearn import optimizers as O
from ztlearn.optimizers import OptimizationFunction, register_opt
from ztlearn.activations import ActivationFunction
from ztlearn import objectives as OB

W0    = [1.0, -2.0]
GRADS = [[0.5, -1.0], [-0.25, 2.0], [1.0, 0.5]]

SETTINGS = {
    'sgd'          : {'lr': 0.1},
    'sgd_momentum' : {'lr': 0.1, 'momentum': 0.9},
    'nestrov'      : {'lr': 0.1, 'momentum': 0.9},
    'adam'         : {'lr': 0.1, 'beta1': 0.9, 'beta2': 0.999, 'epsilon': 1e-8},
    'adamax'       : {'lr': 0.1, 'beta1': 0.9, 'beta2': 0.999, 'epsilon': 1e-8},
    'adagrad'      : {'lr': 0.1, 'epsilon': 1e-8},
    'rmsprop'      : {'lr': 0.1, 'rho': 0.9, 'epsilon': 1e-6},
    'adadelta'     : {'lr': 1.0, 'rho': 0.9, 'epsilon': 1e-6}
}

# hand-derived literals (unchanged from the REFAC-001 expected values, rules of spec section 4.6)
LITERALS = {
    'sgd'          : [[0.95, -1.9], [0.975, -2.1], [0.875, -2.15]],
    'sgd_momentum' : [[0.95, -1.9], [0.93, -2.01], [0.812, -2.159]],
    'nestrov'      : [[0.905, -1.81], [0.912, -2.109], [0.7058, -2.2931]],
    'adam'         : [[0.900000002, -1.900000001],
                      [0.873366298708, -1.93661035347],
                      [0.807555139677, -1.97817547315]]
}


def reference(name, settings, grads, w0):
    """ the rules of spec section 4.6, written out independently (element-wise numpy) """
    lr = settings['lr']
    w  = np.array(w0, dtype = float)
    s  = {}
    out = []
    for t, g in enumerate(grads, start = 1):
        g = np.array(g, dtype = float)
        if name == 'sgd':
            w = w - lr * g
        elif name == 'sgd_momentum':
            mu = settings['momentum']
            v  = mu * s.get('v', 0.0) - lr * g
            s['v'] = v
            w = w + v
        elif name == 'nestrov':
            mu = settings['momentum']
            vp = s.get('v', np.zeros_like(w))
            v  = mu * vp - lr * g
            s['v'] = v
            w = w - mu * vp + (1 + mu) * v
        elif name == 'adam':
            b1, b2, e = settings['beta1'], settings['beta2'], settings['epsilon']
            m = b1 * s.get('m', 0.0) + (1 - b1) * g
            v = b2 * s.get('v', 0.0) + (1 - b2) * g ** 2
            s['m'], s['v'] = m, v
            w = w - lr * (m / (1 - b1 ** t)) / (np.sqrt(v / (1 - b2 ** t)) + e)
        elif name == 'adamax':
            b1, b2, e = settings['beta1'], settings['beta2'], settings['epsilon']
            m = b1 * s.get('m', 0.0) + (1 - b1) * g
            u = np.maximum(b2 * s.get('u', 0.0), np.abs(g))
            s['m'], s['u'] = m, u
            w = w - (lr / (1 - b1 ** t)) * m / (u + e)
        elif name == 'adagrad':
            c = s.get('c', 0.0) + g ** 2
            s['c'] = c
            w = w - lr * g / (np.sqrt(c) + settings['epsilon'])
        elif name == 'rmsprop':
            rho = settings['rho']
            c = rho * s.get('c', 0.0) + (1 - rho) * g ** 2
            s['c'] = c
            w = w - lr * g / (np.sqrt(c) + settings['epsilon'])
        elif name == 'adadelta':
            rho, e = settings['rho'], settings['epsilon']
            c  = rho * s.get('c', 0.0) + (1 - rho) * g ** 2
            d  = s.get('d', 0.0)
            dw = np.sqrt(d + e) / np.sqrt(c + e) * g
            w  = w - lr * dw
            s['c'] = c
            s['d'] = rho * d + (1 - rho) * dw ** 2
        out.append(w.copy())
    return out


def make_opt(name, **extra):
    spec = register_opt(optimizer_name = name, decay_lr = False, **dict(SETTINGS[name], **extra))
    return OptimizationFunction.resolve(spec)


# ------------------------------------------------------------------ AC-07

@pytest.mark.parametrize('name', sorted(SETTINGS))
def test_ac07_three_steps_match_rules(name):
    """AC-07: three consecutive steps on one instance match the spec's update rules within 1e-9."""
    assert sorted(SETTINGS) == sorted(OptimizationFunction._optimizers)
    expected = reference(name, SETTINGS[name], GRADS, W0)
    opt = make_opt(name)
    p   = Parameter(np.array(W0), 'w')
    for step, g in enumerate(GRADS):
        p.grad = np.array(g)
        opt.step([p], 0)
        np.testing.assert_allclose(p.value, expected[step], rtol = 1e-9, atol = 1e-9,
                                   err_msg = '{} step {}'.format(name, step + 1))


@pytest.mark.parametrize('name', sorted(LITERALS))
def test_ac07_three_steps_match_hand_computed_literals(name):
    """AC-07: sgd, sgd_momentum, nestrov, adam against hand-computed literal values."""
    opt = make_opt(name)
    p   = Parameter(np.array(W0), 'w')
    for step, g in enumerate(GRADS):
        p.grad = np.array(g)
        opt.step([p], 0)
        np.testing.assert_allclose(p.value, LITERALS[name][step], rtol = 0, atol = 1e-9)


def test_ac07_adam_constant_gradient_example():
    """AC-07 / section 5: Adam, lr 0.1, g 0.5, w 1.0 gives 0.9, 0.8, 0.7."""
    opt = make_opt('adam')
    p   = Parameter(np.array([1.0]), 'w')
    for expected in (0.9, 0.8, 0.7):
        p.grad = np.array([0.5])
        opt.step([p], 0)
        assert abs(p.value[0] - expected) < 1e-6


def test_ac07_no_batch_size_division():
    """AC-07 / FR-06: no optimizer divides by a batch size; step takes only parameters and epoch."""
    opt = make_opt('adagrad')
    p   = Parameter(np.array([1.0]), 'w')
    p.grad = np.array([2.0])
    opt.step([p], 0)
    c = 4.0
    assert abs(p.value[0] - (1.0 - 0.1 * 2.0 / (math.sqrt(c) + 1e-8))) < 1e-9


# ------------------------------------------------------------------ AC-08

def test_ac08_state_is_per_parameter_name():
    """AC-08: two parameters stepped together each follow the values they follow alone."""
    ga = [[0.5, -1.0], [-0.25, 2.0], [1.0, 0.5]]
    gb = [[2.0, 0.1], [0.3, -0.3], [-1.5, 0.7]]
    both = make_opt('adam')
    pa, pb = Parameter(np.array(W0), 'a'), Parameter(np.array([0.5, 0.25]), 'b')
    alone_a, alone_b = make_opt('adam'), make_opt('adam')
    qa, qb = Parameter(np.array(W0), 'a'), Parameter(np.array([0.5, 0.25]), 'b')
    for i in range(3):
        pa.grad, pb.grad = np.array(ga[i]), np.array(gb[i])
        both.step([pa, pb], 0)
        qa.grad = np.array(ga[i]); alone_a.step([qa], 0)
        qb.grad = np.array(gb[i]); alone_b.step([qb], 0)
        assert np.allclose(pa.value, qa.value, rtol = 0, atol = 1e-12)
        assert np.allclose(pb.value, qb.value, rtol = 0, atol = 1e-12)


def test_ac08_frozen_and_gradless_parameters_are_skipped_then_start_fresh():
    """AC-08: frozen / grad None keeps value; after unfreezing the first update uses t = 1, zero state."""
    opt    = make_opt('adam')
    live   = Parameter(np.array([1.0]), 'live')
    frozen = Parameter(np.array([1.0]), 'frozen', trainable = False)
    nograd = Parameter(np.array([1.0]), 'nograd')
    for _ in range(3):
        live.grad, frozen.grad, nograd.grad = np.array([0.5]), np.array([0.5]), None
        opt.step([live, frozen, nograd], 0)
    assert frozen.value[0] == 1.0 and nograd.value[0] == 1.0
    assert live.value[0] != 1.0
    # unfreeze: first update equals the first update of a fresh optimizer
    frozen.trainable = True
    frozen.grad = np.array([0.5])
    opt.step([frozen], 0)
    fresh = make_opt('adam')
    ref   = Parameter(np.array([1.0]), 'frozen')
    ref.grad = np.array([0.5])
    fresh.step([ref], 0)
    assert np.allclose(frozen.value, ref.value, rtol = 0, atol = 1e-12)
    # and the same for a parameter whose gradient was missing so far
    nograd.grad = np.array([-0.4])
    opt.step([nograd], 0)
    ref2 = Parameter(np.array([1.0]), 'nograd')
    ref2.grad = np.array([-0.4])
    make_opt('adam').step([ref2], 0)
    assert np.allclose(nograd.value, ref2.value, rtol = 0, atol = 1e-12)


@pytest.mark.parametrize('name', sorted(SETTINGS))
def test_ac08_step_leaves_grad_unchanged(name):
    """AC-08: step does not modify p.grad."""
    opt = make_opt(name)
    p   = Parameter(np.array(W0), 'w')
    g   = np.array([0.5, -1.0])
    p.grad = g.copy()
    opt.step([p], 0)
    assert np.array_equal(p.grad, g)


def test_ac08_empty_parameter_list_is_noop():
    """Section 8: step on an empty list is a no-op."""
    make_opt('sgd').step([], 0)


# ------------------------------------------------------------------ AC-09

def test_ac09_duplicate_names_raise_and_change_nothing():
    """AC-09: duplicate parameter names raise ValueError; no value changes."""
    opt = make_opt('adam')
    a, b = Parameter(np.array([1.0]), 'dup'), Parameter(np.array([2.0]), 'dup')
    a.grad, b.grad = np.array([0.5]), np.array([0.5])
    with pytest.raises(ValueError):
        opt.step([a, b], 0)
    assert a.value[0] == 1.0 and b.value[0] == 2.0


def test_ac09_shape_mismatch_raises_and_changes_nothing():
    """AC-09: a gradient of the wrong shape raises ValueError; nothing is updated, state untouched."""
    opt = make_opt('adam')
    ok, bad = Parameter(np.array([1.0, 1.0]), 'ok'), Parameter(np.array([1.0, 1.0]), 'bad')
    ok.grad, bad.grad = np.array([0.5, 0.5]), np.array([0.5, 0.5, 0.5])
    with pytest.raises(ValueError):
        opt.step([ok, bad], 0)
    assert np.array_equal(ok.value, [1.0, 1.0]) and np.array_equal(bad.value, [1.0, 1.0])
    # the failed call left no state behind: the next valid step is a first step
    bad.grad = np.array([0.5, 0.5])
    opt.step([ok, bad], 0)
    ref = Parameter(np.array([1.0, 1.0]), 'ok'); ref.grad = np.array([0.5, 0.5])
    make_opt('adam').step([ref], 0)
    assert np.allclose(ok.value, ref.value, rtol = 0, atol = 1e-12)


# ------------------------------------------------------------------ AC-10

def test_ac10_momentum_keyword_is_kept():
    """AC-10: the momentum keyword is stored; defaults stay 0.1 and 0.9."""
    assert O.SGDMomentum(momentum = 0.9).momentum == 0.9
    assert O.SGDMomentum(momentum = 0.3).momentum == 0.3
    assert O.NesterovAcceleratedGradient(momentum = 0.5).momentum == 0.5
    assert O.SGDMomentum().momentum == 0.1
    assert O.NesterovAcceleratedGradient().momentum == 0.9


def test_ac10_resolve_instance_is_returned_as_is():
    """AC-10: an Optimizer instance is returned unchanged (no copy)."""
    o = O.Adam(lr = 0.01)
    assert OptimizationFunction.resolve(o) is o


@pytest.mark.parametrize('name', sorted(SETTINGS))
def test_ac10_resolve_registry_name_gives_new_instance(name):
    """AC-10: a registry name gives a new instance of the right class each time."""
    cls = OptimizationFunction._optimizers[name]
    a, b = OptimizationFunction.resolve(name), OptimizationFunction.resolve(name)
    assert type(a) is cls and type(b) is cls and a is not b


def test_ac10_resolve_register_opt_dict_uses_settings():
    """AC-10: a register_opt dict gives a new instance with those settings."""
    spec = register_opt(optimizer_name = 'adam', lr = 0.123)
    a, b = OptimizationFunction.resolve(spec), OptimizationFunction.resolve(spec)
    assert type(a) is O.Adam and a.lr == 0.123 and a is not b
    m = OptimizationFunction.resolve(register_opt(optimizer_name = 'sgd_momentum', lr = 0.2, momentum = 0.7))
    assert type(m) is O.SGDMomentum and m.momentum == 0.7


@pytest.mark.parametrize('spec', [{}, None])
def test_ac10_resolve_empty_gives_default_sgd(spec):
    """AC-10: {} and None give a default SGD."""
    assert type(OptimizationFunction.resolve(spec)) is O.SGD


def test_ac10_resolve_unknown_name_raises():
    """AC-10: an unknown name raises."""
    with pytest.raises(Exception) as exc:
        OptimizationFunction.resolve('no_such_optimizer')
    assert not isinstance(exc.value, AttributeError), 'resolve does not exist yet'


def test_ac10_wrapper_call_removed():
    """Section 4.6: OptimizationFunction(spec) as a wrapper is removed."""
    with pytest.raises(TypeError):
        OptimizationFunction('sgd')


@pytest.mark.parametrize('spec', [
    register_opt(optimizer_name = 'sgd', lr = 0.1),
    register_opt(optimizer_name = 'sgd', lr = 0.1, decay_lr = False),
    register_opt(optimizer_name = 'adam', lr = 0.001, decay_lr = True, decay_func = 'inverse', decay_rate = 0.01)])
@pytest.mark.parametrize('epoch', [0, 1, 5, 40])
def test_ac10_learning_rate_is_python_float(spec, epoch):
    """AC-10: get_learning_rate returns a Python float."""
    lr = OptimizationFunction.resolve(spec).get_learning_rate(epoch)
    assert type(lr) is float


# ------------------------------------------------------------------ AC-11

def _act_input(shape = (3, 4), seed = 1):
    rng = np.random.RandomState(seed)
    x   = rng.uniform(0.2, 2.0, shape) * rng.choice([-1.0, 1.0], shape)
    return x


@pytest.mark.parametrize('name', sorted(ActivationFunction._functions))
def test_ac11_backward_matches_finite_differences(name):
    """AC-11: backward(x, grad) equals the finite-difference gradient of sum(forward(x) * grad)."""
    act  = ActivationFunction(name)
    x    = _act_input()
    grad = np.random.RandomState(2).uniform(-1, 1, x.shape)
    analytic = np.array(act.backward(x, grad))
    assert analytic.shape == x.shape
    xp = x.copy()
    num = H.numeric_grad(lambda: float(np.sum(np.asarray(act.forward(xp)) * grad)), xp)
    assert np.allclose(analytic, num, rtol = 1e-5, atol = 1e-5), name


def test_ac11_softplus_does_not_raise():
    """AC-11: softplus backward no longer raises and its derivative is the logistic sigmoid."""
    act = ActivationFunction('softplus')
    x   = _act_input()
    g   = np.ones_like(x)
    assert np.allclose(act.backward(x, g), 1.0 / (1.0 + np.exp(-x)))


@pytest.mark.parametrize('name', ['linear', 'identity'])
def test_ac11_linear_derivative_is_one(name):
    """Section 4.4: linear and identity have derivative 1."""
    act = ActivationFunction(name)
    x   = _act_input()
    g   = np.random.RandomState(4).randn(*x.shape)
    assert np.allclose(act.backward(x, g), g)


def test_ac11_softmax_uses_jacobian_over_last_axis():
    """Section 4.4: softmax backward = s * (grad - sum(grad * s, -1, keepdims))."""
    act = ActivationFunction('softmax')
    x   = _act_input((3, 5))
    g   = np.random.RandomState(5).randn(3, 5)
    e   = np.exp(x - x.max(axis = -1, keepdims = True))
    s   = e / e.sum(axis = -1, keepdims = True)
    assert np.allclose(act.backward(x, g), s * (g - np.sum(g * s, axis = -1, keepdims = True)))


# ------------------------------------------------------------------ AC-12

REGISTRY = {'MeanSquaredError': 'mse', 'HellingerDistance': 'hld', 'HingeLoss': 'hinge',
            'BinaryCrossEntropy': 'bce', 'CategoricalCrossEntropy': 'cce', 'KLDivergence': 'kld',
            'HuberLoss': 'huber'}
assert all(OB.ObjectiveFunction._functions[v].__name__ == k for k, v in REGISTRY.items())
OBJECTIVES = ['MeanSquaredError', 'HellingerDistance', 'HingeLoss', 'BinaryCrossEntropy',
              'CategoricalCrossEntropy', 'KLDivergence', 'HuberLoss']


def objective_data(name, seed = 3):
    rng = np.random.RandomState(seed)
    N, K = 4, 3
    if name in ('CategoricalCrossEntropy', 'KLDivergence', 'HellingerDistance'):
        p = rng.uniform(0.1, 1.0, (N, K)); p /= p.sum(axis = 1, keepdims = True)
        if name == 'CategoricalCrossEntropy':
            t = np.eye(K)[rng.randint(0, K, N)]
        else:
            t = rng.uniform(0.1, 1.0, (N, K)); t /= t.sum(axis = 1, keepdims = True)
    elif name == 'BinaryCrossEntropy':
        p = rng.uniform(0.1, 0.9, (N, K))
        t = rng.randint(0, 2, (N, K)).astype(float)
    elif name == 'HingeLoss':
        p = rng.uniform(-2, 2, (N, K))
        t = np.eye(K)[rng.randint(0, K, N)]
    else:
        p = rng.uniform(-2, 2, (N, K))
        t = rng.uniform(-2, 2, (N, K))
    return p, t


@pytest.mark.parametrize('name', OBJECTIVES)
def test_ac12_backward_matches_finite_differences(name):
    """AC-12: forward is a scalar; backward equals d forward / d predictions, shaped like them."""
    obj  = OB.ObjectiveFunction(REGISTRY[name])
    p, t = objective_data(name)
    val  = obj.forward(p, t)
    assert np.ndim(val) == 0 and np.isfinite(val)
    analytic = np.array(obj.backward(p, t))
    assert analytic.shape == p.shape
    pp  = p.copy()
    num = H.numeric_grad(lambda: float(obj.forward(pp, t)), pp)
    assert np.allclose(analytic, num, rtol = 1e-5, atol = 1e-5), name


def test_ac12_categorical_crossentropy_values():
    """AC-12: CCE forward = mean_n(-sum_k t log p); backward = -t / (N p)."""
    p = np.array([[0.7, 0.2, 0.1], [0.1, 0.1, 0.8]])
    t = np.array([[1., 0., 0.], [0., 0., 1.]])
    obj = OB.ObjectiveFunction('cce')
    assert abs(obj.forward(p, t) - (-(math.log(0.7) + math.log(0.8)) / 2.0)) < 1e-12
    assert np.allclose(obj.backward(p, t), -t / (2 * p))


def test_ac12_binary_crossentropy_values():
    """AC-12: BCE forward = mean_n sum_k -(t log p + (1-t) log(1-p))."""
    p = np.array([[0.9, 0.2], [0.4, 0.7]])
    t = np.array([[1., 0.], [0., 1.]])
    expected = ((-math.log(0.9) - math.log(0.8)) + (-math.log(0.6) - math.log(0.7))) / 2.0
    assert abs(OB.ObjectiveFunction('bce').forward(p, t) - expected) < 1e-12


def test_ac12_hinge_loss_values():
    """AC-12: hinge forward = mean_n sum_{j != y} max(0, p_j - p_y + 1)."""
    p = np.array([[1.0, 1.5, -1.0], [0.5, 3.0, 2.8]])
    t = np.array([[1., 0., 0.], [0., 0., 1.]])
    # sample 0 (y=0): max(0, 1.5-1+1) + max(0, -1-1+1) = 1.5 ; sample 1 (y=2): 0 + 1.2
    assert abs(OB.ObjectiveFunction('hinge').forward(p, t) - 1.35) < 1e-12


def test_ac12_softmax_cce_composition_gives_p_minus_t_over_n():
    """Section 4.5: softmax followed by CCE gives (p - t) / N at the logits."""
    rng = np.random.RandomState(9)
    z   = rng.randn(4, 3)
    t   = np.eye(3)[[0, 2, 1, 1]]
    soft = ActivationFunction('softmax')
    s    = np.asarray(soft.forward(z))
    d    = soft.backward(z, OB.ObjectiveFunction('cce').backward(s, t))
    assert np.allclose(d, (s - t) / 4.0)
