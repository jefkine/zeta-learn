# -*- coding: utf-8 -*-
"""REFAC-008 AC-11 (manual mode, torch against numpy, per component) and AC-12 (gradients on torch: manual against
finite differences, torch engine against manual)."""

import numpy as np
import pytest

import t8common as common

SEED = 5


def activation_names():
    from ztlearn.activations import ActivationFunction
    return sorted(ActivationFunction._functions)


def objective_names():
    from ztlearn.objectives import ObjectiveFunction
    # FEAT-004 section 7: the two names of the sparse objective take integer labels with one axis fewer, so the guard compares the registry without them (FEAT-004 AC-06 covers them)
    # FEAT-016: the two names of the masked sparse objective are left out as well (FEAT-016 AC-06 covers them)
    return sorted(n for n in ObjectiveFunction._functions if n not in ('sparse_categorical_crossentropy', 'scce', 'masked_sparse_categorical_crossentropy', 'masked_scce'))
    return sorted(n for n in ObjectiveFunction._functions if n not in ('sparse_categorical_crossentropy', 'scce'))   # the return below is kept, unchanged, for the lock
    return sorted(ObjectiveFunction._functions)


OBJ_NAMES    = ['svm', 'hinge', 'hinge_loss', 'huber', 'huber_loss', 'kld', 'kullback_leibler_divergence', 'mse', 'mean_squared_error',
                'hld', 'hellinger_distance', 'bce', 'binary_crossentropy', 'cce', 'categorical_crossentropy']
OBJ_NAMES_3D = ['huber', 'huber_loss', 'kld', 'kullback_leibler_divergence', 'mse', 'mean_squared_error', 'hld', 'hellinger_distance',
                'bce', 'binary_crossentropy', 'cce', 'categorical_crossentropy']
ACT_NAMES    = ['elu', 'selu', 'relu', 'tanh', 'linear', 'identity', 'sigmoid', 'softmax', 'softplus', 'leaky_relu', 'elliot_sigmoid']
ACT_NAMES    = ACT_NAMES + ['gelu', 'silu', 'swish']   # FEAT-003 section 7: the three new activation names


def test_ac11_guard_the_registries_are_covered():
    """Guard: the parametrised names are exactly the activation and objective registries."""
    assert set(activation_names()) == set(ACT_NAMES)
    assert set(objective_names()) == set(OBJ_NAMES)


# ------------------------------------------------------------------ AC-11 activations and objectives

@pytest.mark.parametrize('name', ACT_NAMES)
def test_ac11_activation_forward_and_backward_equal_numpy(name):
    """AC-11: each activation forward and backward on torch equals the numpy backend's from the same values (float64)."""
    from ztlearn.activations import ActivationFunction
    rng = np.random.RandomState(31)
    x   = rng.choice([-1., 1.], size = (4, 5)) * rng.uniform(0.15, 2., (4, 5))
    r   = rng.uniform(-1., 1., (4, 5))
    with common.using('numpy', 'float64') as B:
        act = ActivationFunction(name)
        ref = (common.to_np(act.forward(B.asarray(x))), common.to_np(act.backward(B.asarray(x), B.asarray(r))))
    with common.using('torch', 'float64') as B:
        act = ActivationFunction(name)
        out = act.forward(B.asarray(x))
        dx  = act.backward(B.asarray(x), B.asarray(r))
        assert common.is_tensor(out) and common.is_tensor(dx)
        common.assert_close(out, ref[0], label = 'forward')
        common.assert_close(dx, ref[1], label = 'backward')


def _objective_data(three_d):
    rng = np.random.RandomState(33 if three_d else 32)
    if three_d:
        return rng.uniform(0.05, 0.95, (4, 3, 5)), np.eye(5)[rng.randint(0, 5, (4, 3))]
    return rng.uniform(0.05, 0.95, (6, 4)), np.eye(4)[rng.randint(0, 4, 6)]


@pytest.mark.parametrize('three_d, name', [(False, n) for n in OBJ_NAMES] + [(True, n) for n in OBJ_NAMES_3D])
def test_ac11_objective_forward_backward_accuracy_equal_numpy(name, three_d):
    """AC-11: each objective forward, backward and accuracy (2-D, and 3-D where REFAC-006 tests it) on torch equal the numpy
    backend's from the same values (float64)."""
    from ztlearn.objectives import ObjectiveFunction
    p, t = _objective_data(three_d)
    with common.using('numpy', 'float64') as B:
        obj = ObjectiveFunction(name)
        ref = (common.to_np(obj.forward(B.asarray(p), B.asarray(t), 'float64')), common.to_np(obj.backward(B.asarray(p), B.asarray(t), 'float64')),
               common.to_np(obj.accuracy(B.asarray(p), B.asarray(t))))
    with common.using('torch', 'float64') as B:
        obj  = ObjectiveFunction(name)
        loss = obj.forward(B.asarray(p), B.asarray(t), 'float64')
        grad = obj.backward(B.asarray(p), B.asarray(t), 'float64')
        acc  = obj.accuracy(B.asarray(p), B.asarray(t))
        common.assert_close(loss, ref[0], label = 'forward')
        common.assert_close(grad, ref[1], label = 'backward')
        common.assert_close(acc, ref[2], label = 'accuracy')
        assert float(B.mean(loss)) == pytest.approx(float(np.mean(ref[0])), rel = 1e-9, abs = 1e-12)
        assert isinstance(float(acc), float)


# ------------------------------------------------------------------ AC-11 layers

def layer_pass(case, values = None):
    """ with the active backend: build, forward in training, backward, forward in inference. returns numpy results """
    from ztlearn import backend as B
    x     = common.layer_inputs(case)
    layer, values = common.build_layer(case, values)
    B.seed(SEED)
    xin   = B.asarray(x)
    out   = layer.forward(xin, True)
    r     = np.random.RandomState(21).uniform(-1., 1., tuple(B.shape(out)))
    dx    = layer.backward(B.asarray(r))
    infer = layer.forward(xin, False)
    return {'values': values, 'out': common.to_np(out), 'r': r, 'dx': None if dx is None else common.to_np(dx),
            'grads': [None if p.grad is None else common.to_np(p.grad) for p in layer.parameters()],
            'infer': common.to_np(infer), 'buffers': {k: common.to_np(v) for k, v in layer.buffers().items() if v is not None}}


@pytest.mark.parametrize('case', common.LAYER_IDS)
def test_ac11_layer_forward_backward_and_parameter_gradients_equal_numpy(case):
    """AC-11: each layer of L on torch: forward(training = True), the input gradient, the parameter gradients, the inference
    forward and the buffers equal the numpy backend's from the same parameters and inputs, in manual mode, float64."""
    common.set_mode('manual')
    with common.using('numpy', 'float64'):
        ref = layer_pass(case)
    with common.using('torch', 'float64') as B:
        got = layer_pass(case, ref['values'])
        x   = common.layer_inputs(case)
        # the output of a forward on torch is a tensor
        layer, _ = common.build_layer(case, ref['values'])
        assert common.is_tensor(layer.forward(B.asarray(x), True))
    common.assert_close(got['out'], ref['out'], label = 'forward')
    common.assert_close(got['infer'], ref['infer'], label = 'inference forward')
    if ref['dx'] is not None:
        assert got['dx'] is not None
        common.assert_close(got['dx'], ref['dx'], label = 'input gradient')
    assert len(got['grads']) == len(ref['grads'])
    for i, (g, e) in enumerate(zip(got['grads'], ref['grads'])):
        assert (g is None) == (e is None), i
        if e is not None:
            common.assert_close(g, e, label = 'parameter gradient {}'.format(i))
    assert got['buffers'].keys() == ref['buffers'].keys()
    for k in ref['buffers']:
        common.assert_close(got['buffers'][k], ref['buffers'][k], label = 'buffer ' + k)


# ------------------------------------------------------------------ AC-11 optimizers

def optimizer_run(name):
    from ztlearn import backend as B
    from ztlearn.parameter import Parameter
    from ztlearn.optimizers import OptimizationFunction
    rng   = np.random.RandomState(1)
    w0    = rng.randn(5, 4)
    grads = [0.5 * rng.randn(5, 4) for _ in range(3)]
    p     = Parameter(B.asarray(w0, dtype = 'float64'), 'w')
    opt   = OptimizationFunction.resolve(name)
    seen  = []
    for epoch, g in enumerate(grads, start = 1):
        p.grad = B.asarray(g, dtype = 'float64')
        opt.step([p], epoch)
        seen.append(common.to_np(p.value))
    return seen, B


@pytest.mark.parametrize('name', sorted(['sgd', 'adam', 'adamax', 'adagrad', 'rmsprop', 'adadelta', 'sgd_momentum', 'nestrov']))
def test_ac11_optimizer_three_steps_equal_numpy(name):
    """AC-11: each optimizer over 3 steps on torch gives the numpy backend's parameter values after every step (float64)."""
    from ztlearn.optimizers import OptimizationFunction
    assert name in OptimizationFunction._optimizers
    with common.using('numpy', 'float64'):
        ref, _ = optimizer_run(name)
    with common.using('torch', 'float64'):
        got, B = optimizer_run(name)
    for step, (g, e) in enumerate(zip(got, ref)):
        common.assert_close(g, e, label = 'step {}'.format(step + 1))


def test_ac11_guard_optimizer_registry_is_covered():
    """Guard: the optimizer names above are exactly the registry."""
    from ztlearn.optimizers import OptimizationFunction
    assert set(OptimizationFunction._optimizers) == {'sgd', 'adam', 'adamax', 'adagrad', 'rmsprop', 'adadelta', 'sgd_momentum', 'nestrov'}


@pytest.mark.parametrize('name', ['sgd', 'adam', 'adagrad', 'rmsprop'])
def test_ac11_optimizer_keeps_the_float32_dtype_and_tensor_type_on_torch(tb, name):
    """AC-11: an optimizer step on a float32 tensor parameter keeps the tensor float32 and a tensor, with no graph."""
    from ztlearn.parameter import Parameter
    from ztlearn.optimizers import OptimizationFunction
    p = Parameter(tb.asarray(np.ones((3, 2)), dtype = 'float32'), 'w')
    p.grad = tb.asarray(np.full((3, 2), 0.25), dtype = 'float32')
    OptimizationFunction.resolve(name).step([p], 1)
    assert common.is_tensor(p.value) and tb.dtype(p.value) == 'float32' and not p.value.requires_grad
    assert np.all(np.isfinite(common.to_np(p.value)))


# ------------------------------------------------------------------ AC-12

def single_layer_model(case, values):
    """ a Sequential holding only the layer of the case (built on the active backend), compiled with mse, and its data """
    from ztlearn import backend as B
    from ztlearn.dl.models import Sequential
    factory, shape, batch_size, scale, ints = common.layer_cases()[case]
    layer = factory()
    layer.input_shape = shape
    model = Sequential(init_method = 'he_uniform')
    model.add(layer)
    model.compile(loss = 'mean_squared_error', optimizer = 'sgd')
    for p, v in zip(model.parameters(), values):
        p.value[...] = B.asarray(v, dtype = B.dtype(p.value))
    x = B.asarray(common.layer_inputs(case), dtype = 'float64')
    B.seed(SEED)
    out = model.forward(x, True)
    y   = B.asarray(np.random.RandomState(21).uniform(-1., 1., tuple(B.shape(out))), dtype = 'float64')
    return model, x, y


def loss_of(model, x, y):
    from ztlearn import backend as B
    B.seed(SEED)
    return float(B.mean(model.objective.forward(model.forward(x, True), y)))


@pytest.mark.parametrize('case', common.LAYER_IDS)
def test_ac12_layer_manual_gradients_match_finite_differences_and_the_torch_engine(case):
    """AC-12: on torch, float64: for each layer of L the gradients of the manual engine agree with central finite differences
    (1e-5), the input gradient too (float inputs), and the gradients from the torch engine in auto mode agree with the manual
    ones within 1e-9 relative + 1e-12 absolute."""
    from ztlearn import backend as B
    from ztlearn.differentiation import get_engine, ManualEngine
    B.set_backend('torch')
    B.set_floatx('float64')
    common.set_mode('manual')
    values = common.layer_param_values([tuple(p.value.shape) for p in common.build_layer(case)[0].parameters()])
    model, x, y = single_layer_model(case, values)

    B.seed(SEED)
    ManualEngine().gradients(model, model.objective, x, y)
    manual = {p.name: common.to_np(p.grad) for p in model.parameters() if p.grad is not None}
    for p in model.parameters():
        p.grad = None
    for p in model.parameters():
        original = common.to_np(p.value)

        def probe(v, p = p):
            p.value[...] = B.asarray(v, dtype = 'float64')
            return loss_of(model, x, y)

        num = common.fd_grad(probe, original)
        p.value[...] = B.asarray(original, dtype = 'float64')
        assert p.name in manual, p.name
        assert np.allclose(manual[p.name], num, rtol = 1e-5, atol = 1e-5), '{}: max abs diff {:.3g}'.format(p.name, np.max(np.abs(manual[p.name] - num)))

    if not common.layer_cases()[case][4]:
        B.seed(SEED)
        pred = model.forward(x, True)
        dx   = common.to_np(model.backward(model.objective.backward(pred, y)))
        xn   = common.to_np(x)
        num  = common.fd_grad(lambda v: loss_of(model, B.asarray(v, dtype = 'float64'), y), xn)
        assert np.allclose(dx, num, rtol = 1e-5, atol = 1e-5), 'input gradient: max abs diff {:.3g}'.format(np.max(np.abs(dx - num)))
    for p in model.parameters():
        p.grad = None

    common.set_mode('auto')
    engine = get_engine()
    assert not isinstance(engine, ManualEngine)
    B.seed(SEED)
    engine.gradients(model, model.objective, x, y)
    for p in model.parameters():
        assert p.name in manual or p.grad is not None
        if p.name in manual:
            assert common.is_tensor(p.grad) and not p.grad.requires_grad
            common.assert_close(p.grad, manual[p.name], label = p.name)
    engine.release(model)


@pytest.mark.parametrize('name', ACT_NAMES)
def test_ac12_activation_manual_gradient_matches_finite_differences_and_autograd(name):
    """AC-12: on torch, the activation's hand-written backward agrees with finite differences (1e-6) and with the gradient
    torch.autograd gives through the activation's forward within 1e-9 relative + 1e-12 absolute."""
    import torch
    from ztlearn.activations import ActivationFunction
    rng = np.random.RandomState(31)
    x   = rng.choice([-1., 1.], size = (4, 5)) * rng.uniform(0.15, 2., (4, 5))
    r   = rng.uniform(-1., 1., (4, 5))
    with common.using('torch', 'float64') as B:
        common.set_mode('manual')
        act      = ActivationFunction(name)
        manual   = common.to_np(act.backward(B.asarray(x), B.asarray(r)))
        num      = common.fd_grad(lambda a: float(np.sum(common.to_np(act.forward(B.asarray(a))) * r)), x)
        assert np.allclose(manual, num, rtol = 1e-6, atol = 1e-6), np.max(np.abs(manual - num))
        xt = torch.tensor(x, dtype = torch.float64, requires_grad = True)
        torch.sum(act.forward(xt) * torch.tensor(r)).backward()
        common.assert_close(xt.grad, manual, label = 'autograd')


@pytest.mark.parametrize('three_d, name', [(False, n) for n in OBJ_NAMES] + [(True, n) for n in OBJ_NAMES_3D])
def test_ac12_objective_manual_gradient_matches_finite_differences_and_autograd(name, three_d):
    """AC-12: on torch, the objective's hand-written backward agrees with finite differences (1e-6) and with torch.autograd
    through its forward within 1e-9 relative + 1e-12 absolute."""
    import torch
    from ztlearn.objectives import ObjectiveFunction
    p, t = _objective_data(three_d)
    with common.using('torch', 'float64') as B:
        common.set_mode('manual')
        obj    = ObjectiveFunction(name)
        manual = common.to_np(obj.backward(B.asarray(p), B.asarray(t), 'float64'))
        num    = common.fd_grad(lambda a: float(np.sum(common.to_np(obj.forward(B.asarray(a), B.asarray(t), 'float64')))), p)
        assert np.allclose(manual, num, rtol = 1e-6, atol = 1e-6), np.max(np.abs(manual - num))
        pt = torch.tensor(p, dtype = torch.float64, requires_grad = True)
        torch.sum(obj.forward(pt, B.asarray(t), 'float64')).backward()
        common.assert_close(pt.grad, manual, label = 'autograd')
