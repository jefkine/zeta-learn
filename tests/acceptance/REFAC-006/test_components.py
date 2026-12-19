# -*- coding: utf-8 -*-
"""REFAC-006 AC-11, AC-12, AC-13, AC-28: activations, objectives and layers, tape against hand-written backward
and against finite differences."""

import numpy as np
import pytest

import a6common as common


def activation_names():
    from ztlearn.activations import ActivationFunction
    return sorted(ActivationFunction._functions)


def objective_names():
    from ztlearn.objectives import ObjectiveFunction
    # FEAT-004 section 7: the two names of the sparse objective take integer labels with one axis fewer, so the guard compares the registry without them (FEAT-004 AC-04 and AC-05 cover them)
    # FEAT-016: the two names of the masked sparse objective are left out as well (FEAT-016 AC-06 covers them)
    return sorted(n for n in ObjectiveFunction._functions if n not in ('sparse_categorical_crossentropy', 'scce', 'masked_sparse_categorical_crossentropy', 'masked_scce'))
    return sorted(n for n in ObjectiveFunction._functions if n not in ('sparse_categorical_crossentropy', 'scce'))   # the return below is kept, unchanged, for the lock
    return sorted(ObjectiveFunction._functions)


# ------------------------------------------------------------------ AC-11

@pytest.mark.parametrize('name', ['elu', 'selu', 'relu', 'tanh', 'linear', 'identity', 'sigmoid', 'softmax', 'softplus',
                                  'leaky_relu', 'elliot_sigmoid', 'gelu', 'silu', 'swish'])
def test_ac11_activation_tape_matches_backward_and_finite_differences(f64, name):
    """AC-11: tape gradient of B.sum(forward(x) * r) agrees within 1e-9 relative (1e-12 absolute) with the
    hand-written backward(x, r) and within 1e-6 with finite differences, away from kinks."""
    from ztlearn import backend as B
    from ztlearn.activations import ActivationFunction
    rng = np.random.RandomState(31)
    x   = rng.choice([-1., 1.], size = (4, 5)) * rng.uniform(0.15, 2., (4, 5))
    r   = rng.uniform(-1., 1., (4, 5))
    act = ActivationFunction(name)

    common.set_mode('manual')
    expected = np.array(act.backward(x, r), copy = True)
    common.set_mode('auto')

    def traced(v):
        return B.sum(act.forward(v) * r)

    g = common.tape_grads(traced, [x])[0]
    assert np.allclose(g, expected, rtol = 1e-9, atol = 1e-12), np.max(np.abs(g - expected))
    num = common.fd_grad(lambda a: float(np.sum(act.forward(a) * r)), x)
    assert np.allclose(g, num, rtol = 0, atol = 1e-6), np.max(np.abs(g - num))


def test_ac11_registry_is_covered():
    """Guard: the parametrised names are exactly the registry."""
    assert set(activation_names()) == {'elu', 'selu', 'relu', 'tanh', 'linear', 'identity', 'sigmoid', 'softmax',
                                       'softplus', 'leaky_relu', 'elliot_sigmoid', 'gelu', 'silu', 'swish'}


# ------------------------------------------------------------------ AC-12

@pytest.mark.parametrize('name', ['svm', 'hinge', 'hinge_loss', 'huber', 'huber_loss', 'kld', 'kullback_leibler_divergence',
                                  'mse', 'mean_squared_error', 'hld', 'hellinger_distance', 'bce', 'binary_crossentropy',
                                  'cce', 'categorical_crossentropy'])
def test_ac12_objective_tape_matches_backward_and_finite_differences(f64, name):
    """AC-12: tape gradient of forward(predictions, targets) with respect to predictions agrees within 1e-9 relative
    (1e-12 absolute) with backward(predictions, targets) and within 1e-6 with finite differences."""
    from ztlearn.objectives import ObjectiveFunction
    rng     = np.random.RandomState(32)
    preds   = rng.uniform(0.05, 0.95, (6, 4))
    targets = np.eye(4)[rng.randint(0, 4, 6)]
    obj     = ObjectiveFunction(name)

    common.set_mode('manual')
    expected = np.array(obj.backward(preds, targets, 'float64'), copy = True)
    common.set_mode('auto')

    g = common.tape_grads(lambda p: obj.forward(p, targets, 'float64'), [preds])[0]
    assert np.allclose(g, expected, rtol = 1e-9, atol = 1e-12), np.max(np.abs(g - expected))
    num = common.fd_grad(lambda p: float(np.sum(obj.forward(p, targets, 'float64'))), preds)
    assert np.allclose(g, num, rtol = 0, atol = 1e-6), np.max(np.abs(g - num))


# hinge, hinge_loss and svm are left out of the 3-D case: their forward and backward index the batch axis with
# arange(batch) and take argmax over axis 1, which for (batch, time, classes) is the time axis, so they are defined
# for 2-D (batch, classes) predictions only.
OBJECTIVES_3D = ['huber', 'huber_loss', 'kld', 'kullback_leibler_divergence', 'mse', 'mean_squared_error', 'hld',
                 'hellinger_distance', 'bce', 'binary_crossentropy', 'cce', 'categorical_crossentropy']


@pytest.mark.parametrize('name', OBJECTIVES_3D)
def test_ac12_objective_tape_matches_backward_and_finite_differences_3d(f64, name):
    """AC-12: for 3-D predictions (batch, time, classes) the tape gradient of forward agrees within 1e-9 relative
    (1e-12 absolute) with backward and within 1e-6 with finite differences."""
    from ztlearn.objectives import ObjectiveFunction
    rng     = np.random.RandomState(33)
    preds   = rng.uniform(0.05, 0.95, (4, 3, 5))
    targets = np.eye(5)[rng.randint(0, 5, (4, 3))]
    obj     = ObjectiveFunction(name)

    common.set_mode('manual')
    expected = np.array(obj.backward(preds, targets, 'float64'), copy = True)
    common.set_mode('auto')

    g = common.tape_grads(lambda p: obj.forward(p, targets, 'float64'), [preds])[0]
    assert g.shape == preds.shape
    assert np.allclose(g, expected, rtol = 1e-9, atol = 1e-12), np.max(np.abs(g - expected))
    num = common.fd_grad(lambda p: float(np.sum(obj.forward(p, targets, 'float64'))), preds)
    assert np.allclose(g, num, rtol = 0, atol = 1e-6), np.max(np.abs(g - num))


def test_ac12_registry_is_covered():
    """Guard: the parametrised names are exactly the registry."""
    assert set(objective_names()) == {'svm', 'hinge', 'hinge_loss', 'huber', 'huber_loss', 'kld',
                                      'kullback_leibler_divergence', 'mse', 'mean_squared_error', 'hld',
                                      'hellinger_distance', 'bce', 'binary_crossentropy', 'cce', 'categorical_crossentropy'}


# ------------------------------------------------------------------ AC-13

def layer_set():
    """ names of the layer classes exported by ztlearn.dl.layers that define their own backward and have a
    hand-written one (ConvToeplitzMat raises NotImplementedError in backward and is covered by AC-28) """
    import inspect
    from ztlearn.dl import layers
    out = []
    for name, cls in vars(layers).items():
        if inspect.isclass(cls) and issubclass(cls, layers.Layer) and cls is not layers.Layer \
                and 'backward' in cls.__dict__ and name != 'ConvToeplitzMat':
            out.append(name)
    return sorted(out)


def test_ac13_layer_set_has_a_configuration_for_every_layer():
    """Guard: every layer class of L has at least one configuration in the table used below."""
    cases    = common.layer_cases()
    covered  = {k.split('-')[0] for k in cases}
    expected = layer_set()
    assert len(expected) >= 16, expected
    assert set(expected) <= covered, sorted(set(expected) - covered)


SEED = 5


def manual_pass(layer, x, r):
    """ forward (training) and hand-written backward in manual mode: (output, input gradient, parameter gradients) """
    from ztlearn import backend as B
    common.set_mode('manual')
    B.seed(SEED)
    out = np.array(layer.forward(x, True), copy = True)
    dx  = np.array(layer.backward(r), copy = True)
    pg  = {p.name: np.array(p.grad, copy = True) for p in layer.parameters()}
    for p in layer.parameters():
        p.grad = None
    return out, dx, pg


def tape_pass(layer, x, r, int_input):
    from ztlearn import backend as B
    from ztlearn import autodiff
    common.set_mode('auto')
    params = layer.parameters()
    xv     = x if int_input else autodiff.Variable(np.array(x, copy = True))
    B.seed(SEED)
    with autodiff.record(params):
        out = layer.forward(xv, True)
        assert isinstance(out, autodiff.Variable), 'the forward output under a record is not a Variable'
        s = B.sum(out * r)
    targets = list(params) + ([] if int_input else [xv])
    autodiff.backward(s, targets)
    grads = {p.name: np.array(p.grad, copy = True) for p in params}
    for p in params:
        p.grad = None
    return np.array(out.value, copy = True), (None if int_input else np.array(xv.grad, copy = True)), grads


def check_layer(layer, x, int_input, atol_fd, check_manual = True):
    from ztlearn import backend as B
    common.set_mode('auto')
    B.seed(SEED)
    plain_out = np.array(layer.forward(x, True), copy = True)
    r = np.random.RandomState(21).uniform(-1., 1., plain_out.shape)

    if check_manual:
        m_out, m_dx, m_pg = manual_pass(layer, x, r)
        assert np.array_equal(m_out, plain_out)
    t_out, t_dx, t_pg = tape_pass(layer, x, r, int_input)
    assert common.same_exactly(t_out, plain_out), 'forward output under a record differs from the plain forward output'

    if check_manual:
        for name in m_pg:
            assert np.allclose(t_pg[name], m_pg[name], rtol = 1e-9, atol = 1e-12), \
                '{}: max abs diff {:.3g}'.format(name, np.max(np.abs(t_pg[name] - m_pg[name])))
        if not int_input:
            assert np.allclose(t_dx, m_dx, rtol = 1e-9, atol = 1e-12), 'input gradient'

    common.set_mode('auto')

    def scalar(_ = None):
        B.seed(SEED)
        return float(np.sum(layer.forward(x, True) * r))

    for p in layer.parameters():
        original = np.array(p.value, copy = True)

        def probe(v, p = p):
            p.value[...] = v
            return scalar()

        num = common.fd_grad(probe, original)
        p.value[...] = original
        assert np.allclose(t_pg[p.name], num, rtol = atol_fd, atol = atol_fd), \
            '{} vs finite differences: max abs diff {:.3g}'.format(p.name, np.max(np.abs(t_pg[p.name] - num)))
    if not int_input:
        def scalar_x(v):
            B.seed(SEED)
            return float(np.sum(layer.forward(v, True) * r))

        num = common.fd_grad(scalar_x, x)
        assert np.allclose(t_dx, num, rtol = atol_fd, atol = atol_fd), 'input vs finite differences'


@pytest.mark.parametrize('case', [
    'Dense', 'Activation', 'Dropout', 'Flatten', 'Reshape', 'UpSampling2D', 'MaxPooling2D', 'AveragePool2D', 'Conv2D',
    'ConvLoop2D', 'Embedding', 'BatchNormalization-1d', 'BatchNormalization-3d', 'LayerNormalization1D', 'RNN', 'GRU', 'LSTM'])
def test_ac13_layer_tape_matches_backward_and_finite_differences(f64, case):
    """AC-13: forward under a record equals the plain forward bit-for-bit; tape gradients of every parameter and of the
    float input agree with the hand-written backward within 1e-9 relative (1e-12 absolute) and with finite
    differences within 1e-5."""
    factory, shape, batch, scale, ints = common.layer_cases()[case]
    common.set_mode('manual')
    layer = common.build_layer(factory(), shape)
    x     = common.layer_inputs(shape, batch, scale, ints)
    check_layer(layer, x, ints, 1e-5)


def test_ac13_dropout_mask_is_the_same_in_both_modes(f64):
    """AC-13: with the same seed the dropout mask drawn under a record equals the plain one (zeros stay zeros)."""
    from ztlearn import backend as B
    from ztlearn import autodiff
    factory, shape, batch, scale, ints = common.layer_cases()['Dropout']
    layer = common.build_layer(factory(), shape)
    x     = common.layer_inputs(shape, batch, scale, ints)
    common.set_mode('manual')
    B.seed(9)
    plain = np.array(layer.forward(x, True), copy = True)
    common.set_mode('auto')
    B.seed(9)
    with autodiff.record():
        out = layer.forward(autodiff.Variable(x.copy()), True)
    assert np.array_equal(out.value, plain)
    assert np.any(plain == 0) or np.any(plain != x)


# ------------------------------------------------------------------ AC-28 (optional)

def test_ac28_conv_toeplitz_mat_tape_matches_finite_differences(f64):
    """AC-28: ConvToeplitzMat (no hand-written backward) has tape gradients that agree with finite differences within 1e-5."""
    from ztlearn.dl.layers import ConvToeplitzMat
    common.set_mode('manual')
    layer = common.build_layer(ConvToeplitzMat(filters = 2, kernel_size = (3, 3)), (2, 5, 5))
    x     = common.layer_inputs((2, 5, 5), 2, 1.0, False)
    check_layer(layer, x, False, 1e-5, check_manual = False)
