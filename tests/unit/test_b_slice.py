import numpy as np
import pytest

from gradcheck import tensor, to_np

from ztlearn import backend as B
from ztlearn.parameter import Parameter
from ztlearn.optimizers import OptimizationFunction
from ztlearn.decayers import DecayFunction
from ztlearn.regularizers import RegularizationFunction
from ztlearn.initializers import InitializeWeights
from ztlearn.objectives import ObjectiveFunction


@pytest.mark.parametrize('name', ['sgd', 'sgd_momentum', 'adam', 'adamax', 'adagrad', 'adadelta', 'rmsprop', 'nestrov'])
def test_float32_parameter_stays_float32(name):
    optimizer = OptimizationFunction.resolve(name)
    p = Parameter(tensor(np.ones((3, 2), dtype = np.float32)), 'p')
    for epoch in range(3):
        p.grad = tensor(np.full((3, 2), 0.5, dtype = np.float32))
        optimizer.step([p], epoch)
    assert B.dtype(p.value) == 'float32'


def test_sgd_step_value_by_hand():
    optimizer = OptimizationFunction.resolve('sgd')
    optimizer.lr = 0.25
    p = Parameter(tensor(np.array([1., 2.])), 'p')
    p.grad = tensor(np.array([2., 4.]))
    optimizer.step([p], 0)
    assert np.allclose(to_np(p.value), [0.5, 1.0])


@pytest.mark.parametrize('name', ['step', 'exponential', 'inverse', 'nat_exponential'])
def test_decay_returns_python_float(name):
    value = DecayFunction(lr = 0.1, name = name, decay = 0.5, epoch = 3, step_size = 2).decompose
    assert type(value) is float


def test_decay_values_by_hand():
    assert DecayFunction(lr = 1.0, name = 'exponential', decay = 0.5, epoch = 3).decompose == pytest.approx(0.125)
    assert DecayFunction(lr = 1.0, name = 'inverse', decay = 0.5, epoch = 2).decompose == pytest.approx(0.5)
    assert DecayFunction(lr = 1.0, name = 'nat_exponential', decay = 0.5, epoch = 2).decompose == pytest.approx(np.exp(-1.0))
    assert DecayFunction(lr = 1.0, name = 'exponential', decay = 0.5, epoch = 3, min_lr = 0.2).decompose == pytest.approx(0.2)


def test_regularizers_by_hand():
    w = tensor(np.array([3., -4.]))
    l1 = RegularizationFunction('l1', _lambda = 2.)
    assert float(to_np(l1.regulate(w))) == pytest.approx(10.)
    assert np.allclose(to_np(l1.derivative(w)), [2., -2.])
    l2 = RegularizationFunction('l2', _lambda = 2.)
    assert float(to_np(l2.regulate(w))) == pytest.approx(25.)
    assert np.allclose(to_np(l2.derivative(w)), [6., -8.])
    elastic = RegularizationFunction('elastic', _lambda = 2., l1_ratio = 0.5)
    assert float(to_np(elastic.regulate(w))) == pytest.approx(2. * (0.25 * 25. + 0.5 * 5.))
    assert type(l1.regularization_func._lambda) is float


@pytest.mark.parametrize('name, expected', [
    ('he_normal',      lambda s: B.normal(0., np.sqrt(2. / 36), s)),
    ('glorot_uniform', lambda s: B.uniform(-np.sqrt(6. / (36 + 48)), np.sqrt(6. / (36 + 48)), s)),
])
def test_initializers_draw_from_backend_generator_and_leave_numpy_global_state_alone(name, expected):
    shape = (4, 3) # the library takes the receptive field as shape[0] * shape[1] = 12: fan_in 36, fan_out 48
    state = np.random.get_state()[1].copy()
    B.seed(7)
    got = InitializeWeights(name).initialize_weights(shape)
    B.seed(7)
    assert np.array_equal(to_np(got), to_np(expected(shape)))
    assert np.array_equal(np.random.get_state()[1], state)


def test_initializer_fans_for_conv_shape():
    fan_in, fan_out = InitializeWeights('he_normal').init_method.compute_fans((5, 3, 2, 2))
    assert (fan_in, fan_out) == (3 * 15, 5 * 15)


def test_identity_and_constants():
    assert B.dtype(InitializeWeights('identity').initialize_weights((3, 3))) == B.floatx()
    assert np.array_equal(to_np(InitializeWeights('zeros').initialize_weights((2, 2))), np.zeros((2, 2)))
    assert np.array_equal(to_np(InitializeWeights('ones').initialize_weights((2, 2))), np.ones((2, 2)))


def test_hinge_derivative_by_hand():
    predictions = tensor(np.array([[0.2, 0.9, 0.5]]))
    targets     = tensor(np.array([[0., 1., 0.]]))
    # margins against class 1 (score 0.9): 0.2-0.9+1 = 0.3 > 0, 0.5-0.9+1 = 0.6 > 0 -> two margins
    grad = ObjectiveFunction('hinge').backward(predictions, targets)
    assert np.allclose(to_np(grad), [[1., -2., 1.]])
    assert float(to_np(ObjectiveFunction('hinge').forward(predictions, targets))) == pytest.approx(0.9)


def test_cross_entropy_clip_name_kept():
    from ztlearn.objectives import Objective
    clipped, divisor = Objective().clip(tensor(np.array([0., 1., 0.5])))
    clipped, divisor = to_np(clipped), to_np(divisor)
    assert clipped[0] == pytest.approx(1e-15) and clipped[1] == pytest.approx(1 - 1e-15)
    assert divisor[2] == pytest.approx(0.25)
