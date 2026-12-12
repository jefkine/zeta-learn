import numpy as np, pytest
from ztlearn.parameter import Parameter
from ztlearn.optimizers import OptimizationFunction, register_opt, SGD, Adam
from ztlearn.dl.models import Sequential
from ztlearn.dl.layers import Dense, Dropout, BatchNormalization, Conv2D, Flatten

def test_step_failure_atomic_state():
    opt = Adam(lr=0.1, decay_lr=False)
    a, b = Parameter(np.ones(2), 'a'), Parameter(np.ones(3), 'b')
    a.grad, b.grad = np.ones(2), np.ones(4)
    with pytest.raises(ValueError):
        opt.step([a, b])
    assert np.array_equal(a.value, np.ones(2)) and opt.parameter_states == {}

def test_frozen_then_unfrozen_t1():
    opt = Adam(lr=0.1, decay_lr=False)
    p = Parameter(np.array([1.0]), 'p', trainable=False); p.grad = np.array([0.5])
    opt.step([p]); opt.step([p])
    p.trainable = True
    opt.step([p])
    assert p.value[0] == pytest.approx(0.9, abs=1e-6)

def test_adam_three_steps_const_grad():
    opt = Adam(lr=0.1, decay_lr=False); p = Parameter(np.array([1.0]), 'p')
    for exp in (0.9, 0.8, 0.7):
        p.grad = np.array([0.5]); opt.step([p])
        assert p.value[0] == pytest.approx(exp, abs=1e-6)

def test_compile_errors():
    def mk(prefix=''):
        m = Sequential(layer_prefix=prefix); m.add(Dense(3, input_shape=(4,))); return m
    opt = Adam()
    m1, m2 = mk(), mk()
    m1.compile('mse', opt); m1.compile('mse', opt)
    with pytest.raises(ValueError): m2.compile('mse', opt)
    with pytest.raises(RuntimeError): mk().train_on_batch(np.ones((2,4)), np.ones((2,3)))
    # duplicate names
    m3 = Sequential(); m3.add(Dense(3, input_shape=(4,))); m3.layers[0].weights.name = 'x'; m3.layers[0].bias.name = 'x'
    with pytest.raises(ValueError): m3.compile('mse', 'sgd')

def test_sgd_batch_mean_and_grad_cleared():
    np.random.seed(0)
    m = Sequential(); m.add(Dense(2, input_shape=(3,)))
    m.compile('mse', register_opt(optimizer_name='sgd', lr=0.1, decay_lr=False))
    x = np.random.randn(5,3); y = np.random.randn(5,2)
    W = m.layers[0].weights.value.copy(); b = m.layers[0].bias.value.copy()
    m.train_on_batch(x, y)
    # numeric gradient of mean loss
    obj = m.objective
    def L(W_): return obj.forward(x @ W_ + b, y)
    g = np.zeros_like(W)
    for i in np.ndindex(*W.shape):
        d = np.zeros_like(W); d[i] = 1e-6
        g[i] = (L(W+d)-L(W-d))/2e-6
    np.testing.assert_allclose(m.layers[0].weights.value, W - 0.1*g, atol=1e-7)
    assert all(p.grad is None for p in m.parameters())

def test_dropout_inference_and_batchnorm_inference():
    x = np.random.randn(4,5)
    assert np.array_equal(Dropout(0.5).forward(x, training=False), x)
    bn = BatchNormalization(); bn.build((3,4,4))
    assert [p.value.shape for p in bn.parameters()] == [(3,), (3,)]

def test_trainable_toggle_restores():
    m = Sequential(); m.add(Dense(2, input_shape=(3,))); m.compile('mse', 'adam')
    x = np.random.randn(4,3); y = np.random.randn(4,2)
    m.trainable = False
    w = m.layers[0].weights.value.copy(); m.train_on_batch(x,y)
    assert np.array_equal(w, m.layers[0].weights.value)
    m.trainable = True; m.train_on_batch(x,y)
    assert not np.array_equal(w, m.layers[0].weights.value)

def test_empty_model_params_step_noop():
    SGD(lr=0.1).step([])

def test_resolve():
    assert OptimizationFunction.resolve(None).__class__.__name__ == 'SGD'
    assert OptimizationFunction.resolve({}).__class__.__name__ == 'SGD'
    with pytest.raises(Exception): OptimizationFunction.resolve('nope')
