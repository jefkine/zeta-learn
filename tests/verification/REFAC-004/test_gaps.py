import numpy as np
import pytest

from ztlearn import backend as B
from ztlearn.parameter import Parameter
from ztlearn.optimizers import OptimizationFunction, register_opt
from ztlearn.utils import minibatches, num_batches


@pytest.fixture(autouse = True)
def restore():
    prev = B.floatx()
    yield
    B.set_floatx(prev)


def test_seed_numpy_integer_zero_and_none():
    B.seed(np.int64(3)); a = B.normal(size = 3)
    B.seed(3);           assert np.array_equal(a, B.normal(size = 3))
    B.seed(0);           z = B.normal(size = 3)
    B.seed(None);        assert not np.array_equal(z, B.normal(size = 3))


def test_dropout_mask_values_float32():
    B.seed(1)
    m = B.dropout_mask((1000, 100), 0.8)
    assert m.dtype == np.float32
    assert set(np.unique(m).tolist()) <= {0.0, float(np.float32(1 / 0.8))}
    assert abs((m > 0).mean() - 0.8) < 0.01


def test_normal_uniform_statistics():
    B.seed(2)
    x = B.normal(2.0, 3.0, size = 200000)
    assert x.dtype == np.float32 and abs(x.mean() - 2) < 0.05 and abs(x.std() - 3) < 0.05
    u = B.uniform(-1.0, 3.0, size = 200000)
    assert u.min() >= -1 and u.max() <= 3 and abs(u.mean() - 1) < 0.02
    assert B.normal(size = 3, dtype = 'float64').dtype == np.float64


# reference rules, copied from the a045fdc implementation (pure, float64)
def ref(name, value, grads, lr = 0.01, mom = 0.1):
    v = value.copy(); st = {}
    eps = 1e-8
    for t, g in enumerate(grads, 1):
        if name == 'sgd':
            v = v - lr * g
        elif name == 'sgd_momentum':
            vel = mom * st.get('velocity', 0.) - lr * g; st['velocity'] = vel; v = v + vel
        elif name == 'adam':
            m = 0.9 * st.get('m', 0.) + 0.1 * g; vv = 0.999 * st.get('v', 0.) + 0.001 * g * g
            st = {'m': m, 'v': vv}
            v = v - lr * (m / (1 - 0.9 ** t)) / (np.sqrt(vv / (1 - 0.999 ** t)) + eps)
        elif name == 'adamax':
            m = 0.9 * st.get('m', 0.) + 0.1 * g; u = np.maximum(0.999 * st.get('u', 0.), np.abs(g))
            st = {'m': m, 'u': u}
            v = v - lr / (1 - 0.9 ** t) * m / (u + eps)
        elif name == 'adagrad':
            c = st.get('cache', 0.) + g * g; st = {'cache': c}; v = v - lr * g / (np.sqrt(c) + eps)
        elif name == 'rmsprop':
            c = 0.9 * st.get('cache', 0.) + 0.1 * g * g; st = {'cache': c}; v = v - lr * g / (np.sqrt(c) + 1e-6)
        elif name == 'adadelta':
            c = 0.9 * st.get('cache', 0.) + 0.1 * g * g; d = st.get('delta', 0.)
            up = np.sqrt(d + 1e-6) / np.sqrt(c + 1e-6) * g
            st = {'cache': c, 'delta': 0.9 * d + 0.1 * up * up}; v = v - lr * up
        else:
            return None
    return v


@pytest.mark.parametrize('name', ['sgd', 'sgd_momentum', 'adam', 'adamax', 'adagrad', 'rmsprop', 'adadelta'])
def test_optimizer_matches_old_rules_over_many_steps_two_params(name):
    B.set_floatx('float64')
    rng    = np.random.RandomState(0)
    v1, v2 = rng.randn(3, 4), rng.randn(5)
    gs1    = [rng.randn(3, 4) for _ in range(6)]
    gs2    = [rng.randn(5)    for _ in range(6)]
    opt    = OptimizationFunction._optimizers[name]()
    opt.lr = 0.01
    p1, p2 = Parameter(v1.copy(), 'a'), Parameter(v2.copy(), 'b')
    for g1, g2 in zip(gs1, gs2):
        p1.grad, p2.grad = g1.copy(), g2.copy()
        opt.step([p1, p2])
    r1 = ref(name, v1, gs1, mom = getattr(opt, 'momentum', 0.1))
    r2 = ref(name, v2, gs2, mom = getattr(opt, 'momentum', 0.1))
    assert np.allclose(p1.value, r1, rtol = 1e-10, atol = 1e-12)
    assert np.allclose(p2.value, r2, rtol = 1e-10, atol = 1e-12)


def test_decayed_learning_rate_matches_old_formula():
    from ztlearn.optimizers import SGD
    from ztlearn.decayers import DecayFunction
    import inspect
    # the per-epoch value from the new .value must equal the 2.0.0 one-shot formula for epoch k
    d = DecayFunction(0.1, 'inverse', 0.5, 1, 1e-5, 1.0)
    assert abs(d.value(4) - 0.1 / (1 + 0.5 * 4)) < 1e-15
    d = DecayFunction(0.1, 'exponential', 0.9, 1, 1e-5, 1.0)
    assert abs(d.value(3) - 0.1 * 0.9 ** 3) < 1e-15
    # calling value for different epochs does not accumulate
    assert abs(d.value(3) - 0.1 * 0.9 ** 3) < 1e-15


def test_minibatches_unshuffled_batches_are_views_not_corrupting():
    x = np.arange(20, dtype = 'float32').reshape(10, 2); y = np.arange(10, dtype = 'float32').reshape(10, 1)
    out = list(minibatches(x, y, 4, False))
    assert [len(b[0]) for b in out] == [4, 4, 2]
    assert num_batches(10, 4) == 3
    for bx, by in out:
        assert np.array_equal(bx[:, 0] / 2, by[:, 0])
