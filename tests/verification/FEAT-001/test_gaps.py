import numpy as np
import pytest
from ztlearn import backend as B
from ztlearn.dl.models import Sequential
from ztlearn.dl.layers import Dense, Dropout, Stack, Residual, BatchNormalization, Layer


def data(n = 32, d = 6, k = 3, seed = 0):
    r = np.random.RandomState(seed)
    x = r.randn(n, d)
    y = np.eye(k)[r.randint(0, k, n)]
    return x, y


def model(prefix = ''):
    m = Sequential(init_method = 'he_uniform', layer_prefix = prefix)
    m.add(Dense(6, input_shape = (6,)))
    m.add(Residual(Stack(Residual(Dense(6, activation = 'relu'), BatchNormalization(), Dense(6)), Dropout(0.1))))
    m.add(Dense(3, activation = 'softmax'))
    m.compile(loss = 'categorical_crossentropy', optimizer = 'adam')
    return m


def test_three_deep_names_unique_and_save_load_optimizer(tmp_path):
    B.seed(1)
    m = model()
    x, y = data()
    for _ in range(2):
        m.train_on_batch(x, y)
    names = [p.name for p in m.parameters()]
    assert len(set(names)) == len(names)
    assert any(n.count('/') >= 3 for n in names), names
    path = str(tmp_path / 'w.npz')
    m.save_weights(path, optimizer = True)
    keys = list(np.load(path).keys())
    assert any('batchnormalization_1/running_mean' in k for k in keys)
    B.seed(2)
    m2 = model()
    m2.load_weights(path, optimizer = True)
    assert np.array_equal(B.to_numpy(m.predict(x)), B.to_numpy(m2.predict(x)))


def test_frozen_model_with_nested_bn_does_not_move():
    B.seed(3)
    m = model()
    x, y = data()
    m.train_on_batch(x, y)
    snap = [B.to_numpy(p.value).copy() for p in m.parameters()]
    bn = [l for l in m.all_layers() if type(l).__name__ == 'BatchNormalization'][0]
    rm = B.to_numpy(bn.running_mean).copy()
    m.trainable = False
    m.train_on_batch(x, y)
    assert all(np.array_equal(s, B.to_numpy(p.value)) for s, p in zip(snap, m.parameters()))
    assert np.array_equal(rm, B.to_numpy(bn.running_mean))
    assert all(not p.trainable for p in m.parameters())


def test_shared_instance_two_containers_rejected_and_no_residue():
    shared = Dense(6)
    m = Sequential()
    m.add(Dense(6, input_shape = (6,)))
    m.add(Residual(shared))
    n_layers, n_params = len(m.layers), len(m.parameters())
    with pytest.raises(ValueError):
        m.add(Residual(shared))
    assert len(m.layers) == n_layers and len(m.parameters()) == n_params


def test_two_prefixed_submodels_unique_names():
    a, b = model('a_'), model('b_')
    names = [p.name for p in a.parameters()] + [p.name for p in b.parameters()]
    assert len(set(names)) == len(names)


def test_training_with_nested_dropout_loss_drops():
    B.seed(5)
    m = model()
    x, y = data(64)
    before = m.test_on_batch(x, y)[0]
    for _ in range(40):
        m.train_on_batch(x, y)
    assert m.test_on_batch(x, y)[0] < before


def test_residual_mismatch_message_and_no_registration():
    m = Sequential()
    m.add(Dense(6, input_shape = (6,)))
    with pytest.raises(ValueError) as e:
        m.add(Residual(Dense(5)))
    assert 'residual_1' in str(e.value) and '5' in str(e.value) and '6' in str(e.value)
    assert len(m.layers) == 1


@pytest.mark.parametrize('bad', ['', 'a/b', '__x'])
def test_build_sublayer_name_rules(bad):
    class P(Layer):
        def __init__(self, nm):
            self.nm = nm
        def create_parameters(self):
            self.build_sublayer(self.nm, Dense(2), self.input_shape)
        def forward(self, x, training = False):
            return x

    m = Sequential()
    m.add(Dense(2, input_shape = (2,)))
    with pytest.raises(ValueError):
        m.add(P(bad))
    assert len(m.layers) == 1


def test_duplicate_sibling_name():
    class P(Layer):
        def create_parameters(self):
            self.build_sublayer('a', Dense(2), self.input_shape)
            self.build_sublayer('a', Dense(2), self.input_shape)
        def forward(self, x, training = False):
            return x

    m = Sequential()
    m.add(Dense(2, input_shape = (2,)))
    with pytest.raises(ValueError):
        m.add(P())
    assert len(m.layers) == 1 and len(m.parameters()) == 2
