# -*- coding: utf-8 -*-
"""Verifier gap tests for REFAC-008: V-03 (no argument writes, no threads, no global seed), mixed-input dtype,
auto-mode robustness, and backend switching."""
import numpy as np
import pytest

torch = pytest.importorskip('torch')

from ztlearn import backend as B


@pytest.fixture(autouse = True)
def restore():
    before = (B.get_backend(), B.get_differentiation())
    yield
    B.set_backend('numpy')
    B.set_floatx('float32')
    B.set_differentiation('manual')
    B.set_backend(before[0])
    B.set_differentiation(before[1])


NAMES = ['exp', 'tanh', 'sqrt', 'abs', 'sign', 'negative', 'square', 'clip', 'cumsum', 'sort', 'reshape',
         'transpose', 'mean', 'sum', 'max', 'min', 'var', 'std', 'maximum', 'minimum', 'where', 'log', 'matmul',
         'add', 'subtract', 'multiply', 'divide', 'power']


def test_no_function_writes_into_its_arguments():
    B.set_backend('torch')
    base = np.random.RandomState(0).rand(4, 4).astype('float32') + 0.5
    called = 0
    for name in NAMES:
        fn = getattr(B, name, None)
        if fn is None:
            continue
        a = torch.tensor(base.copy())
        b = torch.tensor(base.copy() + 0.1)
        ref_a, ref_b = a.clone(), b.clone()
        for make in [lambda: (a,), lambda: (a, b), lambda: (a, 0.2, 0.9), lambda: (a > 0.7, a, b), lambda: (a, 0)]:
            try:
                fn(*make())
                called += 1
            except Exception:
                pass
            assert torch.equal(a, ref_a) and torch.equal(b, ref_b), name
    assert called > 40


def test_thread_count_and_global_seed_untouched():
    n = torch.get_num_threads()
    torch.manual_seed(123)
    state = torch.random.get_rng_state().clone()
    B.set_backend('torch')
    B.seed(5)
    B.normal(0, 1, (3, 3))
    B.uniform(0, 1, (3,))
    B.random_state(1).permutation(5)
    assert torch.get_num_threads() == n
    assert torch.equal(torch.random.get_rng_state(), state)


def _mlp(loss = 'mse'):
    from ztlearn.dl.models import Sequential
    from ztlearn.dl.layers import Dense
    m = Sequential(init_method = 'he_uniform')
    m.add(Dense(5, input_shape = (3,)))
    m.add(Dense(2, activation = 'sigmoid'))
    m.compile(loss = loss, optimizer = 'adam')
    return m


def test_float64_numpy_input_keeps_float32_model():
    B.set_backend('torch')
    B.set_differentiation('auto')
    m = _mlp()
    loss, acc = m.train_on_batch(np.random.rand(8, 3), np.random.rand(8, 2))
    assert isinstance(loss, float)
    assert all(B.dtype(p.value) == 'float32' for p in m.parameters())
    out = m.predict(np.random.rand(4, 3))
    assert isinstance(out, torch.Tensor) and not out.requires_grad


def test_switching_backends_builds_matching_models():
    B.set_backend('numpy')
    a = _mlp()
    B.set_backend('torch')
    b = _mlp()
    assert all(isinstance(p.value, np.ndarray) for p in a.parameters())
    assert all(isinstance(p.value, torch.Tensor) for p in b.parameters())


def test_failed_set_backend_leaves_active_unchanged():
    B.set_backend('numpy')
    with pytest.raises(ValueError):
        B.set_backend('nope')
    assert B.get_backend() == 'numpy'


def test_tape_unavailable_on_torch_but_works_on_numpy():
    from ztlearn import autodiff
    B.set_backend('torch')
    B.set_differentiation('auto')
    with pytest.raises(RuntimeError):
        with autodiff.record():
            pass
    B.set_backend('numpy')
    g = autodiff.gradient(lambda a: B.sum(B.square(a)))
    np.testing.assert_allclose(g(np.array([1.0, 2.0], dtype = 'float32')), [2.0, 4.0], rtol = 1e-5)


def test_auto_frozen_untouched_and_trainable_changes():
    from ztlearn.dl.models import Sequential
    from ztlearn.dl.layers import Dense
    B.set_backend('torch')
    B.set_differentiation('auto')
    m = Sequential(init_method = 'he_uniform')
    m.add(Dense(4, input_shape = (3,)))
    m.add(Dense(2))
    m.compile(loss = 'mse', optimizer = 'sgd')
    m.layers[0].trainable = False
    params = list(m.parameters())
    before = [p.value.clone() for p in params]
    m.train_on_batch(np.random.rand(5, 3), np.random.rand(5, 2))
    assert torch.equal(before[0], params[0].value) and torch.equal(before[1], params[1].value)
    assert not torch.equal(before[2], params[2].value)
    assert all(not p.value.requires_grad for p in params)


def test_import_without_torch_does_not_load_it():
    import subprocess, sys
    code = "import sys, ztlearn; from ztlearn import backend as B; assert 'torch' not in sys.modules; print('ok')"
    out = subprocess.run([sys.executable, '-c', code], capture_output = True, text = True)
    assert out.returncode == 0, out.stderr
