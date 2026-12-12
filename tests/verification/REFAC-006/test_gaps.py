import numpy as np, pytest
from ztlearn import backend as B
from ztlearn import autodiff


@pytest.fixture(autouse=True)
def auto():
    B.set_differentiation('auto')
    yield
    B.set_differentiation('manual')


def test_max_tie_subgradient_sums_to_one():
    x = np.array([1., 3., 3., 2.])
    g = autodiff.gradient(lambda a: B.max(a))(x)
    assert abs(g.sum() - 1) < 1e-12 and (g >= 0).all() and g[0] == 0


def test_where_plain_cond_traced_branches():
    x = np.array([-1., 2., -3.])
    g = autodiff.gradient(lambda a: B.sum(B.where(x > 0, a * 2., a * 5.)))(x)
    np.testing.assert_allclose(g, [5, 2, 5])


def test_reused_and_broadcast():
    a = np.random.RandomState(0).randn(3, 1)
    b = np.random.RandomState(1).randn(1, 4)
    ga, gb = autodiff.gradient(lambda p, q: B.sum(p * q + p))(a, b)
    np.testing.assert_allclose(ga, (b.sum() + 4) * np.ones((3, 1)))
    np.testing.assert_allclose(gb, a.sum() * np.ones((1, 4)))


def test_float32_grad_dtype():
    x = np.ones(3, dtype=np.float32)
    assert autodiff.gradient(lambda a: B.sum(B.exp(a)))(x).dtype == np.float32


def test_unsupported_raises_inside_record():
    with pytest.raises(NotImplementedError, match='round'):
        autodiff.gradient(lambda a: B.sum(B.round(a)))(np.ones(3))


def test_nested_record_raises_and_state_recovers():
    with autodiff.record():
        with pytest.raises(RuntimeError):
            with autodiff.record():
                pass
    with autodiff.record():
        pass


def test_no_history_outside_record():
    v = autodiff.Variable(np.ones(2))
    w = v * 2
    assert isinstance(w, autodiff.Variable)
    with pytest.raises(ValueError):
        autodiff.backward(w, [v])


def test_manual_identity():
    B.set_differentiation('manual')
    from ztlearn.backend import numpy_backend as nb
    assert all(getattr(B, n) is getattr(nb, n) for n in nb.__all__)
