import numpy as np, pytest, inspect
from ztlearn import backend as B
from ztlearn.backend import numpy_backend as nb

def test_iadd_nonbroadcast_leaves_x():
    x = np.ones((2, 3)); before = x.copy()
    with pytest.raises(Exception):
        B.iadd(x, np.ones((4, 3, 3)))
    assert np.array_equal(x, before)

def test_embedding_float_index_raises():
    with pytest.raises((TypeError, IndexError)):
        B.embedding_lookup(np.ones((4, 2)), np.array([0., 1.]))

def test_float32_all_extras():
    x = np.random.rand(4, 3).astype('float32')
    for name, args in [('power', (x, 2)), ('expand_dims', (x, 0)), ('sign', (x,)), ('column_stack', ([x, x],)),
                       ('roll', (x, 1)), ('squeeze', (x[None],)), ('linalg_norm', (x,))]:
        if hasattr(B, name):
            r = getattr(B, name)(*args)
            assert np.asarray(r).dtype == np.float32, name
    for f in ('sum', 'mean', 'var', 'max', 'prod'):
        assert getattr(B, f)(x).dtype == np.float32
    assert B.multiply(x, 0.5).dtype == np.float32
    assert B.divide(x, 2).dtype == np.float32
    assert B.maximum(x, 0.0).dtype == np.float32
    assert B.clip(x, 0.1, None).dtype == np.float32

def test_primitives_float32_and_cache_untouched():
    x = np.random.rand(2, 3, 6, 6).astype('float32'); w = np.random.rand(4, 3, 3, 3).astype('float32'); b = np.zeros((4, 1), 'float32')
    out, c = B.conv2d_forward(x, w, b, (1, 1), 'same')
    g = np.random.rand(*out.shape).astype('float32')
    r1 = B.conv2d_backward(g, c); r2 = B.conv2d_backward(g, c)
    for a, bb in zip(r1, r2):
        assert a.dtype == np.float32 and np.array_equal(a, bb) and a.flags.c_contiguous
    for fwd, bwd in [(B.max_pool2d_forward, B.max_pool2d_backward), (B.avg_pool2d_forward, B.avg_pool2d_backward)]:
        o, c = fwd(x, (2, 2), (2, 2), 'valid')
        g = np.ones_like(o)
        d1 = bwd(g, c); d2 = bwd(g, c)
        assert d1.dtype == np.float32 and np.array_equal(d1, d2) and d1.flags.c_contiguous

def test_maxpool_float_cache_not_aliasing_output():
    x = np.random.rand(1, 1, 4, 4)
    o, c = B.max_pool2d_forward(x, (2, 2), (2, 2), 'valid')
    ref = B.max_pool2d_backward(np.ones_like(o), c)
    o *= 0  # caller mutates output
    again = B.max_pool2d_backward(np.ones(o.shape), c)
    assert np.array_equal(ref, again)   # cache should not depend on caller-owned output

def test_no_escape_hatch():
    assert not any(inspect.ismodule(getattr(nb, n)) for n in nb.__all__)
    for bad in ('np', 'numpy', 'seed', 'call'):
        with pytest.raises(AttributeError):
            getattr(B, bad)

def test_set_backend_bad_unchanged():
    with pytest.raises(ValueError, match='numpy'):
        B.set_backend('NumPy')
    assert B.get_backend() == 'numpy'

def test_set_floatx_restores():
    try:
        B.set_floatx('float32'); assert B.zeros((2,)).dtype == np.float32
        with pytest.raises(ValueError): B.set_floatx('float16')
    finally:
        B.set_floatx('float64')
    assert B.floatx() == 'float64'

def test_conv_stride21_same_vs_numpy_reference_shape():
    x = np.random.rand(2, 2, 7, 5); w = np.random.rand(3, 2, 3, 3); b = np.random.rand(3, 1)
    o, c = B.conv2d_forward(x, w, b, (2, 1), 'same')
    assert o.shape[:2] == (2, 3)
