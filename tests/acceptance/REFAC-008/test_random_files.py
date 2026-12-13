# -*- coding: utf-8 -*-
"""REFAC-008 AC-07 (the torch backend's random generator) and AC-10 (save_arrays / load_arrays on torch)."""

import json
import os

import numpy as np
import pytest

import t8common as common


def draws(B):
    """ one of each kind of draw, as numpy arrays """
    return {'normal'       : common.to_np(B.normal(1.0, 2.0, (6,))),
            'uniform'      : common.to_np(B.uniform(-1.0, 1.0, (6,))),
            'dropout_mask' : common.to_np(B.dropout_mask((4, 4), 0.6)),
            'permutation'  : common.to_np(B.permutation(30)),
            'randint'      : common.to_np(B.randint(0, 50, size = (6,)))}


def same(a, b):
    return a.keys() == b.keys() and all(np.array_equal(a[k], b[k]) for k in a)


# ------------------------------------------------------------------ AC-07 repeatability

def test_ac07_same_seed_same_values_in_one_process(tb):
    """AC-07: after B.seed(n) the same calls in the same order give identical values."""
    tb.seed(11)
    first = draws(tb)
    tb.seed(11)
    assert same(first, draws(tb))


def test_ac07_a_different_seed_gives_different_values(tb):
    """AC-07: a different seed gives different values for every kind of draw."""
    tb.seed(11)
    a = draws(tb)
    tb.seed(12)
    b = draws(tb)
    for key in a:
        assert not np.array_equal(a[key], b[key]), key


def test_ac07_successive_draws_differ_and_return_tensors(tb):
    """AC-07: two successive draws after one seed differ; results are tensors of the right shape."""
    tb.seed(3)
    a, b = tb.normal(size = (6,)), tb.normal(size = (6,))
    assert common.is_tensor(a) and tb.shape(a) == (6,)
    assert not np.array_equal(common.to_np(a), common.to_np(b))
    assert common.is_tensor(tb.permutation(5)) and common.is_tensor(tb.randint(0, 3, size = (2,)))


def test_ac07_each_draw_function_is_reproducible_on_its_own(tb):
    """AC-07: normal, uniform, dropout_mask, permutation and randint each repeat after a reseed."""
    calls = [lambda B: B.normal(1.0, 2.0, (5,)), lambda B: B.uniform(-1.0, 1.0, (5,)), lambda B: B.dropout_mask((4, 4), 0.6),
             lambda B: B.permutation(30), lambda B: B.randint(0, 50, size = (6,))]
    for call in calls:
        tb.seed(5)
        x = common.to_np(call(tb))
        tb.seed(5)
        assert np.array_equal(x, common.to_np(call(tb)))


@pytest.mark.slow
def test_ac07_same_values_in_two_other_processes(tb):
    """AC-07: the sequence after B.seed(n) is the same in two other processes and in this one."""
    tb.seed(21)
    here = {k: v.tolist() for k, v in draws(tb).items()}
    code = ("import json, numpy as np\nfrom ztlearn import backend as B\nB.seed(21)\n"
            "out = {'normal': B.normal(1.0, 2.0, (6,)), 'uniform': B.uniform(-1.0, 1.0, (6,)), 'dropout_mask': B.dropout_mask((4, 4), 0.6),\n"
            "       'permutation': B.permutation(30), 'randint': B.randint(0, 50, size = (6,))}\n"
            "print('RESULT:' + json.dumps({k: B.tolist(v) for k, v in out.items()}))")
    results = []
    for _ in range(2):
        proc = common.run_code(code, extra_env = {'ZTLEARN_BACKEND': 'torch'})
        assert proc.returncode == 0, proc.stderr[-2000:]
        line = [l for l in proc.stdout.splitlines() if l.startswith('RESULT:')][-1]
        results.append(json.loads(line[len('RESULT:'):]))
    assert results[0] == results[1]
    for k in here:
        assert np.allclose(np.array(results[0][k]), np.array(here[k]), rtol = 1e-6, atol = 1e-6), k


@pytest.mark.parametrize('foreign', ['torch.manual_seed', 'np.random.seed', 'numpy_backend.seed'])
def test_ac07_other_generators_do_not_change_the_sequence(tb, foreign):
    """AC-07: torch.manual_seed, np.random.seed and the numpy backend's generator between two draws do not change the
    torch backend's sequence."""
    import torch
    from ztlearn.backend import numpy_backend
    tb.seed(8)
    draws(tb)
    expected = draws(tb)
    tb.seed(8)
    draws(tb)
    if foreign == 'torch.manual_seed':
        torch.manual_seed(12345)
    elif foreign == 'np.random.seed':
        np.random.seed(12345)
    else:
        numpy_backend.seed(777)
        numpy_backend.normal(size = (10,))
    assert same(expected, draws(tb))


def test_ac07_backend_draws_leave_the_global_generators_alone(tb):
    """AC-07: draws and B.seed leave torch.random.get_rng_state() and np.random.get_state() unchanged."""
    import torch
    torch.manual_seed(1)
    np.random.seed(1)
    t_before, n_before = torch.random.get_rng_state().clone(), np.random.get_state()
    tb.seed(4)
    draws(tb)
    tb.dropout_mask((50, 50), 0.5)
    assert torch.equal(torch.random.get_rng_state(), t_before)
    n_after = np.random.get_state()
    assert n_after[0] == n_before[0] and np.array_equal(n_after[1], n_before[1]) and tuple(n_after[2:]) == tuple(n_before[2:])


@pytest.mark.parametrize('mode', ['manual', 'auto'])
def test_ac07_model_build_and_fit_leave_the_global_generators_alone(tb, mode):
    """AC-07: building a model and a fit with dropout and shuffling leave torch's and numpy's global generator states unchanged."""
    import torch
    common.set_mode(mode)
    torch.manual_seed(2)
    np.random.seed(2)
    t_before, n_before = torch.random.get_rng_state().clone(), np.random.get_state()
    tb.seed(6)
    model = common.make_model('mlp', dropout = True)
    x, y  = common.make_data('mlp')
    model.fit(x, y, batch_size = 4, epochs = 2, shuffle_data = True)
    assert torch.equal(torch.random.get_rng_state(), t_before)
    n_after = np.random.get_state()
    assert n_after[0] == n_before[0] and np.array_equal(n_after[1], n_before[1]) and tuple(n_after[2:]) == tuple(n_before[2:])


# ------------------------------------------------------------------ AC-07 distributions

@pytest.mark.parametrize('floatx', ['float32', 'float64'])
def test_ac07_normal_moments(tb, floatx):
    """AC-07: normal(2, 3) over 200000 draws has mean 2 +- 0.06 and standard deviation 3 +- 0.06; dtype follows floatx."""
    tb.set_floatx(floatx)
    tb.seed(1)
    x = common.to_np(tb.normal(2.0, 3.0, (200000,)))
    assert x.dtype.name == floatx
    assert abs(x.mean() - 2.0) < 0.06 and abs(x.std() - 3.0) < 0.06


def test_ac07_uniform_moments_and_range(tb):
    """AC-07: uniform(-1, 3) over 200000 draws lies in [-1, 3), has mean 1 +- 0.03 and variance 16/12 +- 0.03."""
    tb.seed(2)
    x = common.to_np(tb.uniform(-1.0, 3.0, (200000,)))
    assert x.min() >= -1.0 and x.max() < 3.0
    assert abs(x.mean() - 1.0) < 0.03 and abs(x.var() - 16. / 12.) < 0.03


def test_ac07_dropout_mask_rate_and_values(tb):
    """AC-07: dropout_mask(shape, 0.7) has elements 0 or 1/0.7, kept with frequency 0.7 +- 0.01 over 200000 elements."""
    tb.seed(3)
    m = common.to_np(tb.dropout_mask((200, 1000), 0.7))
    assert m.shape == (200, 1000)
    assert abs((m != 0).mean() - 0.7) < 0.01
    assert np.allclose(m[m != 0], 1. / 0.7, rtol = 1e-5)
    full = common.to_np(tb.dropout_mask((50, 50), 1.0))
    assert np.allclose(full, 1.0)


def test_ac07_permutation_and_randint(tb):
    """AC-07: permutation(n) is a permutation of 0..n-1 (integer); randint(low, high, size) lies in [low, high) as integers."""
    tb.seed(4)
    p = common.to_np(tb.permutation(40))
    assert p.dtype.kind == 'i' and sorted(p.tolist()) == list(range(40))
    r = common.to_np(tb.randint(3, 9, size = (5000,)))
    assert r.dtype.kind == 'i' and r.min() >= 3 and r.max() <= 8 and set(r.tolist()) == set(range(3, 9))
    assert common.to_np(tb.randint(5, size = (200,))).max() <= 4
    assert tb.shape(tb.randint(0, 3, size = (2, 4))) == (2, 4)


@pytest.mark.parametrize('bad, error', [(-1, ValueError), ('a', TypeError), (1.5, TypeError), (True, TypeError), ([1], TypeError)])
def test_ac07_seed_argument_checks(tb, bad, error):
    """AC-07: seed(n) rejects negative values (ValueError) and non-integers and booleans (TypeError), as the numpy backend does."""
    with pytest.raises(error):
        tb.seed(bad)


def test_ac07_seed_accepts_none_zero_and_numpy_integers(tb):
    """AC-07: seed(None), seed(0) and seed(numpy.int64(3)) are accepted; seed(np.int64(3)) equals seed(3)."""
    tb.seed(None)
    tb.seed(0)
    tb.seed(3)
    a = draws(tb)
    tb.seed(np.int64(3))
    assert same(a, draws(tb))


@pytest.mark.parametrize('seed, n, size', [(3, 20, None), (0, 7, None), (123, 50, 10), (9, 5, 3)])
def test_ac07_random_state_with_a_seed_equals_the_numpy_backends(tb, seed, n, size):
    """AC-07: random_state(seed).permutation(n) and .choice(n, size) equal the numpy backend's for the same seed."""
    from ztlearn.backend import numpy_backend as NB
    expected_p = np.asarray(NB.random_state(seed).permutation(n))
    got_p      = common.to_np(tb.random_state(seed).permutation(n))
    assert np.array_equal(got_p, expected_p) and got_p.dtype.kind == 'i'
    expected_c = np.asarray(NB.random_state(seed).choice(n, size))
    got_c      = common.to_np(tb.random_state(seed).choice(n, size))
    assert np.array_equal(got_c, expected_c)


def test_ac07_random_state_with_a_seed_leaves_the_backend_generator_alone(tb):
    """AC-07: a seeded random_state does not advance the backend generator."""
    tb.seed(5)
    expected = common.to_np(tb.normal(size = (4,)))
    tb.seed(5)
    tb.random_state(3).permutation(10)
    assert np.array_equal(common.to_np(tb.normal(size = (4,))), expected)


def test_ac07_random_state_without_a_seed_follows_the_backend_seed(tb):
    """AC-07: random_state(None) draws from the backend generator: after B.seed(n) it repeats."""
    tb.seed(6)
    a = common.to_np(tb.random_state(None).permutation(20))
    tb.seed(6)
    assert np.array_equal(a, common.to_np(tb.random_state(None).permutation(20)))
    assert sorted(a.tolist()) == list(range(20))


@pytest.mark.parametrize('as_tensor', [False, True])
def test_ac07_train_test_split_with_random_seed_is_equal_on_both_backends(tb, as_tensor):
    """AC-07: train_test_split(x, y, random_seed = 3) gives equal splits on the numpy and torch backends."""
    from ztlearn import backend as B
    from ztlearn.utils import train_test_split
    rng = np.random.RandomState(0)
    x, y = rng.randn(30, 4), rng.randint(0, 5, 30)

    B.set_backend('numpy')
    expected = [np.asarray(v) for v in train_test_split(x, y, test_size = 0.3, random_seed = 3)]
    B.set_backend('torch')
    xs, ys = (B.asarray(x), B.asarray(y)) if as_tensor else (x, y)
    got = train_test_split(xs, ys, test_size = 0.3, random_seed = 3)
    assert len(got) == 4
    for g, e in zip(got, expected):
        assert common.to_np(g).shape == e.shape and np.array_equal(common.to_np(g), e)


# ------------------------------------------------------------------ AC-10 files

def test_ac10_round_trip_of_every_dtype(tb, tmp_path):
    """AC-10: save_arrays / load_arrays round-trip float32, float64, int64, bool and string arrays; numeric results are tensors."""
    import torch
    arrays = {'f32': torch.tensor([[1.5, -2.25], [3.0, 0.1]], dtype = torch.float32), 'f64': torch.tensor([1e-300, 2.5, -7.125], dtype = torch.float64),
              'i64': torch.tensor([[1, -2], [2 ** 40, 0]], dtype = torch.int64), 'b': torch.tensor([True, False, True]),
              'zero_d': torch.tensor(3.5, dtype = torch.float64), 'empty': torch.zeros((0, 3), dtype = torch.float32),
              's': np.array(['abc', 'de f', u'é'])}
    path = str(tmp_path / 'out.npz')
    assert tb.save_arrays(path, arrays) is None
    assert os.path.isfile(path), 'the file is written at exactly the given path'
    loaded = tb.load_arrays(path)
    assert set(loaded) == set(arrays)
    for key, original in arrays.items():
        if key == 's':
            assert np.array_equal(np.asarray(loaded[key]), original)
            continue
        assert common.is_tensor(loaded[key]), key
        assert tb.dtype(loaded[key]) == tb.dtype(original) and tb.shape(loaded[key]) == tb.shape(original), key
        assert np.array_equal(common.to_np(loaded[key]), common.to_np(original)), key


def test_ac10_numpy_arrays_and_lists_can_be_saved(tb, tmp_path):
    """AC-10: save_arrays accepts numpy arrays as values too (the file is the same format)."""
    path = str(tmp_path / 'a.npz')
    tb.save_arrays(path, {'x': np.arange(6, dtype = np.float64).reshape(2, 3)})
    assert np.array_equal(common.to_np(tb.load_arrays(path)['x']), np.arange(6, dtype = np.float64).reshape(2, 3))


def test_ac10_file_is_readable_with_numpy_without_pickle(tb, tmp_path):
    """AC-10: the file written by save_arrays can be read with numpy.load(allow_pickle = False), with the values and dtypes."""
    import torch
    path = str(tmp_path / 'out.npz')
    tb.save_arrays(path, {'w': torch.tensor([[1.0, 2.0]], dtype = torch.float32), 'n': torch.tensor([4, 5], dtype = torch.int64),
                          'b': torch.tensor([True, False]), 's': np.array(['x', 'yz'])})
    with np.load(path, allow_pickle = False) as f:
        got = {k: f[k] for k in f.files}
    assert set(got) == {'w', 'n', 'b', 's'}
    assert got['w'].dtype == np.float32 and np.array_equal(got['w'], [[1.0, 2.0]])
    assert got['n'].dtype == np.int64 and got['b'].dtype == np.bool_ and got['s'].tolist() == ['x', 'yz']


def test_ac10_a_file_written_by_numpy_can_be_loaded(tb, tmp_path):
    """AC-10: load_arrays reads an .npz written by numpy.savez (the format is the same on both backends)."""
    path = str(tmp_path / 'np.npz')
    with open(path, 'wb') as handle:
        np.savez(handle, a = np.arange(4, dtype = np.float32), b = np.array(['q']))
    loaded = tb.load_arrays(path)
    assert common.is_tensor(loaded['a']) and tb.dtype(loaded['a']) == 'float32' and np.asarray(loaded['b']).tolist() == ['q']


def test_ac10_object_array_file_is_rejected(tb, tmp_path):
    """AC-10: a file holding an object array is rejected by load_arrays with ValueError."""
    path = str(tmp_path / 'obj.npz')
    with open(path, 'wb') as handle:
        np.savez(handle, a = np.array([{'k': 1}, [1, 2]], dtype = object))
    with pytest.raises(ValueError):
        tb.load_arrays(path)


def test_ac10_pickled_code_is_never_run(tb, tmp_path):
    """AC-10: a file whose object array pickles code that would write a marker file is rejected with ValueError and the code
    does not run."""
    marker = tmp_path / 'marker.txt'

    class Evil(object):
        def __reduce__(self):
            return (exec, ("open({!r}, 'w').write('ran')".format(str(marker)),))

    path = str(tmp_path / 'evil.npz')
    with open(path, 'wb') as handle:
        np.savez(handle, a = np.array([Evil()], dtype = object))
    with pytest.raises(ValueError):
        tb.load_arrays(path)
    assert not marker.exists(), 'load_arrays ran pickled code'


def test_ac10_save_rejects_object_arrays_and_not_an_archive(tb, tmp_path):
    """AC-10 / numpy parity: save_arrays raises ValueError for an object array; load_arrays raises ValueError for a file that
    is not an .npz archive and FileNotFoundError for a missing file."""
    with pytest.raises(ValueError):
        tb.save_arrays(str(tmp_path / 'o.npz'), {'a': np.array([object()], dtype = object)})
    junk = tmp_path / 'junk.npz'
    junk.write_bytes(b'this is not an archive')
    with pytest.raises(ValueError):
        tb.load_arrays(str(junk))
    with pytest.raises(FileNotFoundError):
        tb.load_arrays(str(tmp_path / 'absent.npz'))
