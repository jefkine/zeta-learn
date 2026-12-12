# -*- coding: utf-8 -*-
"""REFAC-004 acceptance tests: the backend generator and seeding (AC-09 .. AC-15)."""

import ast
import json
import os

import numpy as np
import pytest

import r4common as common

LIB = os.path.join(common.ROOT, 'ztlearn')


def same_np_state(a, b):
    return a[0] == b[0] and np.array_equal(a[1], b[1]) and tuple(a[2:]) == tuple(b[2:])


# ------------------------------------------------------------------ AC-09

def test_ac09_same_seed_same_values_in_one_process(seeded):
    """AC-09: after B.seed(n) the same calls in the same order give identical values."""
    first  = common.draw_sequence(11)
    second = common.draw_sequence(11)
    assert first == second
    assert all(len(v) > 0 for v in first.values())


def test_ac09_a_different_seed_gives_different_values(seeded):
    """AC-09: a different seed gives different values for every kind of draw."""
    a, b = common.draw_sequence(11), common.draw_sequence(12)
    for key in a:
        assert a[key] != b[key], key


def test_ac09_draws_advance_the_generator(seeded):
    """AC-09: two successive draws after one seed are not equal."""
    seeded.seed(3)
    assert not np.array_equal(seeded.normal(size = (6,)), seeded.normal(size = (6,)))


def test_ac09_each_draw_function_is_reproducible_on_its_own(seeded):
    """AC-09: normal, uniform, dropout_mask, permutation and randint each repeat after a reseed."""
    calls = [lambda B: B.normal(1.0, 2.0, (5,)), lambda B: B.uniform(-1.0, 1.0, (5,)),
             lambda B: B.dropout_mask((4, 4), 0.6), lambda B: B.permutation(30), lambda B: B.randint(0, 50, size = (6,))]
    for call in calls:
        seeded.seed(5)
        x = np.asarray(call(seeded))
        seeded.seed(5)
        assert np.array_equal(x, np.asarray(call(seeded)))


@pytest.mark.slow
def test_ac09_same_values_in_a_second_process(seeded):
    """AC-09: the sequence after B.seed(n) is the same in another process."""
    here = common.draw_sequence(21)
    code = "import json, r4common as c; print('RESULT:' + json.dumps(c.draw_sequence(21)))"
    assert common.result_of(common.run_python(code)) == here


# ------------------------------------------------------------------ AC-10

@pytest.mark.parametrize('call', [
    lambda B: B.normal(size = (6,)),
    lambda B: B.uniform(size = (6,)),
    lambda B: B.dropout_mask((3, 3), 0.5),
    lambda B: B.permutation(20),
    lambda B: B.randint(0, 100, size = (6,)),
], ids = ['normal', 'uniform', 'dropout_mask', 'permutation', 'randint'])
def test_ac10_np_random_seed_between_draws_changes_nothing(seeded, call):
    """AC-10: np.random.seed(...) between two backend draws does not change the backend's sequence."""
    B = seeded
    B.seed(8)
    call(B)
    expected = np.asarray(call(B))
    B.seed(8)
    call(B)
    np.random.seed(12345)
    assert np.array_equal(np.asarray(call(B)), expected)


def test_ac10_np_random_seed_before_the_first_draw_changes_nothing(seeded):
    """AC-10: seeding numpy's generator differently before two identical backend runs gives equal values."""
    B = seeded
    np.random.seed(1)
    B.seed(4)
    a = B.normal(size = (5,))
    np.random.seed(2)
    B.seed(4)
    assert np.array_equal(a, B.normal(size = (5,)))


@pytest.mark.parametrize('kind', common.MODEL_KINDS)
def test_ac10_building_a_model_leaves_numpy_state_alone(seeded, kind):
    """AC-10: np.random.get_state() is identical before and after building each model."""
    before = np.random.get_state()
    common.MAKERS[kind]()
    assert same_np_state(before, np.random.get_state())


@pytest.mark.parametrize('kind', ['mlp', 'cnn', 'lstm'])
def test_ac10_fit_with_shuffling_and_dropout_leaves_numpy_state_alone(seeded, kind):
    """AC-10: a fit with shuffling (and dropout where the model has it) leaves numpy's state alone."""
    model = common.MAKERS[kind]()
    x, y  = common.make_data(kind)
    before = np.random.get_state()
    model.fit(x, y, batch_size = 5, epochs = 2, shuffle_data = True)
    model.evaluate(x, y, batch_size = 5, shuffle_data = True)
    assert same_np_state(before, np.random.get_state())


def test_ac10_data_utilities_leave_numpy_state_alone(seeded):
    """AC-10: shuffle_data, train_test_split, KMeans.fit and gen_mult_sequence_xtyt leave numpy's state alone."""
    from ztlearn.utils import shuffle_data, train_test_split, gen_mult_sequence_xtyt
    from ztlearn.ml.clustering import KMeans
    x = np.arange(60, dtype = float).reshape(30, 2)
    y = np.arange(30)
    before = np.random.get_state()
    shuffle_data(x, y)
    shuffle_data(x, y, random_seed = 3)
    train_test_split(x, y)
    train_test_split(x, y, random_seed = 3)
    KMeans(n_clusters = 2, max_iter = 5).fit(x)
    KMeans(n_clusters = 2, max_iter = 5, random_state = 3).fit(x)
    gen_mult_sequence_xtyt(4)
    assert same_np_state(before, np.random.get_state())


# ------------------------------------------------------------------ AC-11

@pytest.mark.parametrize('bad', [True, False, 1.5, '1', [1], (1,)], ids = repr)
def test_ac11_seed_rejects_non_integers(seeded, bad):
    """AC-11: B.seed(True), B.seed(1.5), B.seed('1') and other non-integers raise TypeError."""
    with pytest.raises(TypeError):
        seeded.seed(bad)


def test_ac11_seed_rejects_negative_numbers(seeded):
    """AC-11: B.seed(-1) raises ValueError."""
    with pytest.raises(ValueError):
        seeded.seed(-1)


def test_ac11_bad_seed_changes_no_state(seeded):
    """AC-11 / section 9: a rejected seed leaves the generator where it was."""
    B = seeded
    B.seed(6)
    expected = B.normal(size = (4,))
    B.seed(6)
    for bad in (True, 1.5, '1', -1):
        with pytest.raises((TypeError, ValueError)):
            B.seed(bad)
    assert np.array_equal(B.normal(size = (4,)), expected)


def test_ac11_seed_returns_none_and_accepts_none_and_zero(seeded):
    """AC-11: seed returns None; seed(None) works; seed(0) is valid and differs from an operating system seed."""
    B = seeded
    assert B.seed(0) is None
    a = B.normal(size = (6,))
    B.seed(0)
    assert np.array_equal(a, B.normal(size = (6,)))
    assert B.seed(None) is None
    assert not np.array_equal(a, B.normal(size = (6,)))
    B.seed(None)
    x = B.normal(size = (6,))
    B.seed(None)
    assert not np.array_equal(x, B.normal(size = (6,)))


def test_ac11_seed_is_in_all(B):
    """AC-11: 'seed' is in the backend's __all__ (numpy_backend.__all__) and an attribute of the package."""
    from ztlearn.backend import numpy_backend
    assert 'seed' in numpy_backend.__all__
    assert callable(B.seed)
    assert len(set(numpy_backend.__all__)) == len(numpy_backend.__all__)


# ------------------------------------------------------------------ AC-12

@pytest.mark.slow
def test_ac12_unseeded_processes_draw_different_values():
    """AC-12: two fresh processes that draw B.normal(size = 8) without seeding print different values."""
    code = ("import json; from ztlearn import backend as B\n"
            "print('RESULT:' + json.dumps(B.normal(size = 8).tolist()))")
    a = common.result_of(common.run_python(code))
    b = common.result_of(common.run_python(code))
    assert len(a) == len(b) == 8 and a != b


# ------------------------------------------------------------------ AC-13

@pytest.mark.parametrize('kind', ['mlp', 'cnn', 'lstm'])
def test_ac13_seeded_training_is_reproducible_in_one_process(seeded, kind):
    """AC-13: B.seed(s), build, fit 3 epochs with shuffling: identical loss list on a second run, different for another seed."""
    first  = common.fit_losses(kind, 5)
    second = common.fit_losses(kind, 5)
    other  = common.fit_losses(kind, 6)
    assert len(first) == 3 and all(np.isfinite(first))
    assert first == second
    assert first != other


@pytest.mark.slow
@pytest.mark.parametrize('kind', ['mlp', 'cnn', 'lstm'])
def test_ac13_seeded_training_is_reproducible_across_processes(seeded, kind):
    """AC-13: the loss list of a seeded run is identical (==) in a second process."""
    here = common.fit_losses(kind, 5)
    code = "import json, r4common as c; print('RESULT:' + json.dumps(c.fit_losses({!r}, 5)))".format(kind)
    assert common.result_of(common.run_python(code, timeout = 900)) == here


# ------------------------------------------------------------------ AC-14

FORBIDDEN = {'seed', 'normal', 'uniform', 'random', 'rand', 'randn', 'randint', 'permutation', 'shuffle', 'choice',
             'binomial', 'random_sample'}


def forbidden_calls(source):
    """ (line, text) of each np.random.<forbidden>(...) call, also through aliases and from-imports """
    tree = ast.parse(source)
    numpy_names, random_names, found = set(), set(), []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                if a.name == 'numpy':
                    numpy_names.add(a.asname or 'numpy')
                elif a.name == 'numpy.random':
                    if a.asname:
                        random_names.add(a.asname)
                    else:
                        numpy_names.add('numpy')
        elif isinstance(node, ast.ImportFrom):
            if node.module == 'numpy':
                for a in node.names:
                    if a.name == 'random':
                        random_names.add(a.asname or 'random')
            elif node.module == 'numpy.random':
                for a in node.names:
                    if a.name in FORBIDDEN:
                        found.append((node.lineno, 'from numpy.random import ' + a.name))
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr in FORBIDDEN):
            continue
        base = node.func.value
        if isinstance(base, ast.Name) and base.id in random_names:
            found.append((node.lineno, '{}.{}'.format(base.id, node.func.attr)))
        elif isinstance(base, ast.Attribute) and base.attr == 'random' and isinstance(base.value, ast.Name) \
                and base.value.id in numpy_names:
            found.append((node.lineno, '{}.random.{}'.format(base.value.id, node.func.attr)))
    return found


def library_files():
    files = []
    for folder, dirs, names in os.walk(LIB):
        dirs[:] = [d for d in dirs if d != '__pycache__']
        files += [os.path.join(folder, n) for n in names if n.endswith('.py')]
    return sorted(files)


def test_ac14_scan_covers_the_library():
    """Guard: the scan sees the library files (including the backend and datasets)."""
    rel = [os.path.relpath(f, LIB) for f in library_files()]
    assert len(rel) >= 40
    assert any(r.startswith('backend') for r in rel) and any(r.startswith('datasets') for r in rel)


def test_ac14_checker_detects_each_form():
    """Guard: the scan finds each forbidden form and accepts the allowed ones."""
    bad = ["import numpy as np\nnp.random.seed(0)", "import numpy\nnumpy.random.normal(0, 1, 3)",
           "from numpy.random import rand", "from numpy import random as r\nr.randint(3)",
           "import numpy as np\nnp.random.permutation(4)", "import numpy.random as npr\nnpr.shuffle(x)"]
    for src in bad:
        assert forbidden_calls(src), src
    good = ["import numpy as np\ng = np.random.default_rng(1)\ng.normal()", "import numpy as np\nr = np.random.RandomState(2)\nr.permutation(3)",
            "import random\nrandom.seed(1)", "import numpy as np\nnp.random.Generator(np.random.PCG64(1))"]
    for src in good:
        assert not forbidden_calls(src), src


def test_ac14_no_global_stream_or_seed_call_under_ztlearn():
    """AC-14: no .py under ztlearn/ calls np.random.seed or a global-stream function."""
    problems = []
    for f in library_files():
        with open(f, encoding = 'utf-8') as fh:
            problems += ['{}:{}: {}'.format(os.path.relpath(f, common.ROOT), n, t) for n, t in forbidden_calls(fh.read())]
    assert not problems, problems


# ------------------------------------------------------------------ AC-15

def test_ac15_shuffle_data_with_a_seed_is_the_legacy_permutation(seeded):
    """AC-15: shuffle_data(x, y, random_seed = s) is x[i], y[i] with i = RandomState(s).permutation(len(x))."""
    from ztlearn.utils import shuffle_data
    x = np.arange(80, dtype = float).reshape(40, 2)
    y = np.arange(40)
    for s in (0, 5, 123):
        i = np.random.RandomState(s).permutation(len(x))
        seeded.seed(1)
        xs, ys = shuffle_data(x, y, random_seed = s)
        assert np.array_equal(xs, x[i]) and np.array_equal(ys, y[i])
        seeded.seed(2)
        xs2, ys2 = shuffle_data(x, y, random_seed = s)
        assert np.array_equal(xs2, xs) and np.array_equal(ys2, ys)


def test_ac15_train_test_split_with_a_seed_splits_that_order(seeded):
    """AC-15: train_test_split(..., random_seed = s) splits x[i]; B.seed does not matter."""
    from ztlearn.utils import train_test_split
    x = np.arange(60, dtype = float).reshape(20, 3)
    y = np.arange(20)
    i = np.random.RandomState(5).permutation(20)
    cut = int(0.8 * 20)
    for b_seed in (1, 2):
        seeded.seed(b_seed)
        xtr, xte, ytr, yte = train_test_split(x, y, random_seed = 5)
        assert np.array_equal(xtr, x[i][:cut]) and np.array_equal(xte, x[i][cut:])
        assert np.array_equal(ytr, y[i][:cut]) and np.array_equal(yte, y[i][cut:])


def test_ac15_the_pinned_split_of_the_unit_suite_is_unchanged(seeded):
    """AC-15 / FR-05: train_test_split(random_seed = 5) on 10 samples gives the 2.0.0 split."""
    from ztlearn.utils import train_test_split
    x = np.arange(10).reshape(10, 1)
    x_train, x_test, _, _ = train_test_split(x, np.arange(10), test_size = 0.3, random_seed = 5)
    assert x_train[:, 0].tolist() == [9, 5, 2, 4, 7, 1, 0]
    assert x_test[:, 0].tolist() == [8, 6, 3]


def test_ac15_kfold_split_with_a_seed_keeps_its_order(seeded):
    """FR-05: kfold_split(shuffle = True, random_seed = s) folds the order of RandomState(s).permutation."""
    from ztlearn.utils.data_utils import kfold_split
    x = np.arange(50, dtype = float).reshape(25, 2)
    y = np.arange(25)
    i = np.random.RandomState(9).permutation(25)
    seeded.seed(1)
    xf, yf = kfold_split(x, y, n_splits = 5, shuffle = True, random_seed = 9)
    assert np.array_equal(np.concatenate(xf), x[i]) and np.array_equal(np.concatenate(yf), y[i])


def test_ac15_without_a_seed_the_backend_generator_is_used(seeded):
    """AC-15: random_seed = None: shuffle_data and train_test_split repeat after the same B.seed and vary with it."""
    from ztlearn.utils import shuffle_data, train_test_split
    B = seeded
    x = np.arange(100, dtype = float).reshape(50, 2)
    y = np.arange(50)

    B.seed(9)
    a = shuffle_data(x, y)
    B.seed(9)
    b = shuffle_data(x, y)
    assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])

    B.seed(9)
    a = train_test_split(x, y)
    B.seed(9)
    b = train_test_split(x, y)
    assert all(np.array_equal(p, q) for p, q in zip(a, b))

    orders = set()
    for s in range(6):
        B.seed(s)
        orders.add(tuple(shuffle_data(x, y)[1].tolist()))
    assert len(orders) > 1


def test_ac15_kmeans_without_a_random_state_follows_b_seed(seeded):
    """AC-15: KMeans(random_state = None).fit gives identical results after the same B.seed and varies with it."""
    from ztlearn.ml.clustering import KMeans
    B = seeded
    x = np.random.RandomState(0).randn(60, 2)

    def centroids(s):
        B.seed(s)
        return np.array(KMeans(n_clusters = 3, max_iter = 1).fit(x))

    assert np.array_equal(centroids(4), centroids(4))
    assert len({tuple(centroids(s).ravel().tolist()) for s in range(8)}) > 1


def test_ac15_kmeans_with_a_random_state_ignores_b_seed(seeded):
    """AC-15: KMeans(random_state = s) gives the same labels whatever B.seed was."""
    from ztlearn.ml.clustering import KMeans
    B = seeded
    x = np.random.RandomState(0).randn(60, 2)

    def labels(b_seed):
        B.seed(b_seed)
        c = np.array(KMeans(n_clusters = 3, max_iter = 10, random_state = 7).fit(x))
        return np.argmin(np.linalg.norm(x[:, None, :] - c[None], axis = 2), axis = 1)

    assert np.array_equal(labels(1), labels(2))
    assert np.array_equal(labels(1), labels(None))


def test_ac15_random_state_with_a_seed_is_the_legacy_generator(seeded):
    """Section 4.2: B.random_state(seed) permutes like np.random.RandomState(seed); with None it follows B.seed."""
    B = seeded
    assert np.array_equal(B.random_state(3).permutation(12), np.random.RandomState(3).permutation(12))
    B.seed(5)
    a = B.random_state(None).permutation(12)
    B.seed(5)
    assert np.array_equal(a, B.random_state(None).permutation(12))
