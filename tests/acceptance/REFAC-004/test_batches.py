# -*- coding: utf-8 -*-
"""REFAC-004 acceptance tests: minibatches as a generator, num_batches, evaluate (AC-22 .. AC-24)."""

import inspect
import math
import tracemalloc

import numpy as np
import pytest

import r4common as common


def utils():
    import ztlearn.utils as U
    return U


def data(n, cols = 3):
    """ data whose first column is the sample id, and labels equal to the id, so pairing can be checked """
    x = np.arange(n * cols, dtype = float).reshape(n, cols)
    x[:, 0] = np.arange(n)
    return x, np.arange(n, dtype = float)


# ------------------------------------------------------------------ AC-22

def test_ac22_minibatches_returns_a_generator():
    """AC-22: minibatches(...) returns a generator (inspect.isgenerator), with and without shuffling."""
    x, y = data(10)
    for shuffle in (False, True):
        assert inspect.isgenerator(utils().minibatches(x, y, 4, shuffle))


@pytest.mark.parametrize('n, size', [(10, 4), (12, 4), (7, 10), (1, 5), (9, 1)])
def test_ac22_without_shuffle_the_batches_are_consecutive_slices(n, size):
    """AC-22: without shuffle the batches are consecutive slices in order; the last one is short when sizes do not divide."""
    x, y = data(n)
    batches = list(utils().minibatches(x, y, size, False))
    assert len(batches) == math.ceil(n / size)
    for k, (bx, by) in enumerate(batches):
        assert np.array_equal(bx, x[k * size:(k + 1) * size])
        assert np.array_equal(by, y[k * size:(k + 1) * size])
    assert len(batches[-1][0]) == n - size * (len(batches) - 1)


@pytest.mark.parametrize('n, size', [(10, 4), (12, 4), (7, 10), (1, 5), (50, 7)])
def test_ac22_with_shuffle_every_sample_once_and_rows_stay_paired(seeded, n, size):
    """AC-22: with shuffle every sample appears exactly once and data and label rows stay paired."""
    seeded.seed(2)
    x, y = data(n)
    batches = list(utils().minibatches(x, y, size, True))
    assert len(batches) == math.ceil(n / size)
    for bx, by in batches:
        assert len(bx) == len(by) <= size
        assert np.array_equal(bx[:, 0], by)
        assert np.array_equal(bx[:, 1:], x[by.astype(int), 1:])
    ids = np.concatenate([by for _, by in batches]).astype(int)
    assert sorted(ids.tolist()) == list(range(n))
    assert all(len(bx) == size for bx, _ in batches[:-1])


def test_ac22_shuffle_order_is_one_backend_permutation_draw(seeded):
    """AC-22: the order comes from one B.permutation draw per call of minibatches."""
    B = seeded
    x, y = data(23)
    B.seed(7)
    perm = np.asarray(B.permutation(23))
    after_one_draw = B.normal(size = (3,))

    B.seed(7)
    batches = list(utils().minibatches(x, y, 5, True))
    order = np.concatenate([by for _, by in batches]).astype(int)
    assert np.array_equal(order, perm)
    assert np.array_equal(B.normal(size = (3,)), after_one_draw)       # exactly one draw was made


def test_ac22_each_call_draws_a_new_order(seeded):
    """AC-22: two calls of minibatches give two draws (two different orders for 50 samples)."""
    seeded.seed(1)
    x, y = data(50)
    a = np.concatenate([by for _, by in utils().minibatches(x, y, 10, True)])
    b = np.concatenate([by for _, by in utils().minibatches(x, y, 10, True)])
    assert not np.array_equal(a, b)


def test_ac22_no_shuffle_does_not_touch_the_generator(seeded):
    """AC-22: without shuffle no draw is made."""
    B = seeded
    x, y = data(20)
    B.seed(3)
    expected = B.normal(size = (3,))
    B.seed(3)
    list(utils().minibatches(x, y, 6, False))
    assert np.array_equal(B.normal(size = (3,)), expected)


def test_ac22_batches_are_made_when_asked_for(seeded):
    """AC-22: the generator makes each batch when asked: changing the data between two next() calls shows in the next batch."""
    x, y = data(12)
    gen = utils().minibatches(x, y, 4, False)
    first = next(gen)
    assert np.array_equal(first[0], x[:4])
    x[4:8] = -1.0
    second = next(gen)
    assert np.array_equal(second[0], np.full((4, 3), -1.0))


def test_ac22_zero_samples_yield_nothing():
    """AC-22: num_batches(0, b) == 0 and minibatches over zero samples yields nothing."""
    U = utils()
    assert U.num_batches(0, 4) == 0
    assert list(U.minibatches(np.zeros((0, 3)), np.zeros((0,)), 4, False)) == []
    assert list(U.minibatches(np.zeros((0, 3)), np.zeros((0,)), 4, True)) == []


@pytest.mark.parametrize('n, size, expected', [(10, 3, 4), (9, 3, 3), (1, 5, 1), (0, 4, 0), (8, 8, 1), (8, 9, 1)])
def test_ac22_num_batches_values(n, size, expected):
    """AC-22: num_batches values (10, 3) -> 4, (9, 3) -> 3, (1, 5) -> 1, (0, 4) -> 0; ceil(n / size)."""
    result = utils().num_batches(n, size)
    assert result == expected and type(result) is int


@pytest.mark.parametrize('bad', [0, -1, 2.5, '3', None])
def test_ac22_num_batches_rejects_a_bad_batch_size_at_the_call(bad):
    """AC-22: a batch_size that is not an int >= 1 raises ValueError from num_batches at the call."""
    with pytest.raises(ValueError):
        utils().num_batches(10, bad)


@pytest.mark.parametrize('shuffle', [False, True])
@pytest.mark.parametrize('bad', [0, -1, 2.5])
def test_ac22_minibatches_rejects_a_bad_batch_size_by_the_first_next(bad, shuffle):
    """AC-22: ValueError for batch_size of 0, -1, 2.5 from minibatches no later than the first next."""
    x, y = data(10)
    with pytest.raises(ValueError):
        next(utils().minibatches(x, y, bad, shuffle))


def test_ac22_unequal_lengths_keep_raising():
    """Section 4.5: data and labels of different lengths keep raising (AssertionError, as at a045fdc)."""
    x, y = data(10)
    with pytest.raises(AssertionError):
        list(utils().minibatches(x, y[:8], 4, False))


def test_ac22_num_batches_is_exported_from_utils():
    """AC-22: num_batches is importable from ztlearn.utils and is in its __all__."""
    from ztlearn.utils import num_batches, minibatches
    import ztlearn.utils as U
    assert callable(num_batches) and 'num_batches' in U.__all__ and 'minibatches' in U.__all__


def test_ac22_minibatches_no_longer_supports_len_or_indexing():
    """Section 5: len() and indexing of the result of minibatches no longer work (it is a generator)."""
    x, y = data(10)
    gen = utils().minibatches(x, y, 4, False)
    with pytest.raises(TypeError):
        len(gen)
    with pytest.raises(TypeError):
        gen[0]


# ------------------------------------------------------------------ AC-23

def test_ac23_minibatches_over_a_large_array_makes_no_second_copy():
    """AC-23: data of shape (50,000, 200) float32 (40 MB) with labels: iterating minibatches(..., 100, True) to the
    end, keeping no batch, raises the tracemalloc peak by less than 4 MB."""
    rng    = np.random.RandomState(0)
    x      = rng.rand(50000, 200).astype(np.float32)
    y      = rng.rand(50000, 1).astype(np.float32)
    assert x.nbytes == 40000000
    count  = 0
    tracemalloc.start()
    try:
        tracemalloc.reset_peak()
        start, _ = tracemalloc.get_traced_memory()
        for bx, by in utils().minibatches(x, y, 100, True):
            count += 1
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert count == 500
    assert peak - start < 4e6, 'the peak rose by {:.1f} MB'.format((peak - start) / 1e6)


# ------------------------------------------------------------------ AC-24

def tiny_model():
    return common.make_mlp()


def tiny_data(n, seed = 5):
    rng = np.random.RandomState(seed)
    return rng.randn(n, 6), np.eye(3)[rng.randint(0, 3, n)]


@pytest.mark.parametrize('shuffle', [False, True])
def test_ac24_evaluate_reports_one_loss_and_accuracy_per_batch(float32_mode, shuffle):
    """AC-24: evaluate on 10 samples with batch_size = 4 gives valid_batches == 3, 3 losses and 3 accuracies."""
    model = tiny_model()
    x, y  = tiny_data(10)
    stats = model.evaluate(x, y, batch_size = 4, shuffle_data = shuffle)
    assert stats['valid_batches'] == 3 == utils().num_batches(10, 4)
    assert len(stats['valid_loss']) == 3 and len(stats['valid_acc']) == 3
    assert all(math.isfinite(float(v)) for v in stats['valid_loss'] + stats['valid_acc'])


def test_ac24_evaluate_with_one_batch_and_with_a_big_batch_size(float32_mode):
    """Section 8: batch_size larger than the data gives one short batch."""
    model = tiny_model()
    x, y  = tiny_data(10)
    stats = model.evaluate(x, y, batch_size = 128)
    assert stats['valid_batches'] == 1 and len(stats['valid_loss']) == 1 and len(stats['valid_acc']) == 1


def test_ac24_evaluate_verbose_prints_one_line_per_batch(float32_mode, capsys):
    """AC-24: evaluate(..., verbose = True) does not raise and prints 3 lines, each with that batch's loss and accuracy."""
    model = tiny_model()
    x, y  = tiny_data(10)
    stats = model.evaluate(x, y, batch_size = 4, shuffle_data = False, verbose = True)
    lines = [l for l in capsys.readouterr().out.splitlines() if 'loss' in l.lower()]
    assert stats['valid_batches'] == 3 and len(lines) == 3, lines
    for line, loss, acc in zip(lines, stats['valid_loss'], stats['valid_acc']):
        assert '{:.4f}'.format(float(loss)) in line, (line, loss)
        assert '{:.4f}'.format(float(acc)) in line, (line, acc)


@pytest.mark.parametrize('shuffle', [False, True])
def test_ac24_fit_trains_on_every_sample(float32_mode, shuffle):
    """AC-24: fit with a batch size that does not divide the data trains on every sample: the train_on_batch calls
    and their batch sizes are 4, 4, 2 per epoch and every sample is seen once per epoch."""
    model = tiny_model()
    x, y  = tiny_data(10)
    ids   = np.arange(10, dtype = float)
    x[:, 0] = ids
    seen  = []
    original = model.train_on_batch

    def spy(batch_x, batch_y, *args, **kwargs):
        seen.append(np.array(batch_x[:, 0]))
        return original(batch_x, batch_y, *args, **kwargs)

    model.train_on_batch = spy
    model.fit(x, y, batch_size = 4, epochs = 2, shuffle_data = shuffle)
    assert [len(s) for s in seen] == [4, 4, 2, 4, 4, 2]
    for epoch in (seen[:3], seen[3:]):
        assert sorted(np.concatenate(epoch).tolist()) == ids.tolist()


def test_ac24_fit_with_validation_data_and_big_batch(float32_mode):
    """Section 8: one sample and a batch_size larger than the data: one short batch per epoch."""
    model = tiny_model()
    x, y  = tiny_data(1)
    calls = []
    original = model.train_on_batch

    def spy(batch_x, batch_y, *args, **kwargs):
        calls.append(len(batch_x))
        return original(batch_x, batch_y, *args, **kwargs)

    model.train_on_batch = spy
    model.fit(x, y, batch_size = 64, epochs = 2)
    assert calls == [1, 1]
