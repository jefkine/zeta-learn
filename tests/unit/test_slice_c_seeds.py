"""
Seeded helpers keep their results from commit 7707026 without seeding numpy's global generator.
The expected values were produced by the committed (np.random.seed based) versions of
shuffle_data / train_test_split / KMeans.
"""

import numpy as np

from ztlearn.utils import shuffle_data, train_test_split
from ztlearn.ml.clustering import KMeans


def _global_state_equal(before):
    after = np.random.get_state()
    return before[0] == after[0] and np.array_equal(before[1], after[1]) and before[2:] == after[2:]


def test_train_test_split_seed_matches_committed_values():
    x = np.arange(10).reshape(10, 1)
    y = np.arange(10)
    before = np.random.get_state()

    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size = 0.3, random_seed = 5)

    assert x_train[:, 0].tolist() == [9, 5, 2, 4, 7, 1, 0]
    assert x_test[:, 0].tolist()  == [8, 6, 3]
    assert y_train.tolist()       == [9, 5, 2, 4, 7, 1, 0]
    assert _global_state_equal(before)


def test_shuffle_data_seed_matches_committed_values():
    x = np.arange(10).reshape(10, 1)
    y = np.arange(10)
    before = np.random.get_state()

    _, shuffled = shuffle_data(x, y, random_seed = 3)

    assert shuffled.tolist() == [5, 4, 1, 2, 9, 6, 7, 0, 3, 8]
    assert _global_state_equal(before)


def test_kmeans_random_state_matches_committed_values():
    data   = np.random.RandomState(1).randn(30, 2)
    before = np.random.get_state()

    centroids = KMeans(3, random_state = 4).fit(data)

    expected = [[-0.3942863072, -0.7055304107], [0.5768730867, 0.0039507892], [-0.5522873288, 1.6458111491]]
    assert np.allclose(centroids, expected, atol = 1e-9)
    assert _global_state_equal(before)
