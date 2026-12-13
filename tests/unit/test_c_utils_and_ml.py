import numpy as np
import pytest

from ztlearn import backend as B
from ztlearn.utils import one_hot, unhot, normalize, minibatches, train_test_split, shuffle_data
from ztlearn.utils.data_utils import clip_gradients, imbalanced_dataset, polynomial_features, z_score, min_max
from ztlearn.utils.sequence_utils import gen_mult_sequence_xtyt, gen_mult_sequence_xtym
from ztlearn.utils.text_utils import gen_char_sequence_xtym, gen_char_sequence_xtyt, pad_sequence
from ztlearn.ml.clustering import KMeans
from ztlearn.ml.decomposition import PCA
from ztlearn.ml.regression import LinearRegression


def test_one_hot_and_unhot_hand_values():
    labels = np.array([2, 0, 1])
    expected = np.array([[0., 0., 1.], [1., 0., 0.], [0., 1., 0.]])
    assert np.array_equal(one_hot(labels), expected)
    assert one_hot(labels, 4).shape == (3, 4)
    assert np.array_equal(unhot(expected), labels)


def test_normalize_leaves_zero_rows_and_does_not_write_input():
    data = np.array([[3., 4.], [0., 0.]])
    data.flags.writeable = False
    assert np.allclose(normalize(data), [[0.6, 0.8], [0., 0.]])


def test_clip_gradients_returns_clipped_copy():
    grad = np.array([-3., 0.5, 2.])
    assert np.array_equal(clip_gradients(grad), [-1., 0.5, 1.])


def test_imbalanced_dataset_keeps_first_remainder_of_digit():
    data   = np.arange(6.).reshape(6, 1)
    labels = np.array([1, 7, 7, 2, 7, 7])
    kept_data, kept_labels = imbalanced_dataset(data, labels, 7, 1)
    assert np.array_equal(kept_labels, [1, 7, 2])
    assert np.array_equal(kept_data[:, 0], [0., 1., 3.])


def test_polynomial_features_degree_two_hand_values():
    inputs = np.array([[2., 3.]])
    # combinations with replacement of (x0, x1) up to degree 2, bias first
    assert np.array_equal(polynomial_features(inputs), [[1., 2., 3., 4., 6., 9.]])


def test_polynomial_features_keeps_float32():
    assert B.dtype(polynomial_features(B.asarray(np.ones((2, 2), dtype = 'float32')))) == 'float32'


def test_range_helpers():
    data = np.array([[0., 5.], [10., 15.]])
    assert np.array_equal(min_max(data), [[0., 1/3], [2/3, 1.]])
    assert np.allclose(z_score(data, axis = 0), [[-1., -1.], [1., 1.]])


def test_shuffle_with_seed_matches_randomstate_and_leaves_global_stream():
    data, labels = np.arange(10.).reshape(10, 1), np.arange(10)
    np.random.seed(11)
    before = np.random.get_state()[1].copy()
    np.random.seed(11)
    shuffled, _ = shuffle_data(data, labels, random_seed = 3)
    assert np.array_equal(shuffled[:, 0], np.random.RandomState(3).permutation(10))
    assert np.array_equal(np.random.get_state()[1], before)


def test_minibatches_draw_one_backend_permutation_and_leave_numpy_global_state_alone():
    data, labels = np.arange(8.).reshape(8, 1), np.arange(8)
    state = np.random.get_state()[1].copy()
    B.seed(4)
    batches = list(minibatches(data, labels, 3, True))
    B.seed(4)
    order = B.permutation(8)
    assert [len(b[0]) for b in batches] == [3, 3, 2]
    assert np.array_equal(np.concatenate([b[1] for b in batches]), order)
    assert np.array_equal(np.random.get_state()[1], state)


def test_train_test_split_cut_off_accepts_numpy_integer():
    data, labels = np.arange(20.).reshape(10, 2), np.arange(10)
    parts = train_test_split(data, labels, shuffle = False, cut_off = np.int64(2))
    assert [len(p) for p in parts] == [2, 2, 2, 2]


def test_gen_mult_sequences_shapes_and_seed_repeat():
    B.seed(1); x, y, lookup = gen_mult_sequence_xtyt(4, 5, 6)
    B.seed(1); x2, y2, _    = gen_mult_sequence_xtyt(4, 5, 6)
    x, y, x2, y2 = (B.to_numpy(a) for a in (x, y, x2, y2))
    assert (x.shape, y.shape, lookup) == ((4, 5, 30), (4, 5, 30), 30)
    assert np.array_equal(x, x2) and np.array_equal(y, y2)
    assert np.all(y[:, -1, 1] == 1)
    assert np.array_equal(y[:, :-1], x[:, 1:])
    xp, ym, _ = gen_mult_sequence_xtym(3, 5, 6)
    assert B.shape(xp) == (3, 4, 30) and B.shape(ym) == (3, 30) and B.dtype(ym) == 'int64'


def test_char_sequences_hand_values():
    x, y, n = gen_char_sequence_xtym('abcab', 2, 1)
    # chars a,b,c -> 0,1,2; windows 'ab'->c, 'bc'->a, 'ca'->b
    assert n == 3 and x.shape == (3, 2, 3) and y.shape == (3, 3)
    assert np.array_equal(y, [[0, 0, 1], [1, 0, 0], [0, 1, 0]])
    assert np.array_equal(x[0], [[1, 0, 0], [0, 1, 0]])
    xt, yt, _ = gen_char_sequence_xtyt('abcab', 2, 1)
    assert np.array_equal(yt[0], [[0, 1, 0], [0, 0, 1]])


def test_pad_sequence_hand_values():
    assert np.array_equal(pad_sequence([1, 2, 3], 5), [0, 0, 1, 2, 3])
    assert np.array_equal(pad_sequence([1, 2, 3], 5, padding = 'post'), [1, 2, 3, 0, 0])
    assert np.array_equal(pad_sequence([1, 2, 3, 4], 2, truncating = 'post'), [3, 4])


def test_kmeans_seeded_does_not_touch_global_stream_and_separates_blobs():
    blobs = np.vstack([np.zeros((5, 2)), np.full((5, 2), 10.)])
    B.seed(9)
    state = np.random.get_state()[1].copy()
    centroids = KMeans(2, random_state = 0).fit(blobs)
    assert np.array_equal(np.random.get_state()[1], state)
    assert sorted(centroids[:, 0].tolist()) == [0., 10.]


def test_pca_variance_matches_covariance_eigenvalues():
    rng = np.random.RandomState(0)
    data = rng.randn(30, 3) * [3., 1., 0.1]
    pca = PCA(2)
    transformed = pca.fit_transform(data)
    eigenvalues = np.sort(np.linalg.eigvalsh(np.cov(data.T)))[::-1]
    assert transformed.shape == (30, 2)
    assert np.allclose(pca.components_variance, eigenvalues[:2])


def test_linear_regression_ols_recovers_exact_line():
    inputs  = np.arange(10.).reshape(10, 1)
    targets = 2. * inputs[:, 0] + 1.
    model = LinearRegression()
    model.fit_OLS(inputs, targets)
    assert np.allclose(model.weights.value, [1., 2.])
    assert np.allclose(model.predict(inputs), targets)


