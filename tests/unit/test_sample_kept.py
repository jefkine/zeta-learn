import numpy as np

from ztlearn import backend as B
from ztlearn.dl.models.choice import sample_kept, sample_token


def test_count_one_keeps_only_the_largest(numpy_only):
    logits = np.array([[0.1, 2.0, 0.5], [3.0, -1.0, 0.0]], dtype = 'float32')
    B.seed(3)
    out = B.to_numpy(sample_kept(logits, 1.0, 1))
    assert out.tolist() == [1, 0]


def test_count_all_matches_sample_token_with_no_top_k(numpy_only):
    logits = np.array([[0.1, 2.0, 0.5, 1.0]] * 4, dtype = 'float32')
    B.seed(5)
    a = B.to_numpy(sample_kept(logits, 0.7, 4))
    B.seed(5)
    b = B.to_numpy(sample_token(logits, 0.7, None, 4))
    assert a.tolist() == b.tolist()


def test_only_kept_logits_are_drawn(numpy_only):
    logits = np.array([[5.0, 4.0, 0.0, -2.0]] * 50, dtype = 'float32')
    B.seed(1)
    out = B.to_numpy(sample_kept(logits, 5.0, 2))
    assert set(out.tolist()) <= {0, 1}
