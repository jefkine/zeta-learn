# -*- coding: utf-8 -*-
"""FEAT-008 AC-01 (values, types, export), AC-02 (errors) and AC-03 (agreement with the model). Expected values: math.exp(loss / length)
from the spec, and the model's own log-probabilities computed here in plain Python from its logits."""

import math
import random

import pytest

import f8common as common


def ppx():
    from ztlearn.utils import perplexity
    return perplexity


# ------------------------------------------------------------------ AC-01

def test_ac01_perplexity_is_exported_from_utils_and_in_all_and_defined_in_tokenizer():
    """AC-01: perplexity imports from ztlearn.utils, is in ztlearn.utils.__all__ exactly once, is defined in ztlearn/utils/tokenizer.py, and `from ztlearn.utils import *` gives it."""
    import ztlearn.utils as utils
    assert utils.__all__.count('perplexity') == 1
    assert ppx().__module__ == 'ztlearn.utils.tokenizer'
    ns = {}
    exec('from ztlearn.utils import *', ns)
    assert 'perplexity' in ns and 'CharTokenizer' in ns and 'next_token_pairs' in ns and 'minibatches' in ns


def test_ac01_the_only_name_added_to_utils_all_is_perplexity_and_none_is_removed():
    """AC-01 / FR-07: the names of ztlearn.utils.__all__ at 88a3e4a are all still there, and perplexity is among the new ones (names added by later tasks are tolerated)."""
    import json, os
    import ztlearn.utils as utils
    with open(os.path.join(common.HERE, 'utils_all_88a3e4a.json')) as f:
        before = json.load(f)
    assert len(before) == 30 and 'CharTokenizer' in before
    assert set(before) <= set(utils.__all__)
    assert 'perplexity' in [n for n in utils.__all__ if n not in before]


def test_ac01_section_5_values():
    """AC-01 / section 5: perplexity(0.0) == 1.0; perplexity(log 4) == 4 (1e-12); perplexity(64 log 10, 64) == 10 (1e-9); the list case gives [1.0, 2.0]; perplexity(1e6) is inf."""
    p = ppx()
    assert p(0.0) == 1.0
    assert abs(p(math.log(4)) - 4.0) <= 1e-12
    assert abs(p(64 * math.log(10), 64) - 10.0) <= 1e-9
    got = p([0.0, math.log(2)], 1)
    assert type(got) is list and got[0] == 1.0 and abs(got[1] - 2.0) <= 1e-12
    r = p(1e6)
    assert type(r) is float and r == math.inf


def test_ac01_default_length_is_one():
    """AC-01 / section 4: length defaults to 1."""
    assert abs(ppx()(math.log(7)) - 7.0) <= 1e-12 * 7


def test_ac01_edge_cases_of_section_8():
    """AC-01 / section 8: a loss of 0 gives 1.0; an integer loss is accepted; a negative loss gives a value below 1; a huge loss gives inf; an empty list gives an empty list; a tuple gives a list."""
    p = ppx()
    assert p(0) == 1.0 and type(p(0)) is float
    assert abs(p(2) - math.exp(2)) <= 1e-12 * math.exp(2)
    assert type(p(3, 3)) is float and abs(p(3, 3) - math.e) <= 1e-12 * math.e
    neg = p(-1.5)
    assert 0 < neg < 1 and abs(neg - math.exp(-1.5)) <= 1e-12
    assert p(1e9, 1) == math.inf and p(710.0) == math.inf
    assert p([]) == [] and type(p([])) is list
    t = p((0.0, math.log(2)))
    assert type(t) is list and t[0] == 1.0 and abs(t[1] - 2.0) <= 1e-12
    assert p(()) == []


def test_ac01_accepts_numpy_floats_and_the_values_fit_returns():
    """AC-01 / section 8: numpy floats (scalars, and a list of them) are accepted and the result is a Python float / list of floats."""
    import numpy as np
    p = ppx()
    for v in (np.float64(1.25), np.float32(1.25)):
        r = p(v, 5)
        assert type(r) is float and abs(r - math.exp(float(v) / 5)) <= 1e-12
    r = p([np.float64(0.5), np.float64(2.5)], 2)
    assert type(r) is list and all(type(x) is float for x in r)
    assert abs(r[0] - math.exp(0.25)) <= 1e-12 and abs(r[1] - math.exp(1.25)) <= 1e-12


LOSSES  = [-3.0, -0.25, 0.0, 1e-9, 0.5, 1.0, 2.718281828, 10.0, 77.7, 250.0, 700.0]
LENGTHS = [1, 2, 3, 7, 16, 64, 1000]


@pytest.mark.parametrize('length', LENGTHS)
def test_ac01_equals_exp_of_loss_over_length_on_a_grid(length):
    """AC-01: perplexity(loss, length) equals math.exp(loss / length) within 1e-12 relative for a grid of losses and lengths; a list gives the same values elementwise; the type is float."""
    p = ppx()
    for loss in LOSSES:
        want = math.exp(loss / length)
        got  = p(loss, length)
        assert type(got) is float
        assert abs(got - want) <= 1e-12 * abs(want), (loss, length, got, want)
    many = p(LOSSES, length)
    assert type(many) is list and len(many) == len(LOSSES)
    for loss, got in zip(LOSSES, many):
        assert type(got) is float and abs(got - math.exp(loss / length)) <= 1e-12 * math.exp(loss / length)


def test_ac01_the_input_list_is_not_changed():
    """AC-01: the list given is left as it was."""
    data = [0.5, 1.5]
    ppx()(data, 2)
    assert data == [0.5, 1.5]


# ------------------------------------------------------------------ AC-02

@pytest.mark.parametrize('length', [0, -1, -64, 1.5, 0.5, '3', None, True, False, [2]])
def test_ac02_bad_length_raises_value_error_naming_the_argument(length):
    """AC-02 / section 9: a length that is not an integer of at least 1 (a bool is not accepted) raises ValueError whose message names `length`."""
    with pytest.raises(ValueError, match = 'length'):
        ppx()(1.0, length)


@pytest.mark.parametrize('bad', [True, False, None, 'a', '1.0', [[1.0]], [1.0, [2.0]], [True], [1.0, None], (1.0, 'x'), float('nan'), [0.5, float('nan')],
                                 1j, {}, {1: 2}])
def test_ac02_bad_loss_raises_value_error_naming_the_argument(bad):
    """AC-02 / section 9: a loss that is not a real number or a list or tuple of real numbers (a bool, None, a string, a nested list, a complex number, a dict), or that is nan, raises ValueError whose message names `loss`."""
    with pytest.raises(ValueError, match = 'loss'):
        ppx()(bad, 1)


def test_ac02_numpy_nan_is_rejected_and_a_bad_length_is_still_an_error_for_a_list():
    """AC-02: np.float64('nan') raises ValueError; a bad length raises ValueError also when the loss is a list."""
    import numpy as np
    with pytest.raises(ValueError, match = 'loss'):
        ppx()(np.float64('nan'))
    with pytest.raises(ValueError, match = 'length'):
        ppx()([1.0, 2.0], 0)


def test_ac02_errors_are_raised_before_anything_is_returned_for_empty_list_with_bad_length():
    """AC-02: an empty list with length 0 is still a ValueError about length."""
    with pytest.raises(ValueError, match = 'length'):
        ppx()([], 0)


# ------------------------------------------------------------------ AC-03

VOCAB, MAXLEN, EMB, LAYERS, HEADS = 11, 8, 16, 2, 4


@pytest.mark.parametrize('backend_name', ['numpy', 'torch'])
@pytest.mark.parametrize('length', [8, 5])
def test_ac03_perplexity_of_the_batch_loss_equals_exp_of_the_mean_negative_log_probability(backend_name, length):
    """AC-03: for a small GPT in float64 and a batch of windows, perplexity(test_on_batch loss, length) equals exp(mean over every token of -log p(right next token)), the log-probabilities computed here from the logits, within 1e-9 relative."""
    from ztlearn import backend as B
    from ztlearn.dl.models import GPT
    if backend_name == 'torch':
        pytest.importorskip('torch')
    B.set_backend(backend_name)
    B.set_floatx('float64')
    B.set_differentiation('manual')
    B.seed(5)
    model = GPT(VOCAB, MAXLEN, EMB, LAYERS, HEADS)
    model.compile()
    rng = random.Random(3)
    x = [[rng.randrange(VOCAB) for _ in range(length)] for _ in range(6)]
    y = [[rng.randrange(VOCAB) for _ in range(length)] for _ in range(6)]
    import numpy as np
    xa, ya = np.array(x, dtype = np.int64), np.array(y, dtype = np.int64)
    logits = B.to_numpy(model.predict(xa)).astype('float64').tolist()
    want   = math.exp(common.numpy_nll_per_token(logits, y))
    loss, _ = model.test_on_batch(xa, ya)
    got = ppx()(loss, length)
    assert type(got) is float
    assert abs(got - want) <= 1e-9 * want, (got, want)
    # the untrained model is near uniform: the perplexity is of the order of the vocabulary size, not of its power by the length
    assert 0.3 * VOCAB < got < 3 * VOCAB


@pytest.mark.parametrize('backend_name', ['numpy', 'torch'])
def test_ac03_the_statistics_of_fit_give_a_list_of_perplexities(backend_name):
    """AC-03 / AC-01: perplexity(fit's train_loss list, length) is, for each epoch, exp(loss / length); a model that learns a constant sequence has falling perplexity."""
    from ztlearn import backend as B
    from ztlearn.dl.models import GPT
    from ztlearn.optimizers import register_opt
    if backend_name == 'torch':
        pytest.importorskip('torch')
    B.set_backend(backend_name)
    B.set_floatx('float64')
    B.seed(5)
    model = GPT(VOCAB, MAXLEN, EMB, 1, 2)
    model.compile(optimizer = register_opt(optimizer_name = 'adam', lr = 0.01))
    x = [[(i + t) % VOCAB for t in range(MAXLEN)] for i in range(32)]
    y = [[(i + t + 1) % VOCAB for t in range(MAXLEN)] for i in range(32)]
    import numpy as np
    x, y = np.array(x, dtype = np.int64), np.array(y, dtype = np.int64)
    stats = model.fit(x, y, batch_size = 16, epochs = 3, validation_data = (x, y))
    got = ppx()(stats['train_loss'], MAXLEN)
    assert type(got) is list and len(got) == 3
    for loss, g in zip(stats['train_loss'], got):
        assert abs(g - math.exp(float(loss) / MAXLEN)) <= 1e-12 * g
    vgot = ppx()(stats['valid_loss'], MAXLEN)
    assert len(vgot) == 3 and vgot[-1] < vgot[0]
