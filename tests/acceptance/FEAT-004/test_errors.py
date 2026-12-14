# -*- coding: utf-8 -*-
"""FEAT-004 AC-10: errors. IndexError for a label outside [0, C) (a negative label does not count from the end), ValueError for a label
shape that does not match and for logits that are not 2-D or 3-D; raised by forward, backward and accuracy alike, on both backends, in
both modes."""

import numpy as np
import pytest

import f4common as common

METHODS = ['forward', 'backward', 'accuracy']


def call(obj, method, z, y):
    return getattr(obj, method)(z, y)


def good(shape):
    rng = np.random.RandomState(601)
    return rng.randn(*shape), rng.randint(0, shape[-1], shape[:-1]).astype(np.int64)


# (id, logits shape, position (flat index) and bad value)
INDEX_CASES = [('minus1-2d', (4, 5), 2, -1), ('c-2d', (4, 5), 3, 5), ('far-2d', (4, 5), 0, 1000000), ('minus-far-2d', (4, 5), 1, -1000000),
               ('minus1-3d', (2, 3, 5), 4, -1), ('c-3d', (2, 3, 5), 5, 5), ('far-3d', (2, 3, 5), 0, 1000000),
               ('c1-minus1', (3, 1), 1, -1), ('c1-c', (3, 1), 2, 1), ('c2-c', (3, 2), 0, 2), ('batch1-minus1', (1, 5), 0, -1),
               ('last-position-c', (2, 3, 5), 5, 5)]
INDEX_IDS = [c[0] for c in INDEX_CASES]


@pytest.mark.parametrize('form', ['int64', 'int32', 'float64', 'list'])
@pytest.mark.parametrize('method', METHODS)
@pytest.mark.parametrize('backend_name, mode', common.CONFIGS, ids = common.CONFIG_IDS)
@pytest.mark.parametrize('case', INDEX_CASES, ids = INDEX_IDS)
def test_ac10_a_label_outside_the_classes_raises_index_error(case, backend_name, mode, method, form):
    """AC-10 / section 9: a label of -1, C or far out of range (any integer width, float whole number or list) raises IndexError from forward, backward and accuracy, on both backends, in both modes; a negative label never gives a value."""
    cid, shape, position, bad = case
    common.need(backend_name)
    common.setup(backend_name, mode, 'float64')
    z, y = good(shape)
    y = np.zeros(shape[:-1], dtype = np.int64) if shape[-1] == 1 else y
    y.reshape(-1)[position] = bad
    labels = common.native_labels(common.label_variants(y)[form])
    with pytest.raises(IndexError):
        call(common.objective(), method, common.logits_in(z, 'float64'), labels)


@pytest.mark.parametrize('method', METHODS)
@pytest.mark.parametrize('backend_name', common.BACKENDS)
def test_ac10_uint8_labels_out_of_range_raise_index_error(backend_name, method):
    """AC-10: a uint8 label equal to C (or 250 for C = 5) raises IndexError too."""
    common.need(backend_name)
    common.setup(backend_name, 'manual', 'float64')
    z, y = good((4, 5))
    for bad in (5, 250):
        y2 = y.astype(np.uint8)
        y2[1] = bad
        with pytest.raises(IndexError):
            call(common.objective(), method, common.logits_in(z, 'float64'), common.native_labels(y2))


def test_ac10_the_in_range_neighbours_of_the_bad_values_are_accepted():
    """AC-10 (control): labels 0 and C - 1 are accepted, so the errors above come from the range check and not from the setup."""
    common.setup('numpy', 'manual', 'float64')
    for shape in [(4, 5), (2, 3, 5)]:
        z, y = good(shape)
        y.reshape(-1)[0] = 0
        y.reshape(-1)[1] = 4
        for method in METHODS:
            call(common.objective(), method, common.logits_in(z, 'float64'), y)


SHAPE_CASES = [('n1-for-2d', (4, 5), (4, 1)), ('onehot-for-2d', (4, 5), (4, 5)), ('too-long-2d', (4, 5), (5,)), ('too-short-2d', (4, 5), (3,)),
               ('n-for-3d', (2, 3, 5), (2,)), ('flat-for-3d', (2, 3, 5), (6,)), ('onehot-for-3d', (2, 3, 5), (2, 3, 5)), ('t-wrong-3d', (2, 3, 5), (2, 4)),
               ('n-wrong-3d', (2, 3, 5), (3, 3)), ('scalar-for-2d', (4, 5), ())]
SHAPE_IDS = [c[0] for c in SHAPE_CASES]


@pytest.mark.parametrize('form', ['int64', 'float32', 'list'])
@pytest.mark.parametrize('method', METHODS)
@pytest.mark.parametrize('backend_name, mode', common.CONFIGS, ids = common.CONFIG_IDS)
@pytest.mark.parametrize('case', SHAPE_CASES, ids = SHAPE_IDS)
def test_ac10_a_label_shape_that_does_not_match_raises_value_error(case, backend_name, mode, method, form):
    """AC-10 / section 9: labels whose shape is not the shape of the logits without the last axis ((N, 1) for (N, C), (N,) for (N, T, C), one-hot (N, C), too long, too short, a scalar) raise ValueError from forward, backward and accuracy, on both backends, in both modes."""
    cid, logits_shape, label_shape = case
    common.need(backend_name)
    common.setup(backend_name, mode, 'float64')
    z = np.random.RandomState(602).randn(*logits_shape)
    y = np.zeros(label_shape, dtype = np.int64)
    labels = common.native_labels(common.label_variants(y)[form]) if label_shape != () else common.native_labels(y.astype(form if form != 'list' else 'int64'))
    with pytest.raises(ValueError):
        call(common.objective(), method, common.logits_in(z, 'float64'), labels)


DIM_CASES = [('1d', (5,), (), ), ('1d-with-labels-of-the-same-length', (5,), (5,)), ('4d', (2, 2, 3, 4), (2, 2, 3)), ('4d-flat-labels', (2, 2, 3, 4), (2,)),
             ('0d', (), ())]
DIM_IDS = [c[0] for c in DIM_CASES]


@pytest.mark.parametrize('method', METHODS)
@pytest.mark.parametrize('backend_name, mode', common.CONFIGS, ids = common.CONFIG_IDS)
@pytest.mark.parametrize('case', DIM_CASES, ids = DIM_IDS)
def test_ac10_logits_that_are_not_2d_or_3d_raise_value_error(case, backend_name, mode, method):
    """AC-10 / section 9: logits with 0, 1 or 4 dimensions raise ValueError from forward, backward and accuracy, whatever the labels, on both backends, in both modes."""
    cid, logits_shape, label_shape = case
    common.need(backend_name)
    common.setup(backend_name, mode, 'float64')
    z = np.random.RandomState(603).randn(*logits_shape) if logits_shape else np.array(0.5)
    y = np.zeros(label_shape, dtype = np.int64)
    with pytest.raises(ValueError):
        call(common.objective(), method, common.logits_in(z, 'float64'), common.native_labels(y))


@pytest.mark.parametrize('backend_name, mode', common.CONFIGS, ids = common.CONFIG_IDS)
def test_ac10_a_bad_label_in_a_batch_raises_and_leaves_the_model_untouched(backend_name, mode):
    """AC-10 / section 9: train_on_batch with a label outside [0, C) raises IndexError in each configuration; the parameters are bit-for-bit as they were and no gradient is left; test_on_batch raises IndexError too; afterwards a good batch still trains."""
    common.need(backend_name)
    common.setup(backend_name, mode, 'float64')
    model = common.dense_model(features = 4)
    rng = np.random.RandomState(604)
    x, y = rng.randn(6, 4), rng.randint(0, 3, 6)
    before = common.param_values(model)
    for bad in (-1, 3):
        y2 = y.copy()
        y2[2] = bad
        with pytest.raises(IndexError):
            model.train_on_batch(x, y2, epoch_num = 1, batch_num = 0, batch_size = 6)
        assert all(p.grad is None for p in model.parameters())
        for name, v in common.param_values(model).items():
            assert np.array_equal(v, before[name]), name
        with pytest.raises(IndexError):
            model.test_on_batch(x, y2)
    loss, acc = model.train_on_batch(x, y, epoch_num = 1, batch_num = 1, batch_size = 6)
    assert np.isfinite(loss)
    assert any(not np.array_equal(v, before[n]) for n, v in common.param_values(model).items())
