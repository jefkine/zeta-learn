# -*- coding: utf-8 -*-
"""REFAC-008 AC-18: weight files are backend independent (both directions, with and without optimizer state) and resume
on torch is bit-for-bit."""

import numpy as np
import pytest

import t8common as common

NO_DROPOUT = {'mlp': {'dropout': False}, 'cnn': {'dropout': False}}


def build(backend, kind, seed, optimizer = 'adam', mode = 'manual', **extra):
    from ztlearn import backend as B
    B.set_backend(backend)
    B.set_floatx('float64')
    common.set_mode(mode)
    B.seed(seed)
    return common.make_model(kind, optimizer, **dict(NO_DROPOUT.get(kind, {}), **extra))


@pytest.mark.parametrize('with_optimizer', [False, True], ids = ['weights-only', 'with-optimizer'])
@pytest.mark.parametrize('source, target', [('numpy', 'torch'), ('torch', 'numpy')])
@pytest.mark.parametrize('kind', ['mlp', 'cnn', 'emb', 'lstm'])
def test_ac18_file_written_on_one_backend_loads_on_the_other(tmp_path, kind, source, target, with_optimizer):
    """AC-18: a model trained 3 batches on one backend and saved, loaded into the same architecture on the other backend, gives
    predict results that agree within 1e-10 (float64); with optimizer = True, 3 further batches on each side give parameters that
    agree within 1e-9 relative + 1e-9 absolute."""
    x, _ = common.make_data(kind)

    model = build(source, kind, 3)
    common.train(model, kind, 0, 3)
    path  = model.save_weights(str(tmp_path / 'ck'), optimizer = with_optimizer)
    pred_source = common.to_np(model.predict(x[:4]))

    other = build(target, kind, 99)
    other.load_weights(path, optimizer = with_optimizer)
    pred_target = common.to_np(other.predict(x[:4]))
    assert pred_target.shape == pred_source.shape
    assert np.allclose(pred_target, pred_source, rtol = 1e-10, atol = 1e-10), np.max(np.abs(pred_target - pred_source))
    for a, b in zip(common.param_list(model), common.param_list(other)):
        assert np.allclose(a, b, rtol = 1e-12, atol = 1e-12)

    if with_optimizer:
        from ztlearn import backend as B
        common.train(other, kind, 3, 3)                       # the target backend is still active
        target_params = common.param_list(other)
        B.set_backend(source)
        common.set_mode('manual')
        common.train(model, kind, 3, 3)
        for i, (a, b) in enumerate(zip(common.param_list(model), target_params)):
            common.assert_close(b, a, rtol = 1e-9, atol = 1e-9, label = 'parameter {}'.format(i))


@pytest.mark.parametrize('source, target', [('numpy', 'torch'), ('torch', 'numpy')])
def test_ac18_buffers_travel_with_the_file(tmp_path, source, target):
    """AC-18: layer buffers (batch normalisation running statistics) are loaded across backends."""
    model = build(source, 'mlp', 3)
    common.train(model, 'mlp', 0, 3)
    path   = model.save_weights(str(tmp_path / 'b'))
    expect = {l.name + '/' + k: common.to_np(v) for l in model.layers for k, v in l.buffers().items() if v is not None}
    other  = build(target, 'mlp', 50)
    other.load_weights(path)
    got    = {l.name + '/' + k: common.to_np(v) for l in other.layers for k, v in l.buffers().items() if v is not None}
    assert expect and got.keys() == expect.keys()
    for k in expect:
        assert np.allclose(got[k], expect[k], rtol = 1e-12, atol = 1e-12), k


def test_ac18_loaded_values_are_tensors_of_the_model_dtype_on_torch(tmp_path):
    """AC-18: after loading a numpy-backend file on torch the parameters are tensors of the model's float type."""
    model = build('numpy', 'mlp', 3)
    common.train(model, 'mlp', 0, 2)
    path = model.save_weights(str(tmp_path / 'f'))
    from ztlearn import backend as B
    for floatx in ('float32', 'float64'):
        B.set_backend('torch')
        B.set_floatx(floatx)
        other = common.make_model('mlp', dropout = False)
        other.load_weights(path)
        assert all(common.is_tensor(p.value) and B.dtype(p.value) == floatx for p in other.parameters())


@pytest.mark.parametrize('mode', ['manual', 'auto'])
@pytest.mark.parametrize('optimizer', ['adam', 'sgd_momentum'])
@pytest.mark.parametrize('kind', ['mlp', 'cnn'])
def test_ac18_resumed_training_on_torch_matches_uninterrupted_bit_for_bit(tmp_path, kind, optimizer, mode):
    """AC-18: on torch, 6 batches in one run == 3 batches, save_weights(optimizer = True), a fresh compiled model,
    load_weights(optimizer = True), 3 more batches: the parameters are bit-for-bit identical (both modes)."""
    run1 = build('torch', kind, 10, optimizer, mode)
    common.train(run1, kind, 0, 6)

    run2 = build('torch', kind, 10, optimizer, mode)
    common.train(run2, kind, 0, 3)
    path = run2.save_weights(str(tmp_path / 'ck'), optimizer = True)

    resumed = build('torch', kind, 55, optimizer, mode)
    resumed.load_weights(path, optimizer = True)
    common.train(resumed, kind, 3, 3)
    ref, got = common.param_dict(run1), common.param_dict(resumed)
    assert ref.keys() == got.keys()
    for name in ref:
        assert ref[name].dtype == got[name].dtype and np.array_equal(ref[name], got[name]), name
