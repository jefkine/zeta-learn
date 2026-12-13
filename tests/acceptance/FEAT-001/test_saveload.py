# -*- coding: utf-8 -*-
"""FEAT-001 AC-09: save_weights / load_weights cover the parameters, buffers and optimizer state of nested layers (model M2)."""

import os

import numpy as np
import pytest

import f1common as common


def trained_m2(backend_name, steps = 2, weight_seed = 700):
    common.setup(backend_name, 'manual', 'float64')
    model = common.build_model('m2', weight_seed = weight_seed)
    x, y  = common.model_data('m2', n = 6)
    common.train_steps(model, x, y, steps)
    return model, x, y


def read_file(path):
    with np.load(path, allow_pickle = False) as f:
        return {k: np.array(f[k]) for k in f.files}


def predictions(model, x):
    return common.to_np(model.predict(x))


def test_ac09_file_holds_nested_parameters_buffers_and_optimizer_state(tmp_path):
    """AC-09: after 2 training batches, save_weights(path, optimizer = True) writes the nested parameter and buffer keys of section 5 and optimizer state for every nested parameter."""
    model, x, y = trained_m2('numpy')
    path = model.save_weights(str(tmp_path / 'w'), optimizer = True)
    assert path.endswith('.npz') and os.path.exists(path)
    arrays = read_file(path)
    for name in common.M2_PARAMS:
        assert name in arrays, name
        assert arrays[name].shape == common.param_values(model)[name].shape
    for key in common.BN_KEYS:
        assert key in arrays, key
    assert arrays['residual_1/batchnormalization_1/running_mean'].shape == (2,)
    assert arrays['residual_1/batchnormalization_1/running_var'].shape == (2,)
    for name in common.M2_PARAMS:
        prefix = '__optimizer__/{}/'.format(name)
        state  = [k for k in arrays if k.startswith(prefix)]
        assert prefix + 't' in state, name
        assert len(state) > 1, name
        assert int(arrays[prefix + 't']) == 2, name
    assert '__optimizer__/class' in arrays
    assert int(arrays['__ztlearn__/format']) == 1


def test_ac09_keys_are_the_parameter_names_and_layer_buffers_only(tmp_path):
    """AC-09 (4.3): the weight keys are exactly the format key, the parameter names and <layer>/<buffer>; nothing else without the optimizer."""
    model, x, y = trained_m2('numpy')
    arrays = read_file(model.save_weights(str(tmp_path / 'w')))
    assert sorted(arrays) == sorted(['__ztlearn__/format'] + common.M2_PARAMS + common.BN_KEYS[2:])


@pytest.mark.parametrize('backend_name', common.BACKENDS)
def test_ac09_load_reproduces_predictions_and_the_next_training_step(tmp_path, backend_name):
    """AC-09: a new M2 with other weights, after load_weights(path, optimizer = True), gives the same predictions bit-for-bit and the same parameters after one more identical training batch within 1e-12."""
    common.need(backend_name)
    saved, x, y = trained_m2(backend_name)
    path = saved.save_weights(str(tmp_path / 'w'), optimizer = True)
    common.setup(backend_name, 'manual', 'float64')
    fresh = common.build_model('m2', weight_seed = 999)
    assert not np.array_equal(common.param_values(fresh)['dense_1/weights'], common.param_values(saved)['dense_1/weights'])
    fresh.load_weights(path, optimizer = True)
    common.assert_equal(predictions(fresh, x), predictions(saved, x), 'predictions')
    a, b = common.param_values(saved), common.param_values(fresh)
    for name in a:
        common.assert_equal(b[name], a[name], name)
    common.train_steps(saved, x, y, 1, first_epoch = 3)
    common.train_steps(fresh, x, y, 1, first_epoch = 3)
    a, b = common.param_values(saved), common.param_values(fresh)
    for name in a:
        common.assert_close(b[name], a[name], 0., 1e-12, name)
    for key in ('running_mean', 'running_var'):
        common.assert_close(getattr(common.find(fresh, 'residual_1/batchnormalization_1'), key),
                            getattr(common.find(saved, 'residual_1/batchnormalization_1'), key), 0., 1e-12, key)


@pytest.mark.parametrize('writer,reader', [('numpy', 'torch'), ('torch', 'numpy')])
def test_ac09_a_file_written_on_one_backend_loads_on_the_other(tmp_path, writer, reader):
    """AC-09: a file written on numpy loads on torch and the reverse; predictions agree within 1e-9."""
    common.need('torch')
    saved, x, y = trained_m2(writer)
    path = saved.save_weights(str(tmp_path / 'w'), optimizer = True)
    reference = predictions(saved, x)
    ref_params = common.param_values(saved)
    common.setup(reader, 'manual', 'float64')
    fresh = common.build_model('m2', weight_seed = 999)
    fresh.load_weights(path, optimizer = True)
    common.assert_close(predictions(fresh, x), reference, 1e-9, 1e-12, 'predictions')
    for name, value in common.param_values(fresh).items():
        common.assert_close(value, ref_params[name], 1e-12, 1e-12, name)


REMOVED = ['residual_1/conv2d_1/weights', 'residual_1/conv2d_1/bias', 'residual_1/batchnormalization_1/gamma',
           'residual_1/batchnormalization_1/beta']


@pytest.mark.parametrize('key', REMOVED)
def test_ac09_file_with_a_nested_key_removed_raises_and_changes_nothing(tmp_path, key):
    """AC-09: a file with a nested key removed raises ValueError and changes nothing (parameters, running statistics)."""
    saved, x, y = trained_m2('numpy')
    arrays = read_file(saved.save_weights(str(tmp_path / 'w')))
    del arrays[key]
    bad = str(tmp_path / 'bad.npz')
    np.savez(bad, **arrays)
    target, tx, ty = trained_m2('numpy', steps = 1, weight_seed = 321)
    before = common.param_values(target)
    stats  = [a.copy() for a in (common.to_np(common.find(target, 'residual_1/batchnormalization_1').running_mean),
                                  common.to_np(common.find(target, 'residual_1/batchnormalization_1').running_var))]
    with pytest.raises(ValueError):
        target.load_weights(bad)
    after = common.param_values(target)
    for name in before:
        assert np.array_equal(before[name], after[name]), name
    bn = common.find(target, 'residual_1/batchnormalization_1')
    assert np.array_equal(common.to_np(bn.running_mean), stats[0]) and np.array_equal(common.to_np(bn.running_var), stats[1])


@pytest.mark.parametrize('key', ['residual_1/conv2d_1/weights', 'residual_1/batchnormalization_1/gamma'])
def test_ac09_file_with_a_nested_shape_changed_raises_and_changes_nothing(tmp_path, key):
    """AC-09: a file with a nested parameter of another shape raises ValueError and changes nothing."""
    saved, x, y = trained_m2('numpy')
    arrays = read_file(saved.save_weights(str(tmp_path / 'w')))
    arrays[key] = np.concatenate([arrays[key], arrays[key][:1]])
    bad = str(tmp_path / 'bad.npz')
    np.savez(bad, **arrays)
    target, tx, ty = trained_m2('numpy', steps = 1, weight_seed = 321)
    before = common.param_values(target)
    with pytest.raises(ValueError):
        target.load_weights(bad)
    after = common.param_values(target)
    for name in before:
        assert np.array_equal(before[name], after[name]), name


def test_ac09_optimizer_state_of_nested_parameters_with_two_slashes_round_trips(tmp_path):
    """AC-09 (section 7): optimizer state keyed by names with two or more '/' saves and loads (the key is split at the last '/')."""
    saved, x, y = trained_m2('numpy')
    path = saved.save_weights(str(tmp_path / 'w'), optimizer = True)
    state_before = saved.optimizer.state_dict()
    common.setup('numpy', 'manual', 'float64')
    fresh = common.build_model('m2', weight_seed = 5)
    fresh.load_weights(path, optimizer = True)
    state_after = fresh.optimizer.state_dict()
    assert sorted(state_after['parameters']) == sorted(state_before['parameters']) == sorted(common.M2_PARAMS)
    for name, entry in state_before['parameters'].items():
        assert state_after['parameters'][name]['t'] == entry['t']
        for field, array in entry['state'].items():
            common.assert_equal(state_after['parameters'][name]['state'][field], array, name + '/' + field)
