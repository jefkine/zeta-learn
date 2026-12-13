# -*- coding: utf-8 -*-
"""FEAT-001 AC-04 (modes and backends), AC-05 (training) and AC-10 (release of traced values) for the models M1 and M2."""

import numpy as np
import pytest

import f1common as common


# ------------------------------------------------------------------ AC-04

def grads_for(kind, backend_name, mode):
    common.setup(backend_name, mode, 'float64')
    model = common.build_model(kind)
    x, y  = common.model_data(kind)
    return common.engine_grads(model, x, y)


def assert_grads_close(got, ref, label):
    assert list(got) == list(ref), label
    for name in ref:
        common.assert_close(got[name], ref[name], 1e-9, 1e-12, '{} {}'.format(label, name))


@pytest.mark.parametrize('kind', ['m1', 'm2'])
def test_ac04_numpy_auto_gradients_equal_manual(kind):
    """AC-04: parameter gradients from the engine in auto mode on numpy agree with manual within 1e-9 relative plus 1e-12 absolute."""
    loss_m, manual = grads_for(kind, 'numpy', 'manual')
    loss_a, auto   = grads_for(kind, 'numpy', 'auto')
    assert len(manual) == (10 if kind == 'm1' else 8)
    assert loss_a == pytest.approx(loss_m, rel = 1e-9, abs = 1e-12)
    assert_grads_close(auto, manual, 'numpy auto')


@pytest.mark.parametrize('kind', ['m1', 'm2'])
@pytest.mark.parametrize('mode', ['manual', 'auto'])
def test_ac04_torch_gradients_equal_numpy_manual(kind, mode):
    """AC-04: on torch, manual and auto gradients agree with numpy manual (same weights) within the same tolerance."""
    common.need('torch')
    loss_ref, ref = grads_for(kind, 'numpy', 'manual')
    loss, got     = grads_for(kind, 'torch', mode)
    assert loss == pytest.approx(loss_ref, rel = 1e-9, abs = 1e-12)
    assert_grads_close(got, ref, 'torch ' + mode)


@pytest.mark.parametrize('kind', ['m1', 'm2'])
@pytest.mark.parametrize('backend_name', common.BACKENDS)
def test_ac04_auto_training_never_calls_a_hand_written_backward(monkeypatch, backend_name, kind):
    """AC-04: in auto mode on either backend, 3 training batches run with backward of every layer class (containers included) replaced by a function that raises."""
    common.need(backend_name)
    common.setup(backend_name, 'auto', 'float64')
    model = common.build_model(kind)
    common.forbid_manual_backward(monkeypatch, model)
    assert {'Residual'} <= {type(l).__name__ for l in model.all_layers()}
    x, y   = common.model_data(kind)
    before = common.param_values(model)
    stats  = common.train_steps(model, x, y, 3)
    assert all(np.isfinite(l) for l, a in stats)
    after  = common.param_values(model)
    assert all(not np.array_equal(before[n], after[n]) for n in before)


def test_ac04_manual_mode_does_call_the_container_backward(monkeypatch):
    """AC-04 (control): the raising replacement is effective, i.e. manual mode fails with it (the test above is not vacuous)."""
    common.setup('numpy', 'manual', 'float64')
    model = common.build_model('m1')
    common.forbid_manual_backward(monkeypatch, model)
    x, y = common.model_data('m1')
    with pytest.raises(AssertionError):
        common.train_steps(model, x, y, 1)


# ------------------------------------------------------------------ AC-05

def separable_problem(n = 120, seed = 77):
    """ 3 classes, 6 features, class k has a large mean along its own pair of axes """
    rng    = np.random.RandomState(seed)
    labels = np.arange(n) % 3
    centre = np.zeros((3, 6))
    for k in range(3):
        centre[k, 2 * k:2 * k + 2] = 2.0
    return centre[labels] + 0.3 * rng.randn(n, 6), np.eye(3)[labels]


@pytest.mark.parametrize('backend_name,mode', common.CONFIGS, ids = common.CONFIG_IDS)
def test_ac05_m1_training_lowers_the_loss_and_changes_every_parameter(backend_name, mode):
    """AC-05: M1 on a separable 3-class problem (120 samples) reaches a lower loss after 30 train_on_batch calls with adam, in the four configurations; every parameter of nested layers changed; float32 parameters stay float32."""
    common.need(backend_name)
    common.setup(backend_name, mode, 'float32')
    model = common.build_model('m1', weight_seed = 41)
    x, y  = separable_problem()
    before_loss, _ = model.test_on_batch(x, y)
    before = common.param_values(model)
    assert all(v.dtype == np.float32 for v in before.values())
    stats  = common.train_steps(model, x, y, 30)
    assert all(np.isfinite(l) for l, a in stats)
    after_loss, after_acc = model.test_on_batch(x, y)
    assert after_loss < before_loss, (before_loss, after_loss)
    after = common.param_values(model)
    assert list(after) == common.M1_PARAMS
    for name in after:
        assert after[name].dtype == np.float32, name
        assert not np.array_equal(after[name], before[name]), name + ' did not change'
    assert after_acc > 0.5


def test_ac05_float64_parameters_stay_float64():
    """AC-05 (section 8): in float64 the nested parameters stay float64 after training (numpy, manual)."""
    common.setup('numpy', 'manual', 'float64')
    model = common.build_model('m1', weight_seed = 41)
    x, y  = separable_problem()
    common.train_steps(model, x, y, 3)
    assert all(v.dtype == np.float64 for v in common.param_values(model).values())


@pytest.mark.parametrize('backend_name,mode', common.CONFIGS, ids = common.CONFIG_IDS)
def test_ac05_m2_trains_with_batch_normalization_inside_a_residual(backend_name, mode):
    """AC-05 (section 8): M2 (image input, Conv2D with padding same, BatchNormalization in a Residual) trains: finite losses, every parameter changed."""
    common.need(backend_name)
    common.setup(backend_name, mode, 'float64')
    model  = common.build_model('m2')
    x, y   = common.model_data('m2', n = 8)
    before = common.param_values(model)
    stats  = common.train_steps(model, x, y, 3)
    assert all(np.isfinite(l) for l, a in stats)
    after = common.param_values(model)
    assert all(not np.array_equal(before[n], after[n]) for n in before)


# ------------------------------------------------------------------ AC-10

@pytest.mark.parametrize('kind', ['m1', 'm2'])
@pytest.mark.parametrize('backend_name', common.BACKENDS)
def test_ac10_nothing_traced_is_kept_after_a_training_batch(backend_name, kind):
    """AC-10: after train_on_batch in auto mode, no attribute of any layer of all_layers() (searched through lists, tuples and dicts) is a Variable (numpy) or a tensor that requires grad or has a grad_fn (torch)."""
    common.need(backend_name)
    common.setup(backend_name, 'auto', 'float64')
    model = common.build_model(kind)
    x, y  = common.model_data(kind)
    common.train_steps(model, x, y, 2)
    layers = model.all_layers()
    assert len(layers) > len(model.layers)
    assert common.leftovers(layers, backend_name) == []


@pytest.mark.parametrize('backend_name', common.BACKENDS)
def test_ac10_release_covers_a_model_whose_layers_list_was_assigned_directly(backend_name):
    """AC-10: the same holds for a model object whose layers list was assigned directly (as the combined GAN models do)."""
    from ztlearn.dl.models import Sequential
    common.need(backend_name)
    common.setup(backend_name, 'auto', 'float64')
    inner = common.build_model('m1', compile_model = False)
    combined = Sequential()
    combined.layers = list(inner.layers)
    combined.compile(loss = 'categorical_crossentropy', optimizer = common.optimizer())
    x, y = common.model_data('m1')
    common.train_steps(combined, x, y, 2)
    layers = combined.all_layers()
    assert [l.name for l in layers] == [n for n, c in common.M1_ALL]
    assert common.leftovers(layers, backend_name) == []


def test_ac10_the_scan_is_not_vacuous_without_release(monkeypatch):
    """AC-10 (control): after a traced forward pass on numpy the scan does find Variables, so an empty result after training is meaningful."""
    from ztlearn import backend as B
    from ztlearn.differentiation import get_engine
    common.setup('numpy', 'auto', 'float64')
    model = common.build_model('m1')
    x, y  = common.model_data('m1')
    engine = get_engine()
    engine.gradients(model, model.objective, common.as_input(x), common.as_input(y))
    found = common.leftovers(model.all_layers(), 'numpy')
    engine.release(model)
    assert found, 'no Variable found before release'
    assert common.leftovers(model.all_layers(), 'numpy') == []
