# -*- coding: utf-8 -*-
"""REFAC-008 AC-13 (the torch engine contract) and AC-14 (auto mode on torch without hand-written backward passes,
no tape, dispatch)."""

import numpy as np
import pytest

import t8common as common

KINDS = common.MODEL_KINDS


def torch_auto(tb, floatx = 'float64'):
    tb.set_floatx(floatx)
    common.set_mode('auto')
    return tb


def built(kind, seed = 3, **kwargs):
    from ztlearn import backend as B
    B.seed(seed)
    return common.make_model(kind, **kwargs)


# ------------------------------------------------------------------ AC-13

def test_ac13_get_engine_returns_what_auto_engine_returns(tb, monkeypatch):
    """AC-13: in auto mode on torch get_engine() is the object the backend's auto_engine() returns, and is neither ManualEngine
    nor TapeEngine; in manual mode it is a ManualEngine."""
    from ztlearn.differentiation import get_engine, ManualEngine, TapeEngine
    from ztlearn.backend import torch_backend
    common.set_mode('manual')
    assert isinstance(get_engine(), ManualEngine)
    common.set_mode('auto')
    engine = get_engine()
    assert not isinstance(engine, (ManualEngine, TapeEngine))
    assert type(engine) is type(torch_backend.auto_engine())
    assert callable(engine.gradients) and callable(engine.release)
    sentinel = object()
    monkeypatch.setattr(torch_backend, 'auto_engine', lambda: sentinel)
    assert get_engine() is sentinel


@pytest.mark.parametrize('kind', KINDS)
def test_ac13_gradients_contract(tb, kind):
    """AC-13: gradients returns Python floats; every trainable parameter gets a plain tensor grad (requires_grad false) of the
    value's shape and dtype; no parameter value changes; frozen parameters are untouched; the grads equal the manual engine's
    on an identically seeded copy."""
    from ztlearn.differentiation import get_engine, ManualEngine
    torch_auto(tb)
    x, y = common.batch(kind)
    ref  = built(kind)
    common.set_mode('manual')
    ref_loss, ref_acc = ManualEngine().gradients(ref, ref.objective, x, y)
    ref_grads = {p.name: common.to_np(p.grad) for p in ref.parameters()}

    common.set_mode('auto')
    model  = built(kind)
    values = common.param_list(model)
    engine = get_engine()
    loss, acc = engine.gradients(model, model.objective, x, y)
    assert type(loss) is float and type(acc) is float
    assert loss == pytest.approx(ref_loss, rel = 1e-9, abs = 1e-12) and acc == pytest.approx(ref_acc, abs = 1e-12)
    for p, v in zip(model.parameters(), values):
        assert np.array_equal(common.to_np(p.value), v), 'a parameter value changed: ' + p.name
        assert not p.value.requires_grad
        assert common.is_tensor(p.grad) and not p.grad.requires_grad and p.grad.grad_fn is None, p.name
        assert tuple(p.grad.shape) == tuple(p.value.shape) and p.grad.dtype == p.value.dtype, p.name
        common.assert_close(p.grad, ref_grads[p.name], label = p.name)
    engine.release(model)
    common.assert_graph_free(model)


@pytest.mark.parametrize('floatx', ['float32', 'float64'])
def test_ac13_grad_dtype_follows_the_value_dtype(tb, floatx):
    """AC-13: the gradient has the dtype of its value under both float types."""
    from ztlearn.differentiation import get_engine
    torch_auto(tb, floatx)
    model = built('mlp')
    x, y  = common.batch('mlp')
    engine = get_engine()
    engine.gradients(model, model.objective, x, y)
    assert all(tb.dtype(p.grad) == floatx and tb.dtype(p.value) == floatx for p in model.parameters())
    engine.release(model)


def test_ac13_frozen_parameters_are_untouched_and_unused_parameters_get_zeros(tb):
    """AC-13: a frozen layer's parameters keep value and grad (None); a trainable parameter the loss does not depend on gets a
    zero grad of its shape and dtype."""
    from ztlearn.differentiation import get_engine
    torch_auto(tb)
    x, y = common.batch('mlp')
    model = built('mlp')
    model.layers[0].trainable = False
    frozen = [p for p in model.parameters() if not p.trainable]
    assert frozen
    values = {p.name: common.to_np(p.value) for p in frozen}
    engine = get_engine()
    engine.gradients(model, model.objective, x, y)
    for p in frozen:
        assert p.grad is None, p.name
        assert np.array_equal(common.to_np(p.value), values[p.name])
    assert all(p.grad is not None for p in model.parameters() if p.trainable)
    engine.release(model)

    from ztlearn import backend as B
    B.seed(3)
    model = common.user_model(with_unused = True)
    xs    = B.asarray(np.random.RandomState(1).randn(4, 6), dtype = 'float64')
    ys    = B.asarray(np.eye(3)[[0, 1, 2, 0]], dtype = 'float64')
    engine = get_engine()
    engine.gradients(model, model.objective, xs, ys)
    unused = [p for p in model.parameters() if p.name.endswith('/unused')][0]
    assert common.is_tensor(unused.grad) and tuple(unused.grad.shape) == (2, 2) and unused.grad.dtype == unused.value.dtype
    assert not unused.grad.requires_grad and np.all(common.to_np(unused.grad) == 0)
    assert any(np.any(common.to_np(p.grad) != 0) for p in model.parameters() if not p.name.endswith('/unused'))
    engine.release(model)


@pytest.mark.parametrize('kind', KINDS)
def test_ac13_release_leaves_no_graph_and_is_safe_twice_and_first(tb, kind):
    """AC-13: after gradients and release no parameter value, buffer or layer attribute requires grad or has a grad_fn;
    release is safe twice and before gradients."""
    from ztlearn.differentiation import get_engine
    torch_auto(tb)
    model  = built(kind)
    engine = get_engine()
    engine.release(model)
    x, y = common.batch(kind)
    engine.gradients(model, model.objective, x, y)
    engine.release(model)
    engine.release(model)
    common.assert_graph_free(model)
    for layer in model.layers:
        for k, v in layer.buffers().items():
            if v is not None:
                assert not v.requires_grad and v.grad_fn is None, k


def test_ac13_dropout_masks_and_running_statistics_carry_no_graph(tb):
    """AC-13 / section 8: with dropout and batch normalisation in auto mode, masks and running statistics hold no graph, and
    the running statistics change."""
    from ztlearn.differentiation import get_engine
    torch_auto(tb)
    for kind in ('mlp', 'cnn'):
        model = built(kind)
        x, y  = common.batch(kind)
        engine = get_engine()
        # running statistics are None until the first forward pass, so make one pass before recording
        engine.gradients(model, model.objective, x, y)
        engine.release(model)
        common.assert_graph_free(model)
        before = {l.name + k: common.to_np(v) for l in model.layers for k, v in l.buffers().items() if v is not None}
        assert before, 'no buffers exist after the first pass, so the test would pass vacuously'
        x2, y2 = common.batch(kind, 1)
        engine.gradients(model, model.objective, x2, y2)
        engine.release(model)
        common.assert_graph_free(model)
        after = {l.name + k: common.to_np(v) for l in model.layers for k, v in l.buffers().items() if v is not None}
        assert before.keys() == after.keys() and any(not np.array_equal(before[k], after[k]) for k in before)


@pytest.mark.parametrize('kind', ['mlp', 'cnn'])
def test_ac13_a_forward_pass_that_raises_leaves_no_graph_and_the_next_batch_works(tb, kind, monkeypatch):
    """AC-13: an exception in a forward pass in auto mode leaves no parameter requiring grad (through train_on_batch), and the
    next batch trains."""
    torch_auto(tb)
    model = built(kind)
    x, y  = common.make_data(kind)
    layer = model.layers[-2]
    original = type(layer).forward

    def failing(self, inputs, training = False):
        original(self, inputs, training)
        raise RuntimeError('boom')

    monkeypatch.setattr(type(layer), 'forward', failing)
    with pytest.raises(RuntimeError, match = 'boom'):
        model.train_on_batch(x[:4], y[:4], epoch_num = 1, batch_num = 0, batch_size = 4)
    common.assert_graph_free(model)
    monkeypatch.setattr(type(layer), 'forward', original)
    loss, acc = model.train_on_batch(x[:4], y[:4], epoch_num = 1, batch_num = 1, batch_size = 4)
    assert np.isfinite(loss) and type(loss) is float
    common.assert_graph_free(model)


def test_ac13_the_tape_is_not_used(tb, monkeypatch):
    """FR-05: in auto mode on torch no autodiff.Variable is constructed during training."""
    from ztlearn import autodiff
    torch_auto(tb)
    created = []
    original = autodiff.Variable.__init__

    def counting(self, *args, **kwargs):
        created.append(1)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(autodiff.Variable, '__init__', counting)
    model = built('mlp')
    common.train(model, 'mlp', 0, 2)
    assert not created


# ------------------------------------------------------------------ AC-14

@pytest.mark.parametrize('kind', KINDS)
def test_ac14_models_train_in_auto_mode_without_any_hand_written_backward(tb, kind, monkeypatch):
    """AC-14: with every layer, activation and objective backward replaced by functions that raise, each model trains on torch in
    auto mode and its loss on a fixed batch (inference) after 20 batches is below the first."""
    torch_auto(tb, 'float32')
    model = built(kind)
    common.forbid_manual_backward(monkeypatch, model)
    x, y = common.make_data(kind)
    x, y = x[:4], y[:4]
    first = model.test_on_batch(x, y)[0]
    for i in range(20):
        model.train_on_batch(x, y, epoch_num = i + 1, batch_num = i, batch_size = 4)
    last = model.test_on_batch(x, y)[0]
    assert np.isfinite(last) and last < first, (first, last)


def test_ac14_a_layer_without_backward_trains_in_auto_and_raises_in_manual(tb):
    """AC-14: a layer with only create_parameters, forward and parameters trains in auto mode on torch and raises
    NotImplementedError in manual mode."""
    torch_auto(tb, 'float32')
    model = common.user_model()
    x     = np.random.RandomState(1).randn(8, 6)
    y     = np.eye(3)[np.random.RandomState(2).randint(0, 3, 8)]
    first = model.test_on_batch(x, y)[0]
    for i in range(30):
        model.train_on_batch(x, y, epoch_num = i + 1, batch_num = i, batch_size = 8)
    assert model.test_on_batch(x, y)[0] < first
    common.set_mode('manual')
    with pytest.raises(NotImplementedError):
        model.train_on_batch(x, y, epoch_num = 1, batch_num = 0, batch_size = 8)


@pytest.mark.parametrize('mode', ['manual', 'auto'])
def test_ac14_package_functions_are_the_torch_backends_own(tb, mode):
    """AC-14: getattr(B, name) is getattr(torch_backend, name) for every name in both modes (no tape dispatch)."""
    from ztlearn.backend import torch_backend
    common.set_mode(mode)
    wrong = [n for n in torch_backend.__all__ if getattr(tb, n) is not getattr(torch_backend, n)]
    assert not wrong, wrong


@pytest.mark.parametrize('mode', ['manual', 'auto'])
def test_ac14_the_tape_raises_runtime_error_on_torch(tb, mode):
    """AC-14: autodiff.record() and autodiff.gradient(lambda a: a) raise RuntimeError saying the tape is not used with this backend."""
    from ztlearn import autodiff
    common.set_mode(mode)
    with pytest.raises(RuntimeError) as info:
        with autodiff.record():
            pass
    assert 'tape' in str(info.value).lower() and 'not' in str(info.value).lower()
    with pytest.raises(RuntimeError) as info:
        autodiff.gradient(lambda a: a)(tb.asarray([1.0, 2.0]))
    assert 'tape' in str(info.value).lower()


def test_ac14_the_tape_works_again_on_numpy_after_a_torch_session(tb):
    """FR-08: after switching back to numpy the tape works as before."""
    from ztlearn import autodiff, backend as B
    B.set_backend('numpy')
    common.set_mode('auto')
    g = autodiff.gradient(lambda a: B.sum(B.square(a)))(np.array([1.0, 2.0, 3.0]))
    assert np.allclose(g, [2.0, 4.0, 6.0])


@pytest.mark.parametrize('mode', ['manual', 'auto'])
def test_ac14_predict_test_on_batch_and_evaluate_build_no_graph(tb, mode):
    """4.4 / AC-16: predict, test_on_batch and evaluate build no graph: results have requires_grad false."""
    common.set_mode(mode)
    model = built('mlp')
    x, y  = common.make_data('mlp')
    pred  = model.predict(x[:4])
    assert common.is_tensor(pred) and not pred.requires_grad and pred.grad_fn is None
    loss, acc = model.test_on_batch(x[:4], y[:4])
    assert type(loss) is float and type(acc) is float
    stats = model.evaluate(x, y, batch_size = 8)
    assert all(type(v) is float for v in stats['valid_loss'] + stats['valid_acc'])
    common.assert_graph_free(model)
