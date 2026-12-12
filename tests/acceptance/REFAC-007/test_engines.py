# -*- coding: utf-8 -*-
"""REFAC-007 acceptance tests AC-01 to AC-06 and AC-11: the engines of ztlearn.differentiation."""

import gc
import importlib

import numpy as np
import pytest

import a7common as common

KINDS = common.MODEL_KINDS


def engines():
    from ztlearn import differentiation
    return differentiation


def assert_clean(model):
    """ every p.value is a plain numpy array, no Variable is alive, no record is open """
    from ztlearn import autodiff
    for p in model.parameters():
        assert type(p.value) is np.ndarray, p.name
    assert common.live_variables() == 0
    with autodiff.record():
        pass


# ------------------------------------------------------------------ AC-01

def test_ac01_all_is_exactly_the_three_names():
    """AC-01: ztlearn.differentiation.__all__ == ['get_engine', 'ManualEngine', 'TapeEngine']."""
    assert engines().__all__ == ['get_engine', 'ManualEngine', 'TapeEngine']


def test_ac01_names_are_importable():
    """AC-01: the three names can be imported from ztlearn.differentiation."""
    from ztlearn.differentiation import get_engine, ManualEngine, TapeEngine
    assert callable(get_engine) and isinstance(ManualEngine, type) and isinstance(TapeEngine, type)


def test_ac01_get_engine_follows_the_mode_between_calls():
    """AC-01: get_engine() gives a ManualEngine in manual mode and a TapeEngine in auto mode, following changes."""
    d = engines()
    common.set_mode('manual')
    assert isinstance(d.get_engine(), d.ManualEngine)
    common.set_mode('auto')
    assert isinstance(d.get_engine(), d.TapeEngine)
    common.set_mode('manual')
    assert isinstance(d.get_engine(), d.ManualEngine)
    common.set_mode('auto')
    assert isinstance(d.get_engine(), d.TapeEngine)


def test_ac01_the_engines_are_distinct_classes():
    """AC-01: a TapeEngine is not a ManualEngine and the reverse."""
    d = engines()
    assert not issubclass(d.TapeEngine, d.ManualEngine) and not issubclass(d.ManualEngine, d.TapeEngine)


# ------------------------------------------------------------------ AC-02

@pytest.mark.parametrize('mode', ['manual', 'auto'])
@pytest.mark.parametrize('kind', KINDS)
def test_ac02_manual_engine_matches_a_plain_forward_and_backward(f64, kind, mode):
    """AC-02: ManualEngine().gradients returns the loss and accuracy of the forward pass and sets the grads that
    model.backward(objective.backward(p, y)) gives on an identically seeded copy, bit-for-bit; values and the optimizer
    state do not change. Works in either mode setting."""
    x, y = common.batch(kind)
    ref, ref_loss, ref_acc, ref_grads = common.reference_gradients(kind, x, y)

    model  = common.fresh(kind, mode)
    values = common.param_values(model)
    state  = model.optimizer.state_dict()
    loss, acc = engines().ManualEngine().gradients(model, model.objective, x, y)

    assert isinstance(loss, float) and isinstance(acc, float)
    assert loss == ref_loss and acc == ref_acc
    grads = common.param_grads(model)
    assert grads.keys() == ref_grads.keys() and len(grads) > 0
    for name in grads:
        assert grads[name] is not None, name
        assert common.same_exactly(grads[name], ref_grads[name]), name
    after = common.param_values(model)
    for name in values:
        assert common.same_exactly(values[name], after[name]), name
    assert common.same_tree(state, model.optimizer.state_dict())


def test_ac02_manual_engine_leaves_frozen_parameters_as_the_layers_do(f64):
    """AC-02: with the first layer frozen, the trainable grads equal those of a frozen identically seeded copy, and the
    frozen parameters' grad is what the layers leave (same as on the copy)."""
    x, y  = common.batch('mlp')
    ref   = common.fresh('mlp', 'manual')
    ref.layers[0].trainable = False
    p     = ref.forward(x, True)
    ref.backward(ref.objective.backward(p, y))
    ref_all = {q.name: (None if q.grad is None else np.array(q.grad)) for q in ref.parameters()}

    model = common.fresh('mlp', 'manual')
    model.layers[0].trainable = False
    engines().ManualEngine().gradients(model, model.objective, x, y)
    for q in model.parameters():
        assert common.same_tree(None if q.grad is None else np.array(q.grad), ref_all[q.name]), q.name


# ------------------------------------------------------------------ AC-03

@pytest.mark.parametrize('kind', KINDS)
def test_ac03_tape_engine_agrees_with_manual(f64, kind):
    """AC-03: TapeEngine().gradients in auto mode returns the same floats as ManualEngine on a seeded copy, bit-for-bit,
    gradients within 1e-9 relative + 1e-12 absolute, plain arrays of the parameter's shape and dtype; values are the
    identical plain objects; no record is open; after release and gc no Variable is alive."""
    x, y = common.batch(kind)
    ref  = common.fresh(kind, 'manual')
    ref_loss, ref_acc = engines().ManualEngine().gradients(ref, ref.objective, x, y)
    ref_grads         = common.param_grads(ref)

    model  = common.fresh(kind, 'auto')
    before = {p.name: p.value for p in model.parameters()}
    loss, acc = engines().TapeEngine().gradients(model, model.objective, x, y)
    assert isinstance(loss, float) and isinstance(acc, float)
    assert loss == ref_loss and acc == ref_acc

    for p in model.parameters():
        assert p.value is before[p.name], p.name
        assert type(p.value) is np.ndarray
    for p in model.parameters():
        if not p.trainable:
            continue
        assert type(p.grad) is np.ndarray, p.name
        assert p.grad.shape == p.value.shape and p.grad.dtype == p.value.dtype, p.name
        assert np.allclose(p.grad, ref_grads[p.name], rtol = 1e-9, atol = 1e-12), p.name

    from ztlearn import autodiff
    with autodiff.record():                      # no record is open
        pass
    engine = engines().get_engine()
    engine.release(model)
    assert_clean(model)


def test_ac03_tape_engine_is_the_engine_of_auto_mode(f64):
    """AC-03: same as above through get_engine() (an instance of TapeEngine in auto mode)."""
    x, y  = common.batch('mlp')
    model = common.fresh('mlp', 'auto')
    engine = engines().get_engine()
    loss, acc = engine.gradients(model, model.objective, x, y)
    assert isinstance(loss, float) and isinstance(acc, float)
    assert all(p.grad is not None for p in model.parameters() if p.trainable)
    engine.release(model)
    assert_clean(model)


@pytest.mark.parametrize('kind', ['mlp', 'cnn', 'lstm'])
def test_ac03_tape_engine_raises_runtime_error_in_manual_mode(f64, kind):
    """AC-03: TapeEngine().gradients raises RuntimeError in manual mode."""
    x, y  = common.batch(kind)
    model = common.fresh(kind, 'manual')
    with pytest.raises(RuntimeError):
        engines().TapeEngine().gradients(model, model.objective, x, y)
    assert all(p.grad is None for p in model.parameters())


def test_ac03_tape_engine_frozen_layer_is_untouched_and_trainable_agree(f64):
    """Section 4.1: TapeEngine leaves the grad of a frozen parameter untouched; trainable grads agree with Manual."""
    x, y = common.batch('mlp')
    ref  = common.fresh('mlp', 'manual')
    ref.layers[0].trainable = False
    engines().ManualEngine().gradients(ref, ref.objective, x, y)

    model = common.fresh('mlp', 'auto')
    model.layers[0].trainable = False
    sentinel = {p.name: p.grad for p in model.layers[0].parameters()}
    engines().TapeEngine().gradients(model, model.objective, x, y)
    for p in model.layers[0].parameters():
        assert p.grad is sentinel[p.name]
    for p, q in zip(model.parameters(), ref.parameters()):
        if p.trainable:
            assert np.allclose(p.grad, q.grad, rtol = 1e-9, atol = 1e-12), p.name
    engines().TapeEngine().release(model)
    assert_clean(model)


def test_ac03_tape_engine_stacked_model_with_a_frozen_second_half(f64):
    """Section 8: a stacked model (two Sequential halves, second frozen) gives the same trainable grads as Manual."""
    from ztlearn.dl.models import Sequential
    from ztlearn.dl.layers import Dense
    from ztlearn import backend as B
    from ztlearn.optimizers import register_opt

    def build(mode):
        common.set_mode(mode)
        B.seed(3)
        model = Sequential(init_method = 'he_uniform')
        model.add(Dense(8, activation = 'tanh', input_shape = (6,)))
        model.add(Dense(5, activation = 'tanh'))
        model.add(Dense(3, activation = 'softmax'))
        model.compile(loss = 'categorical_crossentropy', optimizer = register_opt(optimizer_name = 'sgd', lr = 0.1))
        for layer in model.layers[2:]:
            layer.trainable = False
        B.seed(5)
        return model

    x, y = common.batch('mlp')
    ref  = build('manual')
    engines().ManualEngine().gradients(ref, ref.objective, x, y)
    model = build('auto')
    engines().TapeEngine().gradients(model, model.objective, x, y)
    n = 0
    for p, q in zip(model.parameters(), ref.parameters()):
        if p.trainable:
            n += 1
            assert np.allclose(p.grad, q.grad, rtol = 1e-9, atol = 1e-12), p.name
    assert n > 0
    engines().TapeEngine().release(model)
    assert_clean(model)


@pytest.mark.parametrize('kind', ['mlp', 'cnn', 'lstm'])
def test_ac03_forward_that_raises_leaves_nothing_behind(f64, kind):
    """Section 8: when the forward pass raises inside TapeEngine.gradients, the exception propagates, every p.value is the
    identical plain array, no record is open, no Variable is alive after release, and the next batch works."""
    x, y   = common.batch(kind)
    model  = common.fresh(kind, 'auto')
    before = {p.name: p.value for p in model.parameters()}
    victim = model.layers[-1]

    def boom(*args, **kwargs):
        raise RuntimeError('boom in forward')

    victim.forward = boom
    engine = engines().TapeEngine()
    with pytest.raises(RuntimeError, match = 'boom in forward'):
        engine.gradients(model, model.objective, x, y)
    del victim.forward
    for p in model.parameters():
        assert p.value is before[p.name], p.name
    engine.release(model)
    assert_clean(model)

    loss, acc = engine.gradients(model, model.objective, x, y)
    assert isinstance(loss, float)
    engine.release(model)
    assert_clean(model)


# ------------------------------------------------------------------ AC-04

def count_first_layer_forward(model):
    layer    = model.layers[0]
    original = layer.forward
    calls    = []

    def counting(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    layer.forward = counting
    return calls, layer


@pytest.mark.parametrize('engine_name', ['ManualEngine', 'TapeEngine'])
@pytest.mark.parametrize('kind', KINDS)
def test_ac04_one_forward_pass_and_the_same_state_updates(f64, kind, engine_name):
    """AC-04: the forward pass runs exactly once per gradients call; batch-normalisation buffers and the backend
    generator's next draw equal those after one plain model.forward(x, True) on a seeded copy."""
    mode = 'manual' if engine_name == 'ManualEngine' else 'auto'
    x, y = common.batch(kind)

    ref = common.fresh(kind, 'manual')
    ref.forward(x, True)
    ref_buffers = common.buffer_values(ref)
    ref_draw    = common.next_draw()

    model = common.fresh(kind, mode)
    calls, layer = count_first_layer_forward(model)
    engine = getattr(engines(), engine_name)()
    engine.gradients(model, model.objective, x, y)
    del layer.forward
    assert len(calls) == 1
    buffers = common.buffer_values(model)
    assert buffers.keys() == ref_buffers.keys()
    for k in buffers:
        if ref_buffers[k] is None:
            assert buffers[k] is None
        else:
            assert np.allclose(buffers[k], ref_buffers[k], rtol = 1e-12, atol = 1e-14), k
    assert common.same_exactly(common.next_draw(), ref_draw)
    engine.release(model)


def test_ac04_the_model_has_batch_normalisation_buffers(f64):
    """Guard for AC-04: the MLP has buffers to compare."""
    model = common.fresh('mlp', 'manual')
    x, y  = common.batch('mlp')
    model.forward(x, True)
    assert any(v is not None for v in common.buffer_values(model).values())


# ------------------------------------------------------------------ AC-05

@pytest.mark.parametrize('mode', ['manual', 'auto'])
@pytest.mark.parametrize('kind', ['mlp', 'cnn'])
def test_ac05_driving_the_engine_by_hand_equals_train_on_batch(f64, kind, mode):
    """AC-05: gradients, optimizer.step, clearing gradients, release, for 5 batches give bit-for-bit the parameters and
    losses of 5 train_on_batch calls on a seeded copy."""
    ref       = common.fresh(kind, mode)
    ref_stats = common.train(ref, kind, 5)

    model  = common.fresh(kind, mode)
    engine = engines().get_engine()
    stats  = []
    for i in range(5):
        x, y = common.batch(kind, i)
        try:
            loss, acc = engine.gradients(model, model.objective, x, y)
            model.optimizer.step(model.parameters(), i + 1)
            for p in model.parameters():
                p.grad = None
        finally:
            engine.release(model)
        stats.append((loss, acc))

    assert stats == ref_stats
    a, b = common.param_values(model), common.param_values(ref)
    assert a.keys() == b.keys()
    for name in a:
        assert common.same_exactly(a[name], b[name]), name


# ------------------------------------------------------------------ AC-06

def attribute_identities(model):
    return [{k: v for k, v in vars(layer).items()} for layer in model.layers]


@pytest.mark.parametrize('kind', ['mlp', 'cnn', 'lstm'])
def test_ac06_manual_release_changes_nothing(f64, kind):
    """AC-06: ManualEngine.release leaves every attribute of every layer the identical object; callable twice and
    before any gradients."""
    x, y   = common.batch(kind)
    model  = common.fresh(kind, 'manual')
    engine = engines().ManualEngine()
    engine.release(model)
    engine.release(model)
    engine.gradients(model, model.objective, x, y)
    before = attribute_identities(model)
    engine.release(model)
    engine.release(model)
    after = attribute_identities(model)
    for b, a in zip(before, after):
        assert b.keys() == a.keys()
        for k in b:
            assert a[k] is b[k], k


@pytest.mark.parametrize('kind', ['mlp', 'cnn', 'lstm'])
def test_ac06_tape_release_twice_and_without_gradients(f64, kind):
    """AC-06: TapeEngine.release is callable before any gradients and twice after one, with no error and no Variable."""
    x, y   = common.batch(kind)
    model  = common.fresh(kind, 'auto')
    engine = engines().TapeEngine()
    engine.release(model)
    engine.release(model)
    engine.gradients(model, model.objective, x, y)
    engine.release(model)
    engine.release(model)
    assert_clean(model)


def test_ac06_manual_release_in_auto_mode_and_tape_release_in_manual_mode_do_not_raise(f64):
    """AC-06: release needs no particular mode."""
    model = common.fresh('mlp', 'auto')
    engines().ManualEngine().release(model)
    common.set_mode('manual')
    engines().TapeEngine().release(model)


# ------------------------------------------------------------------ AC-11

def test_ac11_manual_engine_names_the_class_of_a_layer_without_backward(f64):
    """AC-11: ManualEngine().gradients raises NotImplementedError naming the class."""
    model = common.user_model()
    common.set_mode('manual')
    x, y = common.batch('mlp')
    with pytest.raises(NotImplementedError) as info:
        engines().ManualEngine().gradients(model, model.objective, x, y)
    assert 'ScaledTanhDense' in str(info.value)


def test_ac11_tape_engine_trains_a_layer_without_backward(f64):
    """AC-11: TapeEngine().gradients in auto mode gives the parameters of such a layer gradients."""
    from ztlearn import backend as B
    common.set_mode('auto')
    B.seed(3)
    model = common.user_model()
    x, y  = common.batch('mlp')
    engine = engines().TapeEngine()
    engine.gradients(model, model.objective, x, y)
    mine = list(model.layers[0].parameters())
    assert len(mine) == 2
    for p in model.parameters():
        assert type(p.grad) is np.ndarray and p.grad.shape == p.value.shape, p.name
    assert any(np.any(p.grad != 0) for p in mine)
    engine.release(model)
    assert_clean(model)
