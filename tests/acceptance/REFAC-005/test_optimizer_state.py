# -*- coding: utf-8 -*-
"""REFAC-005 acceptance tests: Optimizer.state_dict / load_state_dict and optimizer state in weight files
(AC-10 .. AC-15)."""

import copy

import numpy as np
import pytest

import r5common as c
from ztlearn.optimizers import OptimizationFunction

OPTIMIZERS = sorted(OptimizationFunction._optimizers)


def Parameter(*args, **kwargs):
    from ztlearn.parameter import Parameter as P
    return P(*args, **kwargs)


def make_opt(name):
    return OptimizationFunction.resolve(name)


def state_names(opt):
    """ the state names the optimizer keeps (the optimizer class's existing 'state_names' attribute) """
    return tuple(type(opt).state_names)


def params(dtype = 'float32', seed = 0):
    rng = np.random.RandomState(seed)
    return [Parameter(rng.randn(3, 4).astype(dtype), 'a'), Parameter(rng.randn(5).astype(dtype), 'b')]


def set_grads(ps, seed, dtype = 'float32'):
    rng = np.random.RandomState(seed)
    for p in ps:
        p.grad = (0.5 * rng.randn(*p.value.shape)).astype(dtype)


def stepped(name, dtype = 'float32', steps = 3, ps = None):
    opt = make_opt(name)
    ps  = ps if ps is not None else params(dtype)
    for i in range(steps):
        set_grads(ps, i + 1, dtype)
        opt.step(ps, i + 1)
    return opt, ps


# ------------------------------------------------------------------ AC-10

@pytest.mark.parametrize('name', OPTIMIZERS)
def test_ac10_fresh_optimizer_state_dict(name):
    """AC-10: a fresh optimizer returns {'optimizer': <class name>, 'parameters': {}}."""
    opt = make_opt(name)
    assert opt.state_dict() == {'optimizer': type(opt).__name__, 'parameters': {}}


@pytest.mark.parametrize('dtype', ['float32', 'float64'])
@pytest.mark.parametrize('name', OPTIMIZERS)
def test_ac10_state_dict_after_three_steps(name, dtype):
    """AC-10: both parameter names, t == 3 as int, numpy arrays under exactly the optimizer's state names with
    the parameters' shapes and dtypes, and no other keys."""
    opt, ps = stepped(name, dtype)
    sd = opt.state_dict()
    assert set(sd) == {'optimizer', 'parameters'} and sd['optimizer'] == type(opt).__name__
    assert set(sd['parameters']) == {'a', 'b'}
    for p in ps:
        entry = sd['parameters'][p.name]
        assert set(entry) == {'t', 'state'}
        assert type(entry['t']) is int and entry['t'] == 3
        assert set(entry['state']) == set(state_names(opt))
        for arr in entry['state'].values():
            assert type(arr) is np.ndarray
            assert arr.shape == p.value.shape and arr.dtype == np.dtype(dtype)


def test_ac10_sgd_has_no_state_names():
    """Section 4.3: SGD keeps no state: its entries hold an empty 'state'."""
    opt, _ = stepped('sgd')
    assert all(e['state'] == {} for e in opt.state_dict()['parameters'].values())


def test_ac10_skipped_parameters_have_no_entry():
    """Section 4.3: one entry per parameter the optimizer has stepped (no gradient or frozen: no entry)."""
    ps = params()
    ps[1].trainable = False
    opt = make_opt('adam')
    set_grads(ps, 1)
    opt.step(ps, 1)
    assert set(opt.state_dict()['parameters']) == {'a'}


# ------------------------------------------------------------------ AC-11

@pytest.mark.parametrize('name', OPTIMIZERS)
def test_ac11_state_dict_arrays_are_copies(name):
    """AC-11: arrays of an earlier state_dict() do not change when the optimizer steps again, and writing into
    them does not change the optimizer's next step."""
    opt, ps = stepped(name)
    control, cps = stepped(name)
    sd   = opt.state_dict()
    snap = copy.deepcopy(sd)
    for e in sd['parameters'].values():
        for arr in e['state'].values():
            arr[...] = 12345.0

    for o, p_list in ((opt, ps), (control, cps)):
        set_grads(p_list, 9)
        o.step(p_list, 4)
    for a, b in zip(ps, cps):
        assert np.array_equal(a.value, b.value)

    # a state_dict taken before a further step is not changed by it
    sd2   = control.state_dict()
    snap2 = copy.deepcopy(sd2)
    set_grads(cps, 10)
    control.step(cps, 5)
    assert c.same_value(sd2, snap2)
    del snap


# ------------------------------------------------------------------ AC-12

@pytest.mark.parametrize('name', OPTIMIZERS)
def test_ac12_loaded_optimizer_continues_identically(name):
    """AC-12: B.load_state_dict(A.state_dict()) after A's 3 steps; A and B then step twice on equal copies of the
    parameters with equal gradients: bit-for-bit equal values, different from a fresh optimizer's when the optimizer
    keeps state."""
    a, ps = stepped(name)
    b     = make_opt(name)
    fresh = make_opt(name)
    b.load_state_dict(a.state_dict())

    pa = [Parameter(p.value.copy(), p.name) for p in ps]
    pb = [Parameter(p.value.copy(), p.name) for p in ps]
    pf = [Parameter(p.value.copy(), p.name) for p in ps]
    for i in range(2):
        for group in (pa, pb, pf):
            set_grads(group, 20 + i)
        a.step(pa, 4 + i)
        b.step(pb, 4 + i)
        fresh.step(pf, 4 + i)
    for x, y in zip(pa, pb):
        assert x.value.dtype == y.value.dtype and np.array_equal(x.value, y.value)
    if state_names(a):
        assert any(not np.array_equal(x.value, f.value) for x, f in zip(pa, pf))
    assert c.same_value(a.state_dict(), b.state_dict())


@pytest.mark.parametrize('name', OPTIMIZERS)
def test_ac12_loaded_state_is_a_copy(name):
    """Section 4.3: load_state_dict takes copies: changing the dict afterwards does not change the optimizer."""
    a, _ = stepped(name)
    sd   = a.state_dict()
    b    = make_opt(name)
    b.load_state_dict(sd)
    before = copy.deepcopy(b.state_dict())
    for e in sd['parameters'].values():
        e['t'] = 99
        for arr in e['state'].values():
            arr[...] = -7.0
    assert c.same_value(before, b.state_dict())


# ------------------------------------------------------------------ AC-13

def _bad_states(opt, kind):
    sd = copy.deepcopy(opt.state_dict())
    e  = sd['parameters']['a']
    if kind == 'class':
        sd['optimizer'] = 'NotAnOptimizer'
    elif kind == 'missing':
        e['state'].pop(state_names(opt)[0])
    elif kind == 'extra':
        e['state']['bogus'] = np.zeros_like(ps_shape_array(e))
    elif kind == 't-1':
        e['t'] = -1
    elif kind == 't1.5':
        e['t'] = 1.5
    elif kind == 'tTrue':
        e['t'] = True
    return sd


def ps_shape_array(entry):
    return np.zeros((3, 4), dtype = np.float32)


@pytest.mark.parametrize('kind', ['class', 'missing', 'extra', 't-1', 't1.5', 'tTrue'])
@pytest.mark.parametrize('name', OPTIMIZERS)
def test_ac13_invalid_state_is_rejected_and_changes_nothing(name, kind):
    """AC-13: another class name, a missing or extra state name, t of -1, 1.5 or True raise ValueError and leave
    state_dict() unchanged."""
    opt, _ = stepped(name)
    if kind == 'missing' and not state_names(opt):
        pytest.skip('SGD keeps no state, so no state name can be missing')
    bad    = _bad_states(opt, kind)
    target, _ = stepped(name, steps = 2)
    before = copy.deepcopy(target.state_dict())
    with pytest.raises(ValueError):
        target.load_state_dict(bad)
    assert c.same_value(before, target.state_dict())


def test_ac13_error_on_second_entry_changes_nothing():
    """Section 4.3: validation happens before anything changes: a bad second entry leaves the first untouched."""
    opt, _ = stepped('adam')
    bad = copy.deepcopy(opt.state_dict())
    bad['parameters']['b']['t'] = -1
    bad['parameters']['a']['t'] = 50
    target, _ = stepped('adam', steps = 1)
    before = copy.deepcopy(target.state_dict())
    with pytest.raises(ValueError):
        target.load_state_dict(bad)
    assert c.same_value(before, target.state_dict())


# ------------------------------------------------------------------ AC-14

@pytest.mark.parametrize('kind', ['mlp', 'cnn'])
@pytest.mark.parametrize('name', OPTIMIZERS)
def test_ac14_resumed_training_matches_uninterrupted(B, tmp_path, name, kind):
    """AC-14: 6 batches in one run == 3 batches, save_weights(p, optimizer = True), fresh compiled model,
    load_weights(p, optimizer = True), 3 more batches (same epoch_num values); final parameters bit-for-bit
    identical. Without optimizer = True they differ for every optimizer that keeps state."""
    B.seed(10)
    run1 = c.make_model(kind, name, dropout = False)
    c.train(run1, kind, 0, 6)

    B.seed(10)
    run2 = c.make_model(kind, name, dropout = False)
    c.train(run2, kind, 0, 3)
    path = run2.save_weights(str(tmp_path / 'ck'), optimizer = True)

    B.seed(55)
    resumed = c.make_model(kind, name, dropout = False)
    resumed.load_weights(path, optimizer = True)
    c.train(resumed, kind, 3, 3)
    ref, got = c.param_values(run1), c.param_values(resumed)
    assert ref.keys() == got.keys()
    for n in ref:
        assert np.array_equal(ref[n], got[n]), n
    assert c.same_value(run1.optimizer.state_dict(), resumed.optimizer.state_dict())

    B.seed(56)
    no_opt = c.make_model(kind, name, dropout = False)
    no_opt.load_weights(path)
    c.train(no_opt, kind, 3, 3)
    if state_names(run1.optimizer):
        other = c.param_values(no_opt)
        assert any(not np.array_equal(ref[n], other[n]) for n in ref)


# ------------------------------------------------------------------ AC-15

def _adam_file(tmp_path, name = 'ck', optimizer_name = 'adam'):
    model = c.trained('mlp', seed = 3, optimizer_name = optimizer_name)
    return model, model.save_weights(str(tmp_path / name), optimizer = True)


@pytest.mark.parametrize('name', OPTIMIZERS)
def test_ac15_file_holds_optimizer_state(tmp_path, name):
    """AC-15: the file has __optimizer__/class and per stepped parameter __optimizer__/<name>/t and one key per
    state name; nothing else under __optimizer__."""
    model = c.trained('mlp', optimizer_name = name)
    path  = model.save_weights(str(tmp_path / 'ck'), optimizer = True)
    data  = c.read_npz(path)
    assert str(data['__optimizer__/class']) == type(model.optimizer).__name__
    expected = {'__optimizer__/class'}
    for p in model.parameters():
        expected.add('__optimizer__/{}/t'.format(p.name))
        assert int(data['__optimizer__/{}/t'.format(p.name)]) == 3
        for s in state_names(model.optimizer):
            expected.add('__optimizer__/{}/{}'.format(p.name, s))
            assert data['__optimizer__/{}/{}'.format(p.name, s)].shape == p.value.shape
    assert {k for k in data if k.startswith('__optimizer__')} == expected
    assert int(data['__ztlearn__/format']) == 1


def test_ac15_file_without_optimizer_state_is_rejected(B, tmp_path):
    """AC-15: load_weights(optimizer = True) on a file saved without optimizer state raises ValueError, changing
    nothing."""
    src  = c.trained('mlp')
    path = src.save_weights(str(tmp_path / 'plain'))
    B.seed(60)
    target = c.make_mlp()
    c.train(target, 'mlp', 0, 2)
    before = c.snapshot(target)
    with pytest.raises(ValueError):
        target.load_weights(path, optimizer = True)
    c.assert_same_snapshot(before, c.snapshot(target))


@pytest.mark.parametrize('file_opt, model_opt', [('adam', 'sgd'), ('sgd', 'adam'), ('adam', 'rmsprop')])
def test_ac15_other_optimizer_class_is_rejected(B, tmp_path, file_opt, model_opt):
    """AC-15: a model compiled with another optimizer class is rejected with ValueError, changing nothing."""
    _, path = _adam_file(tmp_path, optimizer_name = file_opt)
    B.seed(61)
    target = c.make_mlp(model_opt)
    c.train(target, 'mlp', 0, 2)
    before = c.snapshot(target)
    with pytest.raises(ValueError):
        target.load_weights(path, optimizer = True)
    c.assert_same_snapshot(before, c.snapshot(target))


def test_ac15_state_array_of_another_shape_is_rejected(B, tmp_path):
    """AC-15: a state array whose shape differs from its parameter's raises ValueError, changing nothing."""
    model, path = _adam_file(tmp_path)
    data = c.read_npz(path)
    key  = '__optimizer__/{}/m'.format(model.parameters()[0].name)
    data[key] = np.zeros((2, 2), dtype = data[key].dtype)
    bad = c.write_npz(tmp_path / 'badshape.npz', data)
    B.seed(62)
    target = c.make_mlp()
    c.train(target, 'mlp', 0, 2)
    before = c.snapshot(target)
    with pytest.raises(ValueError):
        target.load_weights(bad, optimizer = True)
    c.assert_same_snapshot(before, c.snapshot(target))


def test_ac15_load_without_flag_leaves_optimizer_state(B, tmp_path):
    """AC-15: load_weights(p) on a file with optimizer state leaves the model's optimizer state unchanged (and loads
    the weights)."""
    src, path = _adam_file(tmp_path)
    B.seed(63)
    target = c.make_mlp()
    c.train(target, 'mlp', 0, 2)
    opt_before = copy.deepcopy(target.optimizer.state_dict())
    target.load_weights(path)
    assert c.same_value(opt_before, target.optimizer.state_dict())
    for n, v in c.param_values(src).items():
        assert np.array_equal(v, c.param_values(target)[n])


def test_ac15_load_with_flag_restores_state_dict(B, tmp_path):
    """FR-05: load_weights(optimizer = True) makes the model's state_dict equal the saved model's."""
    src, path = _adam_file(tmp_path)
    B.seed(64)
    target = c.make_mlp()
    target.load_weights(path, optimizer = True)
    assert c.same_value(src.optimizer.state_dict(), target.optimizer.state_dict())


def test_ac15_unstepped_parameter_has_no_entry_and_starts_at_step_one(B, tmp_path):
    """Section 8: a parameter never stepped has no optimizer entry; after a load it starts from step 1."""
    model = c.make_mlp()                  # compiled, never trained
    path  = model.save_weights(str(tmp_path / 'u'), optimizer = True)
    data  = c.read_npz(path)
    assert str(data['__optimizer__/class']) == 'Adam'
    assert not any(k.endswith('/t') for k in data)
    target = c.make_mlp()
    target.load_weights(path, optimizer = True)
    assert target.optimizer.state_dict()['parameters'] == {}
    c.train(target, 'mlp', 0, 1)
    assert all(e['t'] == 1 for e in target.optimizer.state_dict()['parameters'].values())
