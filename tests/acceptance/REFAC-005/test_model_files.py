# -*- coding: utf-8 -*-
"""REFAC-005 acceptance tests: Sequential.save_weights / load_weights and layer buffers
(AC-01 .. AC-09, AC-16, AC-18 (weights), AC-20)."""

import os

import numpy as np
import pytest

import r5common as c


def new_seed(B, n):
    B.seed(n)


# ------------------------------------------------------------------ AC-01

@pytest.mark.parametrize('kind', c.MODEL_KINDS)
def test_ac01_save_then_load_gives_identical_predictions(B, tmp_path, kind):
    """AC-01: after 3 batches save_weights returns an existing .npz path; a fresh same-architecture model built
    after another seed predicts differently before load_weights and bit-for-bit identically after it."""
    model   = c.trained(kind, seed = 3)
    x, _    = c.make_data(kind)
    written = model.save_weights(str(tmp_path / 'm'))
    assert isinstance(written, str) and written.endswith('.npz') and os.path.isfile(written)

    B.seed(99)
    fresh = c.make_model(kind)
    before = np.array(fresh.predict(x))
    expected = np.array(model.predict(x))
    assert not np.array_equal(before, expected), 'fresh model already predicts the same'

    assert fresh.load_weights(written) is None
    after = np.array(fresh.predict(x))
    assert after.dtype == expected.dtype and np.array_equal(after, expected)


@pytest.mark.parametrize('kind', c.NO_DROPOUT)
def test_ac01_training_mode_predictions_identical_without_dropout(B, tmp_path, kind):
    """AC-01: for models without dropout predict(x, True) after the same B.seed is identical too."""
    model   = c.trained(kind, seed = 3)
    x, _    = c.make_data(kind)
    written = model.save_weights(str(tmp_path / 'm'))
    B.seed(99)
    fresh = c.make_model(kind)
    fresh.load_weights(written)
    B.seed(5)
    a = np.array(model.predict(x, True))
    B.seed(5)
    b = np.array(fresh.predict(x, True))
    assert np.array_equal(a, b)


# ------------------------------------------------------------------ AC-02

@pytest.mark.parametrize('kind', c.MODEL_KINDS)
def test_ac02_loaded_values_are_equal_but_not_shared(B, tmp_path, kind):
    """AC-02: loaded parameters equal the saved model's, share no memory; training the loaded model leaves the
    first model and the file unchanged."""
    model = c.trained(kind, seed = 3)
    path  = model.save_weights(str(tmp_path / 'm'))
    file_before = c.read_npz(path)

    B.seed(98)
    other = c.make_model(kind)
    other.load_weights(path)
    mine, theirs = {p.name: p for p in model.parameters()}, {p.name: p for p in other.parameters()}
    assert mine.keys() == theirs.keys()
    for name in mine:
        assert np.array_equal(mine[name].value, theirs[name].value)
        assert not np.shares_memory(mine[name].value, theirs[name].value)

    first_before = c.snapshot(model)
    c.train(other, kind, 3, 1)
    assert any(not np.array_equal(mine[n].value, theirs[n].value) for n in mine)
    c.assert_same_snapshot(first_before, c.snapshot(model))
    file_after = c.read_npz(path)
    assert file_before.keys() == file_after.keys()
    assert all(np.array_equal(file_before[k], file_after[k]) for k in file_before)


# ------------------------------------------------------------------ AC-03

@pytest.mark.parametrize('kind', c.MODEL_KINDS)
def test_ac03_file_contents(tmp_path, kind):
    """AC-03: the file reads with allow_pickle = False; format 1; one key per parameter with its shape and dtype;
    running_mean/running_var of every BN layer; no __optimizer__ key."""
    model = c.trained(kind)
    path  = model.save_weights(str(tmp_path / 'm'))
    data  = c.read_npz(path)
    assert int(data['__ztlearn__/format']) == 1
    names = [p.name for p in model.parameters()]
    for p in model.parameters():
        assert data[p.name].shape == p.value.shape and data[p.name].dtype == p.value.dtype
    bn = [l for l in model.layers if type(l).__name__ == 'BatchNormalization']
    expected = {'__ztlearn__/format'} | set(names)
    for l in bn:
        expected |= {l.name + '/running_mean', l.name + '/running_var'}
    assert set(data) == expected
    assert not any(k.startswith('__optimizer__') for k in data)
    assert all(a.dtype != object for a in data.values())


def test_ac03_buffers_api_defaults_and_bn(B):
    """Section 4.2: buffers() is {} by default; BatchNormalization has running_mean and running_var; load_buffers
    sets them, sets missing names to None, and rejects unknown names with ValueError."""
    model = c.make_mlp()
    dense = model.layers[0]
    bn    = [l for l in model.layers if type(l).__name__ == 'BatchNormalization'][0]
    assert dense.buffers() == {}
    assert set(bn.buffers()) == {'running_mean', 'running_var'}
    assert all(v is None for v in bn.buffers().values())
    bn.load_buffers({'running_mean': np.ones(8, dtype = np.float32), 'running_var': np.full(8, 2, dtype = np.float32)})
    assert np.array_equal(bn.buffers()['running_mean'], np.ones(8))
    bn.load_buffers({'running_mean': np.zeros(8, dtype = np.float32)})
    assert bn.buffers()['running_var'] is None and np.array_equal(bn.buffers()['running_mean'], np.zeros(8))
    with pytest.raises(ValueError):
        bn.load_buffers({'nonsense': np.zeros(8)})


# ------------------------------------------------------------------ AC-04

def test_ac04_suffix_appended_only_when_missing(tmp_path):
    """AC-04: '.npz' is appended unless present; the returned path is the one written."""
    model = c.trained('mlp')
    a = model.save_weights(str(tmp_path / 'a'))
    b = model.save_weights(str(tmp_path / 'b.npz'))
    assert a == str(tmp_path / 'a.npz') and os.path.isfile(a)
    assert b == str(tmp_path / 'b.npz') and os.path.isfile(b)
    assert not os.path.exists(str(tmp_path / 'b.npz.npz'))
    assert sorted(os.listdir(str(tmp_path))) == ['a.npz', 'b.npz']


def test_ac04_pathlib_accepted(tmp_path):
    """AC-04: pathlib.Path works for save and load."""
    model = c.trained('mlp')
    written = model.save_weights(tmp_path / 'p')
    assert str(written) == str(tmp_path / 'p.npz') and os.path.isfile(str(written))
    c.make_mlp().load_weights(tmp_path / 'p.npz')


def test_ac04_existing_file_overwritten(B, tmp_path):
    """AC-04: saving twice to the same path overwrites; the file holds the second model."""
    first  = c.trained('mlp', seed = 1)
    second = c.trained('mlp', seed = 2)
    p = str(tmp_path / 'w')
    first.save_weights(p)
    second.save_weights(p)
    target = c.make_mlp()
    target.load_weights(p + '.npz')
    for n, v in c.param_values(second).items():
        assert np.array_equal(v, c.param_values(target)[n])
    assert os.listdir(str(tmp_path)) == ['w.npz']


def test_ac04_missing_directory_and_missing_file(tmp_path):
    """AC-04: missing directory on save and missing file on load raise FileNotFoundError."""
    model = c.trained('mlp')
    with pytest.raises(FileNotFoundError):
        model.save_weights(str(tmp_path / 'nodir' / 'm'))
    with pytest.raises(FileNotFoundError):
        model.load_weights(str(tmp_path / 'absent.npz'))
    with pytest.raises(FileNotFoundError):
        model.load_weights(str(tmp_path / 'absent'))  # load uses the path as given: no suffix added


# ------------------------------------------------------------------ AC-05

def _base_file(tmp_path):
    """ a trained, compiled mlp (the load target) and a dict of the arrays a valid file holds """
    source = c.trained('mlp', seed = 3)
    path   = source.save_weights(str(tmp_path / 'good'))
    return c.read_npz(path)


def _target(B):
    B.seed(41)
    model = c.make_mlp()
    c.train(model, 'mlp', 0, 2)
    return model


def _file_of(model, tmp_path, name):
    return model.save_weights(str(tmp_path / name))


def _offending(file_names, target_names, shape_pairs = ()):
    return set(file_names) ^ set(target_names) | set(shape_pairs)


STRUCTURE_CASES = ['one_more_layer', 'one_fewer_layer', 'other_width', 'other_prefix']


@pytest.mark.parametrize('case', STRUCTURE_CASES)
def test_ac05_structural_mismatch_raises_and_changes_nothing(B, tmp_path, case):
    """AC-05: files from a model with one more layer, one fewer, another width or another layer_prefix raise
    ValueError naming an offending key; parameters, buffers and optimizer state stay bit-for-bit."""
    B.seed(8)
    if case == 'one_more_layer':
        src = c.make_mlp(extra = True)
    elif case == 'one_fewer_layer':
        src = c.make_mlp(bn = False)
    elif case == 'other_width':
        src = c.make_mlp(width = 9)
    else:
        src = c.make_mlp(prefix = 'zz_')
    c.train(src, 'mlp', 0, 1)
    path   = _file_of(src, tmp_path, case)
    target = _target(B)
    tnames = {p.name for p in target.parameters()}
    snames = {p.name for p in src.parameters()}
    if case == 'other_width':
        offending = {p.name for p in src.parameters() if {q.name: q for q in target.parameters()}[p.name].value.shape != p.value.shape}
    else:
        offending = tnames ^ snames
    assert offending
    before = c.snapshot(target)
    with pytest.raises(ValueError) as err:
        target.load_weights(path)
    assert any(n in str(err.value) for n in offending), str(err.value)
    c.assert_same_snapshot(before, c.snapshot(target))


def test_ac05_missing_format_key(B, tmp_path):
    """AC-05: a .npz without the format key is rejected; the message names the key or the path; nothing changes."""
    data = _base_file(tmp_path)
    data.pop('__ztlearn__/format')
    path = c.write_npz(tmp_path / 'nofmt.npz', data)
    target = _target(B)
    before = c.snapshot(target)
    with pytest.raises(ValueError) as err:
        target.load_weights(path)
    assert '__ztlearn__/format' in str(err.value) or path in str(err.value)
    c.assert_same_snapshot(before, c.snapshot(target))


def test_ac05_format_value_two(B, tmp_path):
    """AC-05: a format value of 2 is rejected with the path in the message; nothing changes."""
    data = _base_file(tmp_path)
    data['__ztlearn__/format'] = np.array(2)
    path = c.write_npz(tmp_path / 'fmt2.npz', data)
    target = _target(B)
    before = c.snapshot(target)
    with pytest.raises(ValueError) as err:
        target.load_weights(path)
    assert path in str(err.value)
    c.assert_same_snapshot(before, c.snapshot(target))


def test_ac05_object_array(B, tmp_path):
    """AC-05: a file with an object array is rejected with the path in the message; nothing changes."""
    data = _base_file(tmp_path)
    data['extra/thing'] = np.array([{'a': 1}, None], dtype = object)
    path = c.write_npz(tmp_path / 'obj.npz', data)
    target = _target(B)
    before = c.snapshot(target)
    with pytest.raises(ValueError) as err:
        target.load_weights(path)
    assert path in str(err.value)
    c.assert_same_snapshot(before, c.snapshot(target))


def test_ac05_text_file_renamed(B, tmp_path):
    """AC-05: a text file named .npz is rejected with the path in the message; nothing changes."""
    path = str(tmp_path / 'text.npz')
    with open(path, 'w') as f:
        f.write('this is not an archive\n' * 20)
    target = _target(B)
    before = c.snapshot(target)
    with pytest.raises(ValueError) as err:
        target.load_weights(path)
    assert path in str(err.value)
    c.assert_same_snapshot(before, c.snapshot(target))


def test_ac05_truncated_file(B, tmp_path):
    """Section 8: a truncated archive raises ValueError naming the path; nothing changes."""
    good = c.trained('mlp').save_weights(str(tmp_path / 'good'))
    with open(good, 'rb') as f:
        raw = f.read()
    path = str(tmp_path / 'cut.npz')
    with open(path, 'wb') as f:
        f.write(raw[:len(raw) // 2])
    target = _target(B)
    before = c.snapshot(target)
    with pytest.raises(ValueError) as err:
        target.load_weights(path)
    assert path in str(err.value)
    c.assert_same_snapshot(before, c.snapshot(target))


def test_ac05_non_numeric_array_names_the_key(B, tmp_path):
    """Section 4.1: every array must be numeric; a string array under a parameter name raises ValueError
    naming that parameter, and nothing changes."""
    data  = _base_file(tmp_path)
    name  = [k for k in data if not k.startswith('__')][0]
    data[name] = np.array(['a'] * int(data[name].size)).reshape(data[name].shape)
    path = c.write_npz(tmp_path / 'str.npz', data)
    target = _target(B)
    before = c.snapshot(target)
    with pytest.raises(ValueError) as err:
        target.load_weights(path)
    assert name in str(err.value)
    c.assert_same_snapshot(before, c.snapshot(target))


def test_ac05_unknown_buffer_key_rejected(B, tmp_path):
    """Section 4.1: a buffer name that belongs to none of the model's layers raises ValueError naming it."""
    data = _base_file(tmp_path)
    data['ghost_layer/running_mean'] = np.zeros(8, dtype = np.float32)
    path = c.write_npz(tmp_path / 'ghost.npz', data)
    target = _target(B)
    before = c.snapshot(target)
    with pytest.raises(ValueError) as err:
        target.load_weights(path)
    assert 'ghost_layer' in str(err.value)
    c.assert_same_snapshot(before, c.snapshot(target))


def test_ac05_buffer_shape_mismatch_rejected(B, tmp_path):
    """Section 4.1: a buffer whose shape differs from the model's already set buffer raises ValueError naming it."""
    data = _base_file(tmp_path)
    key  = [k for k in data if k.endswith('/running_mean')][0]
    data[key] = np.zeros(5, dtype = np.float32)
    path = c.write_npz(tmp_path / 'bufshape.npz', data)
    target = _target(B)
    before = c.snapshot(target)
    with pytest.raises(ValueError) as err:
        target.load_weights(path)
    assert key in str(err.value)
    c.assert_same_snapshot(before, c.snapshot(target))


def test_ac05_parameter_shape_mismatch_names_parameter(B, tmp_path):
    """Section 4.1: a parameter array of another shape under the same name raises ValueError naming it."""
    data = _base_file(tmp_path)
    key  = [k for k in data if k.endswith('/weights')][0]
    data[key] = np.zeros((2, 2), dtype = np.float32)
    path = c.write_npz(tmp_path / 'pshape.npz', data)
    target = _target(B)
    before = c.snapshot(target)
    with pytest.raises(ValueError) as err:
        target.load_weights(path)
    assert key in str(err.value)
    c.assert_same_snapshot(before, c.snapshot(target))


def test_ac05_failed_load_with_optimizer_flag_changes_nothing(B, tmp_path):
    """Section 9: with optimizer = True a failing load also leaves the optimizer state untouched."""
    src = c.make_mlp(width = 9)
    c.train(src, 'mlp', 0, 1)
    path   = src.save_weights(str(tmp_path / 'w9'), optimizer = True)
    target = _target(B)
    before = c.snapshot(target)
    with pytest.raises(ValueError):
        target.load_weights(path, optimizer = True)
    c.assert_same_snapshot(before, c.snapshot(target))


# ------------------------------------------------------------------ AC-06

@pytest.mark.parametrize('kind', ['mlp', 'cnn'])
def test_ac06_untrained_batch_norm_saves_no_buffers(B, tmp_path, kind):
    """AC-06: a BN model never run saves without buffer keys; loading it leaves the target's BN buffers None."""
    B.seed(1)
    fresh = c.make_model(kind)
    path  = fresh.save_weights(str(tmp_path / 'fresh'))
    data  = c.read_npz(path)
    assert not any(k.endswith('/running_mean') or k.endswith('/running_var') for k in data)

    target = c.trained(kind, seed = 2)
    bn = [l for l in target.layers if type(l).__name__ == 'BatchNormalization']
    assert bn and all(v is not None for l in bn for v in l.buffers().values())
    target.load_weights(path)
    assert all(v is None for l in bn for v in l.buffers().values())
    for n, v in c.param_values(fresh).items():
        assert np.array_equal(v, c.param_values(target)[n])


# ------------------------------------------------------------------ AC-07

@pytest.mark.parametrize('src_type, dst_type', [('float64', 'float32'), ('float32', 'float64')])
def test_ac07_float_type_conversion_on_load(B, floatx_state, tmp_path, src_type, dst_type):
    """AC-07: parameters of a file written under one floatx load as the other floatx, equal to the cast values."""
    B.set_floatx(src_type)
    model = c.trained('mlp')
    assert all(p.value.dtype == np.dtype(src_type) for p in model.parameters())
    path = model.save_weights(str(tmp_path / 'f'))
    saved = c.param_values(model)
    assert all(a.dtype == np.dtype(src_type) for k, a in c.read_npz(path).items() if k in saved)

    B.set_floatx(dst_type)
    target = c.make_mlp()
    target.load_weights(path)
    for p in target.parameters():
        assert p.value.dtype == np.dtype(dst_type), p.name
        assert np.array_equal(p.value, saved[p.name].astype(dst_type)), p.name
    for l in target.layers:
        for v in l.buffers().values():
            if v is not None:
                assert np.asarray(v).dtype in (np.dtype(dst_type), np.dtype(src_type))


# ------------------------------------------------------------------ AC-08

def test_ac08_frozen_model_saves_and_loads(B, tmp_path):
    """AC-08: a frozen model saves every parameter; loading into a target leaves its trainable flags and grad."""
    src = c.trained('mlp', seed = 3)
    src.trainable = False
    path = src.save_weights(str(tmp_path / 'frozen'))
    data = c.read_npz(path)
    assert all(p.name in data for p in src.parameters())

    B.seed(77)
    target = c.make_mlp()
    params = target.parameters()
    params[0].trainable = False
    flags  = [p.trainable for p in params]
    grads  = []
    for p in params:
        p.grad = np.full(p.value.shape, 0.25, dtype = p.value.dtype)
        grads.append(p.grad)
    target.load_weights(path)
    assert [p.trainable for p in target.parameters()] == flags
    for p, g in zip(target.parameters(), grads):
        assert p.grad is not None and np.array_equal(p.grad, np.full(p.value.shape, 0.25))
    for n, v in c.param_values(src).items():
        assert np.array_equal(v, c.param_values(target)[n])


def test_ac08_load_into_frozen_model(B, tmp_path):
    """AC-08: a frozen target model loads (values change, trainable stays False)."""
    src  = c.trained('mlp', seed = 3)
    path = src.save_weights(str(tmp_path / 'w'))
    B.seed(78)
    target = c.make_mlp()
    target.trainable = False
    target.load_weights(path)
    assert all(not p.trainable for p in target.parameters())
    for n, v in c.param_values(src).items():
        assert np.array_equal(v, c.param_values(target)[n])


# ------------------------------------------------------------------ AC-09

def test_ac09_empty_model_cannot_be_saved(tmp_path):
    """AC-09: a model with no layers raises ValueError on save."""
    from ztlearn.dl.models import Sequential
    with pytest.raises(ValueError):
        Sequential().save_weights(str(tmp_path / 'e'))
    assert os.listdir(str(tmp_path)) == []


def test_ac09_model_without_parameters_cannot_be_saved(tmp_path):
    """AC-09: a model whose layers have no parameters raises ValueError on save."""
    from ztlearn.dl.models import Sequential
    from ztlearn.dl.layers import Flatten, Activation
    model = Sequential()
    model.add(Flatten(input_shape = (2, 3)))
    model.add(Activation('relu'))
    assert model.parameters() == []
    with pytest.raises(ValueError):
        model.save_weights(str(tmp_path / 'np'))


def test_ac09_optimizer_flag_needs_compiled_model(tmp_path):
    """AC-09: save/load with optimizer = True on an uncompiled model raise RuntimeError."""
    good = c.trained('mlp').save_weights(str(tmp_path / 'good'), optimizer = True)
    uncompiled = c.make_mlp(compile_model = False)
    with pytest.raises(RuntimeError):
        uncompiled.save_weights(str(tmp_path / 'u'), optimizer = True)
    with pytest.raises(RuntimeError):
        uncompiled.load_weights(good, optimizer = True)


def test_ac09_uncompiled_model_saves_and_loads_without_optimizer(tmp_path):
    """Section 4.1: an uncompiled model does not need compile for save_weights(path) / load_weights(path)."""
    src = c.trained('mlp')
    path = src.save_weights(str(tmp_path / 'a'))
    model = c.make_mlp(compile_model = False)
    model.load_weights(path)
    again = model.save_weights(str(tmp_path / 'b'))
    a, b = c.read_npz(path), c.read_npz(again)
    assert a.keys() == b.keys() and all(np.array_equal(a[k], b[k]) for k in a)


def test_ac09_duplicate_and_reserved_names_cannot_be_saved(tmp_path):
    """Section 4.1/4.4: non-unique parameter names and names starting with '__' raise ValueError on save."""
    model = c.trained('mlp')
    ps = model.parameters()
    old = ps[1].name
    ps[1].name = ps[0].name
    with pytest.raises(ValueError):
        model.save_weights(str(tmp_path / 'dup'))
    ps[1].name = '__hidden/weights'
    with pytest.raises(ValueError):
        model.save_weights(str(tmp_path / 'res'))
    ps[1].name = old


# ------------------------------------------------------------------ AC-16

@pytest.mark.parametrize('with_optimizer', [False, True])
def test_ac16_save_changes_nothing(B, tmp_path, with_optimizer):
    """AC-16: save_weights leaves parameters, buffers, optimizer state, numpy's global state and the backend
    generator's next draw bit-for-bit unchanged."""
    model = c.trained('mlp')
    np.random.seed(123)
    B.seed(99)
    before_snap = c.snapshot(model)
    before_np   = np.random.get_state()
    model.save_weights(str(tmp_path / 'm'), optimizer = with_optimizer)
    after_np = np.random.get_state()
    assert before_np[0] == after_np[0] and np.array_equal(before_np[1], after_np[1]) and before_np[2:] == after_np[2:]
    c.assert_same_snapshot(before_snap, c.snapshot(model))
    drawn = np.array(B.normal(size = (4,)))
    B.seed(99)
    assert np.array_equal(drawn, np.array(B.normal(size = (4,))))


# ------------------------------------------------------------------ AC-20

def _gan_pair():
    from ztlearn.dl.models import Sequential
    from ztlearn.dl.layers import Dense
    from ztlearn.optimizers import register_opt
    models = []
    for prefix, width in (('gen_', 5), ('disc_', 7)):
        m = Sequential(init_method = 'he_uniform', layer_prefix = prefix)
        m.add(Dense(width, activation = 'relu', input_shape = (4,)))
        m.add(Dense(3))
        m.compile(loss = 'categorical_crossentropy', optimizer = register_opt(optimizer_name = 'adam', lr = 0.01))
        models.append(m)
    return models


def test_ac20_layer_prefix_models_load_only_their_own_file(tmp_path):
    """AC-20: generator and discriminator save to two files, each loads its own, the other's raises ValueError."""
    gen, disc = _gan_pair()
    assert all(p.name.startswith('gen_') for p in gen.parameters())
    gf = gen.save_weights(str(tmp_path / 'gen'))
    df = disc.save_weights(str(tmp_path / 'disc'))
    assert gf != df
    g2, d2 = _gan_pair()
    g2.load_weights(gf)
    d2.load_weights(df)
    for n, v in c.param_values(gen).items():
        assert np.array_equal(v, c.param_values(g2)[n])
    before = c.snapshot(g2)
    with pytest.raises(ValueError):
        g2.load_weights(df)
    c.assert_same_snapshot(before, c.snapshot(g2))
    with pytest.raises(ValueError):
        d2.load_weights(gf)


def test_ac20_same_architecture_other_prefix_raises(tmp_path):
    """AC-20: same architecture with another layer_prefix is also a mismatch."""
    a = c.make_mlp(prefix = 'a_')
    b = c.make_mlp(prefix = 'b_')
    f = a.save_weights(str(tmp_path / 'a'))
    with pytest.raises(ValueError):
        b.load_weights(f)


# ------------------------------------------------------------------ AC-18 (weights)

class _Evil(object):
    marker = None

    def __reduce__(self):
        return (open, (_Evil.marker, 'w'))


def test_ac18_load_weights_rejects_pickled_code_without_running_it(B, tmp_path):
    """AC-18: an object array that would run code when unpickled is rejected by load_weights with ValueError and
    the marker file is not created."""
    marker = str(tmp_path / 'marker.txt')
    _Evil.marker = marker
    data = _base_file(tmp_path)
    data['evil'] = np.array([_Evil()], dtype = object)
    path = c.write_npz(tmp_path / 'evil.npz', data)
    assert not os.path.exists(marker)
    target = _target(B)
    with pytest.raises(ValueError):
        target.load_weights(path)
    assert not os.path.exists(marker)
