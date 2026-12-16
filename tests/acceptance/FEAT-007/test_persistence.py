# -*- coding: utf-8 -*-
"""FEAT-007 AC-14: save_weights / load_weights of a GPT (the format of any Sequential), across backends, and freezing."""

import numpy as np
import pytest

import f7common as common

V, ML = common.GEN['vocab_size'], common.GEN['max_length']


def read_file(path):
    with np.load(path, allow_pickle = False) as f:
        return {k: np.array(f[k]) for k in f.files}


def trained(backend_name, positional = 'learned', normalization = 'layer', steps = 2, seed = 7):
    common.setup(backend_name, 'manual', 'float64')
    model = common.gen_model(seed = seed, positional = positional, normalization = normalization)
    model.compile(optimizer = common.optimizer())
    x = common.tokens_np(8, ML, V, seed = 4)
    y = common.tokens_np(8, ML, V, seed = 5)
    for i in range(steps):
        model.train_on_batch(x, y, epoch_num = i + 1, batch_num = i, batch_size = 8)
    return model


@pytest.mark.parametrize('positional, normalization', [('learned', 'layer'), ('sinusoidal', 'rms')])
def test_ac14_the_file_has_the_format_of_any_sequential_and_the_parameter_names(tmp_path, positional, normalization):
    """AC-14: save_weights writes one .npz that holds every parameter by name and the format key of Sequential and nothing else (no attention weights, no keys for layers without parameters)."""
    model = trained('numpy', positional, normalization)
    path = model.save_weights(str(tmp_path / 'w'))
    assert path.endswith('.npz')
    arrays = read_file(path)
    names = common.expected_names(2, positional, normalization)
    assert sorted(k for k in arrays if not k.startswith('__')) == names
    assert [k for k in arrays if k.startswith('__')] == ['__ztlearn__/format']


@pytest.mark.parametrize('positional, normalization', [('learned', 'layer'), ('sinusoidal', 'rms')])
@pytest.mark.parametrize('backend_name', common.BACKENDS)
def test_ac14_load_into_a_fresh_gpt_gives_identical_logits_and_identical_greedy_generation(tmp_path, backend_name, positional, normalization):
    """AC-14: a fresh GPT of the same sizes with other weights, after load_weights, has bit-identical parameters, logits and greedy generation (a window that slides), on the same backend; with the optimizer state one more identical training step gives the same parameters within 1e-12."""
    saved = trained(backend_name, positional, normalization)
    path = saved.save_weights(str(tmp_path / 'w'), optimizer = True)
    x = common.tokens_np(4, ML, V, seed = 9)
    want = common.to_np(saved.predict(x))
    gen_want = saved.generate(x[:, :3], ML + 3, temperature = 0)
    common.setup(backend_name, 'manual', 'float64')
    fresh = common.gen_model(seed = 99, positional = positional, normalization = normalization)
    assert not np.array_equal(common.param_values(fresh)['dense_1/weights'], common.param_values(saved)['dense_1/weights'])
    fresh.compile(optimizer = common.optimizer())
    fresh.load_weights(path, optimizer = True)
    a, b = common.param_values(saved), common.param_values(fresh)
    assert all(np.array_equal(a[n], b[n]) for n in a)
    assert np.array_equal(common.to_np(fresh.predict(x)), want)
    assert np.array_equal(fresh.generate(x[:, :3], ML + 3, temperature = 0), gen_want)
    y = common.tokens_np(8, ML, V, seed = 5)
    xs = common.tokens_np(8, ML, V, seed = 4)
    for model in (saved, fresh):
        model.train_on_batch(xs, y, epoch_num = 3, batch_num = 2, batch_size = 8)
    a, b = common.param_values(saved), common.param_values(fresh)
    for n in a:
        common.assert_close(b[n], a[n], 1e-12, n)


@pytest.mark.parametrize('writer, reader', [('numpy', 'torch'), ('torch', 'numpy')])
def test_ac14_a_file_written_on_one_backend_loads_on_the_other(tmp_path, writer, reader):
    """AC-14: the weights file written on numpy loads on torch and the reverse; the logits agree within 1e-9 (float64), the parameters within 1e-12, and greedy generation gives the same tokens."""
    common.need('torch')
    saved = trained(writer)
    path = saved.save_weights(str(tmp_path / 'w'))
    x = common.tokens_np(4, ML, V, seed = 9)
    want = common.to_np(saved.predict(x))
    gen_want = saved.generate(x[:, :3], ML + 3, temperature = 0)
    ref = common.param_values(saved)
    common.setup(reader, 'manual', 'float64')
    fresh = common.gen_model(seed = 99)
    fresh.load_weights(path)
    common.assert_close(fresh.predict(x), want, 1e-9, 'logits')
    for n, v in common.param_values(fresh).items():
        common.assert_close(v, ref[n], 1e-12, n)
    assert np.array_equal(fresh.generate(x[:, :3], ML + 3, temperature = 0), gen_want)


def test_ac14_a_file_of_a_hand_assembled_sequential_loads_into_a_gpt_and_the_reverse(tmp_path):
    """AC-14 / section 5: weight files of a GPT have the format of any Sequential: the file of a hand-assembled Sequential of the layers of section 4 loads into a GPT of the same sizes (identical logits), and a GPT's file loads into the hand-assembled Sequential."""
    common.setup('numpy', 'manual', 'float64')
    sizes = dict(common.GEN)
    ref = common.reference_model(**sizes)
    common.seed_random(ref, 3)
    x = common.tokens_np(3, 5, V, seed = 2)
    model = common.gpt_class()(**sizes)
    model.load_weights(ref.save_weights(str(tmp_path / 'ref')))
    assert np.array_equal(common.to_np(model.forward(x)), common.to_np(ref.forward(x)))
    common.seed_random(model, 4)
    other = common.reference_model(**sizes)
    other.load_weights(model.save_weights(str(tmp_path / 'gpt')))
    assert np.array_equal(common.to_np(other.forward(x)), common.to_np(model.forward(x)))


def test_ac14_a_file_of_other_sizes_raises_value_error_and_changes_nothing(tmp_path):
    """AC-14: loading the file of a GPT with another embedding_dim, or one with one block fewer, raises ValueError and leaves every parameter of the target unchanged."""
    common.setup('numpy', 'manual', 'float64')
    target = common.gen_model(seed = 5)
    before = common.param_values(target)
    for kwargs in (dict(embedding_dim = 16), dict(num_layers = 1)):
        other = common.gen_model(seed = 6, **kwargs)
        path = other.save_weights(str(tmp_path / ('o' + '_'.join(str(v) for v in kwargs.values()))))
        with pytest.raises(ValueError):
            target.load_weights(path)
        after = common.param_values(target)
        assert all(np.array_equal(before[n], after[n]) for n in before)


@pytest.mark.parametrize('backend_name, mode', common.CONFIGS, ids = common.CONFIG_IDS)
def test_ac14_a_frozen_gpt_is_unchanged_by_a_training_step(backend_name, mode):
    """AC-14: after model.trainable = False (every parameter, the blocks' descendants included, is not trainable) two training steps leave every parameter bit-identical and the loss finite; after trainable = True the same steps change the parameters; in each of the four configurations."""
    common.setup(backend_name, mode, 'float64')
    model = common.gen_model()
    model.compile(optimizer = common.optimizer())
    model.trainable = False
    assert all(not p.trainable for p in model.parameters()) and all(not l.trainable for l in model.all_layers() if l.parameters())
    before = common.param_values(model)
    x = common.tokens_np(8, ML, V, seed = 4)
    y = common.tokens_np(8, ML, V, seed = 5)
    for i in range(2):
        loss, _ = model.train_on_batch(x, y, epoch_num = i + 1, batch_num = i, batch_size = 8)
        assert np.isfinite(float(loss))
    after = common.param_values(model)
    assert all(np.array_equal(before[n], after[n]) for n in before)
    assert all(p.grad is None for p in model.parameters())
    model.trainable = True
    model.train_on_batch(x, y, epoch_num = 3, batch_num = 3, batch_size = 8)
    later = common.param_values(model)
    assert sum(1 for n in before if not np.array_equal(before[n], later[n])) >= len(before) - 2


@pytest.mark.parametrize('backend_name, mode', common.CONFIGS, ids = common.CONFIG_IDS)
def test_ac14_freezing_one_block_keeps_its_parameters_while_the_rest_trains(backend_name, mode):
    """AC-14: with transformerblock_1.trainable = False its 16 parameters stay bit-identical in two training steps while dense_1/weights and embedding_1/weights change, in each configuration."""
    common.setup(backend_name, mode, 'float64')
    model = common.gen_model()
    model.compile(optimizer = common.optimizer())
    block = [l for l in model.layers if l.name == 'transformerblock_1'][0]
    block.trainable = False
    inside = {p.name for p in block.parameters()}
    assert len(inside) == 16
    before = common.param_values(model)
    x = common.tokens_np(8, ML, V, seed = 4)
    y = common.tokens_np(8, ML, V, seed = 5)
    for i in range(2):
        model.train_on_batch(x, y, epoch_num = i + 1, batch_num = i, batch_size = 8)
    after = common.param_values(model)
    for n in before:
        if n in inside:
            assert np.array_equal(before[n], after[n]), n
    assert not np.array_equal(before['dense_1/weights'], after['dense_1/weights'])
    assert not np.array_equal(before['embedding_1/weights'], after['embedding_1/weights'])
