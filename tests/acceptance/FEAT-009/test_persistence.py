# -*- coding: utf-8 -*-
"""FEAT-009 AC-10: save_weights / load_weights of models with MixtureOfExperts blocks (outputs, optimizer state, across backends), and the weight
file of a GPT written at commit 5acfb2a (stored in the suite) still loads and gives the stored output."""

import json
import os

import numpy as np
import pytest

import f9common as common

V, L, EMB = 9, 6, 8
BLOCKS    = 2


def moe_model(seed = 3, experts = 3, top_k = 2, lr = 0.01):
    """ Embedding, PositionalEmbedding, BLOCKS x causal TransformerBlock(2, feed_forward = MixtureOfExperts), LayerNormalization, Dense(V): weights seeded by name """
    from ztlearn.dl.layers import Embedding, PositionalEmbedding, TransformerBlock, LayerNormalization, Dense
    from ztlearn.dl.models import Sequential
    model = Sequential(init_method = 'he_uniform')
    model.add(Embedding(V, EMB, input_length = L))
    model.add(PositionalEmbedding())
    for _ in range(BLOCKS):
        model.add(TransformerBlock(2, causal = True, feed_forward = common.moe_class()(experts, top_k = top_k, units = 10)))
    model.add(LayerNormalization())
    model.add(Dense(V))
    model.compile(loss = 'scce', optimizer = common.optimizer(lr))
    common.seed_model(model, seed)
    return model


def tokens(n, seed):
    return np.random.RandomState(seed).randint(0, V, (n, L)).astype(np.int64)


def trained(backend_name, steps = 2, seed = 3, **kwargs):
    common.setup(backend_name, 'manual', 'float64')
    model = moe_model(seed, **kwargs)
    x, y  = tokens(8, 4), tokens(8, 5)
    for i in range(steps):
        model.train_on_batch(x, y, epoch_num = i + 1, batch_num = i, batch_size = 8)
    return model


def read_file(path):
    with np.load(path, allow_pickle = False) as f:
        return {k: np.array(f[k]) for k in f.files}


def test_ac10_the_file_holds_every_parameter_by_name_and_nothing_else(tmp_path):
    """AC-10 / FR-07: save_weights of a model with MoE blocks writes one .npz with every parameter by name (gate and every expert of both blocks included) and the format key of Sequential, and nothing else (no gate_weights, no attention weights)."""
    model = trained('numpy')
    path  = model.save_weights(str(tmp_path / 'w'))
    assert path.endswith('.npz')
    arrays = read_file(path)
    names  = sorted(p.name for p in model.parameters())
    assert sorted(k for k in arrays if not k.startswith('__')) == names
    assert [k for k in arrays if k.startswith('__')] == ['__ztlearn__/format']
    blocks = [l.name for l in model.layers if type(l).__name__ == 'TransformerBlock']
    assert len(blocks) == BLOCKS
    for b in blocks:
        for tail in ('feed_forward/gate/weights', 'feed_forward/gate/bias', 'feed_forward/expert_0/hidden/weights', 'feed_forward/expert_2/output/bias'):
            assert '{}/{}'.format(b, tail) in arrays, tail
    assert not any('gate_weights' in k or 'attention_weights' in k for k in arrays)


@pytest.mark.parametrize('backend_name', common.BACKENDS)
def test_ac10_load_into_a_fresh_model_gives_identical_outputs_and_the_optimizer_state_round_trips(tmp_path, backend_name):
    """AC-10 / FR-07: a fresh model of the same configuration with other weights, after load_weights(path, optimizer = True), has bit-identical parameters and logits, and one more training step on both gives the same parameters within 1e-12 (the optimizer state was restored), on the same backend."""
    saved = trained(backend_name)
    path  = saved.save_weights(str(tmp_path / 'w'), optimizer = True)
    x = tokens(4, 9)
    want = common.to_np(saved.predict(x))
    common.setup(backend_name, 'manual', 'float64')
    fresh = moe_model(seed = 99)
    a, b  = common.param_values(saved), common.param_values(fresh)
    assert not np.array_equal(a['dense_1/weights'], b['dense_1/weights'])
    fresh.load_weights(path, optimizer = True)
    b = common.param_values(fresh)
    assert sorted(a) == sorted(b) and all(np.array_equal(a[n], b[n]) for n in a)
    assert np.array_equal(common.to_np(fresh.predict(x)), want)
    xs, ys = tokens(8, 4), tokens(8, 5)
    for model in (saved, fresh):
        model.train_on_batch(xs, ys, epoch_num = 3, batch_num = 2, batch_size = 8)
    a, b = common.param_values(saved), common.param_values(fresh)
    for n in a:
        common.assert_close(b[n], a[n], 1e-12, n)


@pytest.mark.parametrize('writer, reader', [('numpy', 'torch'), ('torch', 'numpy')])
def test_ac10_a_file_written_on_one_backend_loads_on_the_other(tmp_path, writer, reader):
    """AC-10 / FR-07: the weights file of a model with MoE blocks written on numpy loads on torch and the reverse; the logits agree within 1e-9 (float64) and the parameters within 1e-12."""
    common.need('torch')
    saved = trained(writer)
    path  = saved.save_weights(str(tmp_path / 'w'))
    x = tokens(4, 9)
    want = common.to_np(saved.predict(x))
    ref  = common.param_values(saved)
    common.setup(reader, 'manual', 'float64')
    fresh = moe_model(seed = 99)
    fresh.load_weights(path)
    common.assert_close(fresh.predict(x), want, 1e-9, 'logits')
    for n, v in common.param_values(fresh).items():
        common.assert_close(v, ref[n], 1e-12, n)


def test_ac10_a_file_of_another_number_of_experts_raises_value_error_and_changes_nothing(tmp_path):
    """AC-10 / FR-07 (existing load behaviour): loading the file of a model with 2 experts into one with 3 raises ValueError and leaves every parameter of the target unchanged; a file with another top_k (same sizes) loads."""
    common.setup('numpy', 'manual', 'float64')
    target = moe_model(seed = 5)
    before = common.param_values(target)
    other  = moe_model(seed = 6, experts = 2)
    path   = other.save_weights(str(tmp_path / 'two'))
    with pytest.raises(ValueError):
        target.load_weights(path)
    after = common.param_values(target)
    assert all(np.array_equal(before[n], after[n]) for n in before)
    same_sizes = moe_model(seed = 7, top_k = 1)
    target.load_weights(same_sizes.save_weights(str(tmp_path / 'topk1')))
    assert all(np.array_equal(common.param_values(target)[n], common.param_values(same_sizes)[n]) for n in before)


# ------------------------------------------------------------------ the GPT file written at 5acfb2a

def stored_gpt():
    with open(os.path.join(common.HERE, 'gpt_5acfb2a.json')) as f:
        return json.load(f)


PATH = os.path.join(common.HERE, 'gpt_5acfb2a.npz')


def test_ac10_the_stored_gpt_file_is_what_the_generator_describes():
    """AC-10 (data): the stored .npz holds the parameters of the GPT of f9common.GPT_KWARGS by name (set from the closed formula) plus the format key, and nothing is pickled."""
    arrays = read_file(PATH)
    names  = stored_gpt()['parameters']
    assert sorted(k for k in arrays if not k.startswith('__')) == sorted(names) and len(names) > 20
    for n in names:
        assert np.array_equal(arrays[n], common.formula_values(n, arrays[n].shape)), n
    assert os.path.getsize(PATH) < 60000


@pytest.mark.parametrize('backend_name', common.BACKENDS)
def test_ac10_a_gpt_weight_file_written_at_5acfb2a_still_loads_and_gives_the_stored_output(backend_name):
    """AC-10 / section 3: a fresh GPT of the stored sizes, after load_weights of the file written at commit 5acfb2a, has the stored parameter names and values (the formula's), gives the logits stored from that commit within 1e-10 (numpy) and 1e-9 (torch), and the same greedy continuation."""
    from ztlearn.dl.models import GPT
    common.setup(backend_name, 'manual', 'float64', seed = 99)
    model = GPT(**common.GPT_KWARGS)
    assert [p.name for p in model.parameters()] == stored_gpt()['parameters']
    model.load_weights(PATH)
    for p in model.parameters():
        common.assert_close(p.value, common.formula_values(p.name, tuple(p.value.shape)), 1e-15, p.name)
    toks = common.gpt_tokens()
    common.assert_close(model.predict(toks), np.array(stored_gpt()['logits']), 1e-10 if backend_name == 'numpy' else 1e-9, 'logits')
    got = model.generate(toks[:, :3], 5, temperature = 0)
    assert np.asarray(got).tolist() == stored_gpt()['greedy']
