# -*- coding: utf-8 -*-
"""FEAT-016 AC-10: training. A small Transformer with pad_token learns to sort sources of 2 to 6 digits (mixed lengths in every batch, right-padded with 0, digits
1..9) to a held-out exact match of at least TRAIN_EXACT_MIN with a fixed seed (numpy, manual, masked loss by default, translate with an end token); auto mode and
torch give the same first-batch loss as numpy manual from the same weights; save_weights and load_weights reproduce the logits (a mask is not a parameter).
THE SIZES BELOW ARE NOT CALIBRATED: they were chosen from FEAT-015's sorting task without an implementation to run against (see the report); the orchestrator
adjusts the named constants before the lock."""

import json
import os
import sys

import numpy as np
import pytest

import f16common as common

DIGITS, PAD_ID, START_ID, END_ID = 6, 0, 10, 11
TRAIN_EMB, TRAIN_LAYERS, TRAIN_HEADS = 32, 2, 4
TRAIN_N, VALID_N, TRAIN_EPOCHS, TRAIN_BATCH, TRAIN_LR = 4000, 400, 16, 32, 0.003
TRAIN_SEED, TRAIN_DATA_SEED, VALID_DATA_SEED = 5, 71, 72
TRAIN_EXACT_MIN = 0.95


def data(n, seed):
    """ sources (n, 6) of 2..6 digits padded with 0, targets (n, 7): the digits sorted ascending, END, then 0 """
    rng = np.random.RandomState(seed)
    lengths = rng.randint(2, DIGITS + 1, n)
    src, tgt = np.zeros((n, DIGITS), dtype = np.int64), np.zeros((n, DIGITS + 1), dtype = np.int64)
    for i, length in enumerate(lengths):
        digits = rng.randint(1, 10, length)
        src[i, :length] = digits
        tgt[i, :length] = np.sort(digits)
        tgt[i, length] = END_ID
    return src, tgt


def build(seed = TRAIN_SEED):
    from ztlearn import backend as B
    from ztlearn.dl.models import Transformer
    from ztlearn.optimizers import register_opt
    B.seed(seed)
    model = Transformer(10, 12, DIGITS, DIGITS + 1, TRAIN_EMB, TRAIN_LAYERS, TRAIN_HEADS, pad_token = PAD_ID)
    model.compile(optimizer = register_opt(optimizer_name = 'adam', lr = TRAIN_LR))
    return model


def test_ac10_the_sorting_data_is_mixed_in_length_and_padded():
    """AC-10 (control of the data): sources have every length from 2 to 6 in the training set, are right-padded with 0, and the targets are the sorted digits, END, 0."""
    src, tgt = data(500, TRAIN_DATA_SEED)
    lengths = (src != 0).sum(axis = 1)
    assert sorted(set(lengths.tolist())) == [2, 3, 4, 5, 6] and np.all(tgt[np.arange(500), lengths] == END_ID)
    assert all(np.all(np.sort(src[i, :l]) == tgt[i, :l]) and np.all(src[i, l:] == 0) for i, l in enumerate(lengths))


def test_ac10_a_small_model_learns_to_sort_mixed_length_padded_sources():
    """AC-10: after TRAIN_EPOCHS epochs the held-out exact match of translate(valid sources, START, end_token = END) against the targets (sorted digits, END,
    pad) is at least TRAIN_EXACT_MIN, and the training loss per real token fell."""
    from ztlearn.utils import seq2seq_pairs
    common.setup('numpy', 'manual', 'float32', seed = TRAIN_SEED)
    src, tgt = data(TRAIN_N, TRAIN_DATA_SEED)
    vsrc, vtgt = data(VALID_N, VALID_DATA_SEED)
    x, y   = seq2seq_pairs(src, tgt, START_ID, pad_token = PAD_ID)
    vx, vy = seq2seq_pairs(vsrc, vtgt, START_ID, pad_token = PAD_ID)
    model  = build()
    stats  = model.fit(x, y, batch_size = TRAIN_BATCH, epochs = TRAIN_EPOCHS, validation_data = (vx, vy), log = False)
    assert stats['train_loss'][-1] < 0.5 * stats['train_loss'][0]
    out   = model.translate(vsrc, START_ID, end_token = END_ID)
    exact = float(np.mean(np.all(out == vtgt, axis = 1)))
    assert exact >= TRAIN_EXACT_MIN, 'held-out exact match {:.3f} of {} (min {})'.format(exact, VALID_N, TRAIN_EXACT_MIN)


FIRST = ('import sys, json; sys.path.insert(0, {here!r}); import f16common as c; c.setup(sys.argv[2], sys.argv[1], "float64"); '
         'm = c.make_model(pad_token = c.PAD); l, g = c.int_grads(m, *c.joined(c.SOURCES, c.TARGETS)); print(json.dumps(l))')


@pytest.mark.parametrize('backend, mode', [('numpy', 'auto'), ('torch', 'manual'), ('torch', 'auto')])
def test_ac10_auto_mode_and_torch_give_the_first_batch_loss_of_numpy_manual(backend, mode):
    """AC-10: the loss of one batch of padded data (masked loss, the same weights by name) is the same (within 1e-9) in numpy auto, torch manual and torch auto
    as in numpy manual."""
    common.setup('numpy', 'manual', 'float64')
    want, _ = common.int_grads(common.make_model(pad_token = common.PAD), *common.joined(common.SOURCES, common.TARGETS))
    if backend == 'numpy':
        common.setup('numpy', mode, 'float64')
        got, _ = common.int_grads(common.make_model(pad_token = common.PAD), *common.joined(common.SOURCES, common.TARGETS))
    else:
        pytest.importorskip('torch')
        proc = common.run([sys.executable, '-c', FIRST.format(here = common.HERE), mode, 'torch'], extra_env = {'ZTLEARN_BACKEND': 'torch'}, timeout = 900)
        assert proc.returncode == 0, proc.stderr[-2000:]
        got = json.loads(proc.stdout.strip().splitlines()[-1])
    assert abs(got - want) <= 1e-9, (got, want)


def test_ac10_save_and_load_reproduce_the_logits_and_the_file_has_no_mask(tmp_path):
    """AC-10 / section 3: save_weights then load_weights into a fresh model with the same pad_token reproduces the logits bit for bit on padded data; the file
    holds the arrays of the parameters only (the names equal those of a model without a pad token)."""
    common.setup('numpy', 'manual', 'float64')
    a = common.make_model(pad_token = common.PAD)
    x, _ = common.joined(common.SOURCES, common.TARGETS)
    path = a.save_weights(str(tmp_path / 'w'))
    b = common.make_model(pad_token = common.PAD, seed = 99)
    b.load_weights(path)
    assert np.array_equal(common.to_np(a.forward(common.arr(x), False)), common.to_np(b.forward(common.arr(x), False)))
    plain = common.make_model(seed = 3)
    other = plain.save_weights(str(tmp_path / 'plain'))
    with np.load(path, allow_pickle = False) as one, np.load(other, allow_pickle = False) as two:
        assert sorted(one.files) == sorted(two.files)
