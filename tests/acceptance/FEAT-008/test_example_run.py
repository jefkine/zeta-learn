# -*- coding: utf-8 -*-
"""FEAT-008 AC-04 to AC-07: the example run as a subprocess from its own directory (MPLBACKEND=Agg, 4 threads), with small options. The
output contract is section 4; the references are computed here from the options (f8common)."""

import math
import os

import pytest

import f8common as common


def need(backend_name):
    if backend_name == 'torch':
        pytest.importorskip('torch')


def check_ok(res):
    assert res.returncode == 0, res.tail()


def check_output(res, opts, epochs):
    """ the run line, the epoch lines and the block, against what the options imply """
    o      = common.merged(opts)
    counts = common.parse_run_line(res.out)
    assert counts == common.expected_counts(opts), (counts, common.expected_counts(opts))
    lines = common.parse_epoch_lines(res.out)
    assert [(i, n) for i, n, *_ in lines] == [(i + 1, epochs) for i in range(epochs)], lines
    assert len(common.epoch_line_strings(res.out)) == epochs
    block = common.parse_block(res.out)
    if o['generate'] == 0:
        assert block is None
    else:
        assert block is not None, res.out[-800:]
        text = common.read_text(o['text'], o['chars'])
        assert len(block) == len(o['prompt']) + o['generate'], (len(block), len(o['prompt']) + o['generate'])
        assert block.startswith(o['prompt'])
        assert set(block) <= set(text), set(block) - set(text)
    return lines


# ------------------------------------------------------------------ AC-04

@pytest.mark.parametrize('backend_name, mode', common.CONFIGS, ids = common.CONFIG_IDS)
def test_ac04_the_example_runs_in_every_configuration_and_prints_the_three_kinds_of_line(backend_name, mode):
    """AC-04: with small options (2 epochs, --generate 50) the example exits 0 on numpy and torch in manual and auto mode; one run line whose counts equal those computed from the options, one epoch line per epoch, and a generated block starting with the prompt, of len(prompt) + 50 characters, all of them in the vocabulary."""
    need(backend_name)
    res = common.run_example(common.SMALL, backend_name, mode)
    check_ok(res)
    lines = check_output(res, common.SMALL, 2)
    for _, _, tl, vl, vp in lines:
        assert tl > 0 and vl > 0 and vp > 1


def test_ac04_generate_zero_prints_no_block_and_the_other_lines_stay():
    """AC-04 / section 8: --generate 0 exits 0, prints the run line and the epoch lines and neither marker line."""
    opts = dict(common.SMALL, generate = 0, epochs = 1)
    res  = common.run_example(opts)
    check_ok(res)
    check_output(res, opts, 1)
    assert '--- generated ---' not in res.out and '--- end ---' not in res.out


def test_ac04_chars_zero_uses_the_whole_file_and_the_default_prompt_and_options_of_section_4():
    """AC-04 / section 8: --chars 0 reads the whole short file (13672 characters, 58 distinct); the default prompt ROMEO: is used; the defaults of section 4 for the options not given (validation 0.1, temperature 0.8, top-k 20) are accepted."""
    opts = dict(text = common.SHORT_TEXT, chars = 0, length = 16, step = 16, embedding = 16, layers = 1, heads = 2, epochs = 1, batch_size = 64, generate = 20)
    res  = common.run_example(opts)
    check_ok(res)
    counts = common.parse_run_line(res.out)
    assert counts['chars'] == 13672 and counts['vocab'] == 58
    check_output(res, opts, 1)
    assert common.parse_block(res.out).startswith('ROMEO:')


def test_ac04_top_k_zero_dropout_and_temperature_options_are_accepted():
    """AC-04 / section 8: --top-k 0 (no top-k), --dropout 0.1 and --temperature 1.0 run; the parameter count is the same as without dropout."""
    opts = dict(common.SMALL, top_k = 0, dropout = 0.1, temperature = 1.0, epochs = 1)
    res  = common.run_example(opts)
    check_ok(res)
    check_output(res, opts, 1)


def test_ac04_a_prompt_longer_than_length_is_allowed():
    """AC-04 / section 8: a prompt longer than --length (6 characters, length 4) is not an error; the block is prompt + generated characters."""
    opts = dict(common.SMALL, length = 4, step = 4, prompt = 'First ', generate = 12, epochs = 1)
    res  = common.run_example(opts)
    check_ok(res)
    check_output(res, opts, 1)


def snapshot(*dirs):
    out = {}
    for d in dirs:
        for base, subdirs, names in os.walk(d):
            subdirs[:] = [s for s in subdirs if s != '__pycache__']
            for n in names:
                p = os.path.join(base, n)
                st = os.stat(p)
                out[p] = (st.st_size, st.st_mtime_ns)
    return out


def test_ac04_the_example_writes_no_file_and_downloads_nothing():
    """AC-04 / FR-05: a run leaves the example directory, the text directory and the repository root as they were (names, sizes, modification times; __pycache__ left out); the output reports no download."""
    watch  = [common.EXAMPLE_DIR, common.TEXT_DIR]
    root_files = {n: os.stat(os.path.join(common.ROOT, n)).st_mtime_ns for n in os.listdir(common.ROOT) if os.path.isfile(os.path.join(common.ROOT, n))}
    before = snapshot(*watch)
    res    = common.run_example(common.SMALL, fresh = True)
    check_ok(res)
    assert snapshot(*watch) == before
    assert root_files == {n: os.stat(os.path.join(common.ROOT, n)).st_mtime_ns for n in root_files}
    assert 'ownload' not in res.out + res.err


# ------------------------------------------------------------------ AC-05

def test_ac05_valid_perplexity_is_exp_of_valid_loss_per_token_in_every_epoch_line():
    """AC-05: in every epoch line, valid perplexity equals exp(valid loss/token) to the printed precision (0.005 for the two decimals, plus the effect of the four-decimal loss, relative 1e-4)."""
    res = common.run_example(dict(common.SMALL, epochs = 3, generate = 0))
    check_ok(res)
    lines = common.parse_epoch_lines(res.out)
    assert len(lines) == 3
    for _, _, tl, vl, vp in lines:
        want = math.exp(vl)
        assert abs(vp - want) <= 0.0051 + 1.1e-4 * want, (vl, vp, want)


def test_ac05_the_first_epoch_equals_the_same_steps_done_with_the_public_api():
    """AC-05: for the SMALL setting, the three numbers of the first epoch line equal those obtained here from the same seed and steps (tokenizer, split, windows, B.seed, GPT, compile with adam, fit(epochs = 1, validation_data)) on numpy within 1e-3 (the perplexity: relative 1e-3 plus the printed precision)."""
    from ztlearn import backend as B
    from ztlearn.dl.models import GPT
    from ztlearn.optimizers import register_opt
    from ztlearn.utils import CharTokenizer, next_token_pairs
    o   = common.merged(common.SMALL)
    res = common.run_example(common.SMALL)
    check_ok(res)
    printed = common.parse_epoch_lines(res.out)[0]

    text   = common.read_text(o['text'], o['chars'])
    tok    = CharTokenizer(text)
    tokens = tok.encode(text)
    train, valid = common.split_tokens(tokens, o['validation'])
    tx, ty = next_token_pairs(train, o['length'], o['step'])
    vx, vy = next_token_pairs(valid, o['length'], o['length'])
    B.set_backend('numpy')
    B.set_differentiation('manual')
    B.seed(o['seed'])
    model = GPT(tok.vocab_size, o['length'], o['embedding'], o['layers'], o['heads'], dropout = o['dropout'])
    model.compile(optimizer = register_opt(optimizer_name = 'adam', lr = o['lr']))
    stats = model.fit(tx, ty, batch_size = o['batch_size'], epochs = 1, validation_data = (vx, vy))
    train_pt = float(stats['train_loss'][0]) / o['length']
    valid_pt = float(stats['valid_loss'][0]) / o['length']
    assert abs(printed[2] - train_pt) <= 1e-3, (printed, train_pt)
    assert abs(printed[3] - valid_pt) <= 1e-3, (printed, valid_pt)
    want = math.exp(valid_pt)
    assert abs(printed[4] - want) <= 0.0051 + 1e-3 * want, (printed, want)


# ------------------------------------------------------------------ AC-06

def test_ac06_the_example_learns_and_beats_the_unigram_model():
    """AC-06: with the setting AC06_OPTS (20000 characters, 4 epochs; under AC06_MAX_SECONDS on numpy) the valid loss/token falls from the first to the last epoch and ends below the loss per token of the add-one smoothed unigram model of the training text, measured on the targets of the validation windows (computed here)."""
    o   = common.merged(common.AC06_OPTS)
    res = common.run_example(common.AC06_OPTS)
    check_ok(res)
    assert res.elapsed < common.AC06_MAX_SECONDS, res.elapsed
    lines = common.parse_epoch_lines(res.out)
    assert len(lines) == o['epochs']
    text   = common.read_text(o['text'], o['chars'])
    vocab  = sorted(set(text))
    tokens = [vocab.index(c) for c in text]
    train, valid = common.split_tokens(tokens, o['validation'])
    _, vy = common.windows(valid, o['length'], o['length'])
    targets = [t for row in vy for t in row]
    uni = common.unigram_loss_per_token(train, targets, len(vocab))
    first, last = lines[0][3], lines[-1][3]
    assert last < first, (first, last)
    assert last < uni, (last, uni)
    assert 2.0 < uni < 4.5   # control: the unigram loss is that of a text with 65 characters, not a degenerate value


# ------------------------------------------------------------------ AC-07

def test_ac07_same_options_and_seed_give_identical_epoch_lines_and_text_and_another_seed_another_text():
    """AC-07: two fresh runs with the same options and seed on numpy print identical epoch lines and generated text; a run with another seed generates another text."""
    opts = dict(common.SMALL, generate = 60)
    a = common.run_example(opts, fresh = True)
    b = common.run_example(opts, fresh = True)
    c = common.run_example(dict(opts, seed = 2), fresh = True)
    for r in (a, b, c):
        check_ok(r)
    assert common.epoch_line_strings(a.out) == common.epoch_line_strings(b.out) and len(common.epoch_line_strings(a.out)) == 2
    ta, tb, tc = (common.parse_block(r.out) for r in (a, b, c))
    assert ta is not None and ta == tb
    assert tc is not None and tc != ta
