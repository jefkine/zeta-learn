# -*- coding: utf-8 -*-
"""FEAT-017 AC-07 (FR-04): the Shakespeare example (examples/text/shakespeare/shakespeare_gpt.py), run as a subprocess from its own directory
(MPLBACKEND=Agg, 4 threads) on the short text of ztlearn/datasets/text/ that FEAT-008 uses, with small options. A tiny run prints none of START:,
FINISH:, TIMER: and Computing; its output is, as specified in FEAT-008, one run line, one `epoch i/n: train loss/token ... | valid loss/token ... |
valid perplexity ...` line per epoch (four decimals, two for the perplexity) and the generated block `--- generated ---`, the text of
len(prompt) + generate characters starting with the prompt, `--- end ---`. Nothing else is printed before the block (no empty line, no carriage
return), and the epoch lines are the numbers of the same steps done through the public API (the quiet fit changes nothing numerically)."""

import functools
import math
import re

import pytest

import f17common as common

SMALL = ['--text', 'tinyshakespeare_short.txt', '--chars', '3000', '--length', '16', '--step', '8', '--embedding', '16', '--layers', '1',
         '--heads', '2', '--epochs', '2', '--batch-size', '16', '--generate', '50', '--prompt', 'First', '--seed', '1']


@functools.lru_cache(maxsize = None)
def run_example(args, backend = 'numpy', mode = 'manual'):
    proc = common.run([common.sys.executable, common.SHAKES] + list(args), timeout = 900, extra_env = common.config_env(backend, mode), cwd = common.SHAKES_DIR)
    return common.text_of(proc)


def head_and_block(out):
    assert out.count('--- generated ---') == 1 and out.count('--- end ---') == 1, out[-600:]
    m = common.SHAKES_BLOCK.search(out)
    assert m, out[-600:]
    return out[:m.start()], m.group(1)


@pytest.mark.parametrize('backend, mode', common.CONFIGS, ids = common.CONFIG_IDS)
def test_ac07_a_tiny_run_prints_none_of_the_logging_words(backend, mode):
    """AC-07: the run exits 0 with no traceback, and neither standard output nor standard error contains START:, FINISH:, TIMER: or Computing."""
    code, out, err = run_example(tuple(SMALL), backend, mode)
    assert code == 0 and 'Traceback' not in err, (code, out[-1200:], err[-1500:])
    for word in common.NOISE:
        assert word not in out + err, word


@pytest.mark.parametrize('backend, mode', common.CONFIGS, ids = common.CONFIG_IDS)
def test_ac07_the_run_line_the_epoch_lines_and_the_generated_text_are_as_in_feat_008(backend, mode):
    """AC-07 / FR-04: before the block the output is exactly a run line and two epoch lines `epoch i/2:` (i from 1) in the FEAT-008 format, with no empty line and no carriage return; the block is the prompt `First` followed by 50 characters, between the two marker lines."""
    code, out, err = run_example(tuple(SMALL), backend, mode)
    assert code == 0, err[-1500:]
    head, block = head_and_block(out)
    assert '\r' not in head
    lines = head.rstrip('\n').split('\n')
    assert head.endswith('\n') and len(lines) == 3, lines
    assert all(l.strip() for l in lines), lines
    assert common.SHAKES_RUN.match(lines[0]), lines[0]
    got = [common.SHAKES_EPOCH.match(l) for l in lines[1:]]
    assert all(got), lines
    assert [m.group(1, 2) for m in got] == [('1', '2'), ('2', '2')]
    for m in got:
        train, valid, perplexity = float(m.group(3)), float(m.group(4)), float(m.group(5))
        assert train > 0 and valid > 0 and abs(perplexity - math.exp(valid)) <= 0.0051 + 1.1e-4 * math.exp(valid)
    assert len(block) == len('First') + 50 and block.startswith('First')
    with open(common.TEXT_DIR + '/tinyshakespeare_short.txt', encoding = 'utf-8') as f:
        assert set(block) <= set(f.read()[:3000])


def test_ac07_generate_zero_prints_no_block_and_the_other_lines_stay():
    """AC-07: with --generate 0 and one epoch the output is the run line and one epoch line, no marker line, none of the logging words."""
    args = [a for a in SMALL]
    args[args.index('--generate') + 1] = '0'
    args[args.index('--epochs') + 1] = '1'
    code, out, err = run_example(tuple(args))
    assert code == 0, err[-1500:]
    lines = out.rstrip('\n').split('\n')
    assert len(lines) == 2 and common.SHAKES_RUN.match(lines[0]) and common.SHAKES_EPOCH.match(lines[1]), lines
    assert '--- generated ---' not in out and '\r' not in out


def test_ac07_the_first_epoch_line_equals_the_same_steps_done_with_the_public_api():
    """AC-07: the three numbers of the first epoch line equal those of the same steps done here through the public API (tokenizer, split, windows, B.seed, GPT, adam, fit(epochs = 1, validation_data)) with log = False on numpy, to the printed precision: the quiet fit trains exactly as before."""
    code, out, err = run_example(tuple(SMALL))
    assert code == 0, err[-1500:]
    printed = [common.SHAKES_EPOCH.match(l) for l in out.split('\n') if common.SHAKES_EPOCH.match(l)][0]

    from ztlearn import backend as B
    from ztlearn.dl.models import GPT
    from ztlearn.optimizers import register_opt
    from ztlearn.utils import CharTokenizer, next_token_pairs, perplexity
    with open(common.TEXT_DIR + '/tinyshakespeare_short.txt', encoding = 'utf-8') as f:
        text = f.read()[:3000]
    tok    = CharTokenizer(text)
    tokens = tok.encode(text)
    n_valid = int(len(tokens) * 0.1)
    train, valid = tokens[:len(tokens) - n_valid], tokens[len(tokens) - n_valid:]
    tx, ty = next_token_pairs(train, 16, 8)
    vx, vy = next_token_pairs(valid, 16, 16)
    B.seed(1)
    model = GPT(tok.vocab_size, 16, 16, 1, 2, dropout = 0.0, num_experts = None, expert_top_k = None, tie_weights = False, positional = 'learned')
    model.compile(optimizer = register_opt(optimizer_name = 'adam', lr = 0.003))
    stats = model.fit(tx, ty, batch_size = 16, epochs = 1, validation_data = (vx, vy), log = False)
    assert float(printed.group(3)) == pytest.approx(float(stats['train_loss'][0]) / 16, abs = 1.1e-4)
    assert float(printed.group(4)) == pytest.approx(float(stats['valid_loss'][0]) / 16, abs = 1.1e-4)
    assert float(printed.group(5)) == pytest.approx(perplexity(stats['valid_loss'][0], 16), abs = 0.0051, rel = 1e-3)
