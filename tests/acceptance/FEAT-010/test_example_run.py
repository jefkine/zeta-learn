# -*- coding: utf-8 -*-
"""FEAT-010 AC-09: the example run as a subprocess from its own directory (MPLBACKEND=Agg, 4 threads) with the SMALL options of FEAT-008 and
--experts 3 --expert-top-k 2. The output contract is FEAT-008 section 4 (unchanged); the references are computed here: the parameter count
from a GPT built with the same arguments, the first epoch from the same steps done with the public API (the order of FEAT-008 section 4: read
the text, tokenizer, split, windows, B.seed, GPT, compile with adam, fit one epoch with validation data), with the tolerances of FEAT-008 AC-05
(1e-3 on the losses per token; the perplexity relative 1e-3 plus the printed precision). "Without the options the output is unchanged" is
checked with machine-independent comparisons only (explicit --experts 0 --expert-top-k 0 against no options, the first epoch by hand, the
parameter count of a plain GPT); no printed digit or sampled character of a training run is compared with a stored value."""

import math

import pytest

import f10common as common

MOE   = dict(common.SMALL, **common.MOE_OPTS)
E, K  = common.MOE_OPTS['experts'], common.MOE_OPTS['expert_top_k']


def check_ok(res):
    assert res.returncode == 0, res.tail()


def expected_counts(opts, experts = None, top_k = None):
    from ztlearn.dl.models import GPT
    o      = common.merged(opts)
    text   = common.read_text(o['text'], o['chars'])
    vocab  = sorted(set(text))
    tokens = [vocab.index(c) for c in text]
    n_valid = int(len(tokens) * o['validation'])
    extra  = {} if experts is None else dict(num_experts = experts, expert_top_k = top_k)
    from ztlearn import backend as B
    B.set_backend('numpy')
    model = GPT(len(vocab), o['length'], o['embedding'], o['layers'], o['heads'], dropout = o['dropout'], **extra)
    return dict(chars = len(text), vocab = len(vocab),
                train_windows = common.window_count(len(tokens) - n_valid, o['length'], o['step']),
                valid_windows = common.window_count(n_valid, o['length'], o['length']),
                parameters    = common.parameter_count(model))


def check_output(res, opts, epochs, experts = None, top_k = None):
    o      = common.merged(opts)
    counts = common.parse_run_line(res.out)
    assert counts == expected_counts(opts, experts, top_k), (counts, expected_counts(opts, experts, top_k))
    lines = common.parse_epoch_lines(res.out)
    assert [(i, n) for i, n, *_ in lines] == [(i + 1, epochs) for i in range(epochs)], lines
    block = common.parse_block(res.out)
    if o['generate'] == 0:
        assert block is None
    else:
        assert block is not None, res.out[-800:]
        text = common.read_text(o['text'], o['chars'])
        assert len(block) == len(o['prompt']) + o['generate'] and block.startswith(o['prompt']) and set(block) <= set(text)
    return counts, lines


@pytest.mark.parametrize('backend_name, mode', common.CONFIGS, ids = common.CONFIG_IDS)
def test_ac09_the_example_with_experts_runs_in_every_configuration_and_prints_the_three_kinds_of_line(backend_name, mode):
    """AC-09 / section 5: with small options and --experts 3 --expert-top-k 2 the example exits 0 on numpy and torch in manual and auto mode;
    one run line whose parameters= equals the parameter count of GPT(..., num_experts = 3, expert_top_k = 2) built here, one epoch line per
    epoch (2) in the FEAT-008 format and a generated block of len(prompt) + 50 characters starting with the prompt."""
    common.need(backend_name)
    res = common.run_example(MOE, backend_name, mode)
    check_ok(res)
    counts, lines = check_output(res, MOE, 2, E, K)
    for _, _, tl, vl, vp in lines:
        assert tl > 0 and vl > 0 and vp > 1


def test_ac09_the_parameters_in_the_run_line_count_the_experts_weights():
    """AC-09 / section 4: parameters= with experts is larger than without by what the experts add, worked out from the sizes (gate and 3
    feed-forward networks per block instead of one network): the difference is worked out here from the formula, independently of GPT, and
    the other three numbers of the run line are those of the run without experts."""
    res_plain = common.run_example(common.SMALL)
    res_moe   = common.run_example(MOE)
    check_ok(res_plain)
    check_ok(res_moe)
    plain, moe = common.parse_run_line(res_plain.out), common.parse_run_line(res_moe.out)
    dim, layers = common.SMALL['embedding'], common.SMALL['layers']
    ff = dim * 4 * dim + 4 * dim + 4 * dim * dim + dim
    assert moe['parameters'] - plain['parameters'] == layers * (dim * E + E + (E - 1) * ff)
    assert (moe['chars'], moe['vocab'], moe['train_windows'], moe['valid_windows']) == \
           (plain['chars'], plain['vocab'], plain['train_windows'], plain['valid_windows'])


def test_ac09_the_first_epoch_line_equals_the_same_steps_done_with_the_public_api_with_experts():
    """AC-09: the three numbers of the first epoch line of --experts 3 --expert-top-k 2 equal those obtained here from the same seed and steps
    (GPT(..., num_experts = 3, expert_top_k = 2), compile with adam, fit one epoch with validation data) on numpy within 1e-3 (the perplexity:
    relative 1e-3 plus the printed precision)."""
    res = common.run_example(MOE)
    check_ok(res)
    printed = common.parse_epoch_lines(res.out)[0]
    train_pt, valid_pt, count, _ = common.first_epoch_by_hand(MOE, E, K)
    assert abs(printed[2] - train_pt) <= 1e-3, (printed, train_pt)
    assert abs(printed[3] - valid_pt) <= 1e-3, (printed, valid_pt)
    assert abs(printed[4] - math.exp(valid_pt)) <= 0.0051 + 1e-3 * math.exp(valid_pt), (printed, valid_pt)
    assert common.parse_run_line(res.out)['parameters'] == count


def test_ac09_the_first_epoch_with_experts_differs_from_the_run_without():
    """AC-09 (control): the first epoch line with experts is not that without them (the options reach the model)."""
    a = common.epoch_line_strings(common.run_example(MOE).out)
    b = common.epoch_line_strings(common.run_example(common.SMALL).out)
    assert a and b and a[0] != b[0]


def test_ac09_without_the_two_options_the_first_epoch_line_equals_the_run_without_experts():
    """AC-09: without --experts and --expert-top-k the numbers of the first epoch line equal what the same steps give here with a GPT built
    without the new arguments (within the tolerances of FEAT-008 AC-05), and the parameters= of the run line equals that count. (The
    comparison with explicit --experts 0 --expert-top-k 0 is in its own test.)"""
    plain = common.run_example(common.SMALL)
    check_ok(plain)
    printed = common.parse_epoch_lines(plain.out)[0]
    train_pt, valid_pt, count, _ = common.first_epoch_by_hand(common.SMALL)
    assert abs(printed[2] - train_pt) <= 1e-3 and abs(printed[3] - valid_pt) <= 1e-3, (printed, train_pt, valid_pt)
    assert common.parse_run_line(plain.out)['parameters'] == count


def test_ac09_without_the_two_options_the_run_line_equals_the_counts_of_a_plain_gpt():
    """AC-09 / section 5: the run line of a run without the two options holds the counts worked out here (chars, vocab, windows) and
    parameters= equal to the parameter count of a plain GPT (no num_experts argument) built by this test."""
    res = common.run_example(common.SMALL)
    check_ok(res)
    counts = common.parse_run_line(res.out)
    assert counts == expected_counts(common.SMALL), (counts, expected_counts(common.SMALL))


def test_ac09_explicit_zero_options_print_the_same_run_line_epoch_lines_and_block_as_no_options():
    """AC-09 / section 5 (machine-independent form of 'the output is unchanged'): two runs with the same other options and seed, one
    without --experts / --expert-top-k and one with --experts 0 --expert-top-k 0 given explicitly, print an identical run line, identical
    epoch lines and an identical generated block (no value is compared with a stored training run)."""
    plain = common.run_example(common.SMALL, fresh = True)
    zeros = common.run_example(dict(common.SMALL, experts = 0, expert_top_k = 0), fresh = True)
    check_ok(plain)
    check_ok(zeros)
    assert common.run_line_string(zeros.out) == common.run_line_string(plain.out)
    assert common.epoch_line_strings(zeros.out) == common.epoch_line_strings(plain.out) and len(common.epoch_line_strings(plain.out)) == 2
    assert common.parse_block(zeros.out) == common.parse_block(plain.out) and common.parse_block(plain.out) is not None


@pytest.mark.parametrize('experts, top_k', [(1, 0), (2, 1), (3, 3)], ids = ['one-expert', 'top-one', 'top-all'])
def test_ac09_edge_values_run(experts, top_k):
    """AC-09 / section 8: --experts 1, --experts 2 --expert-top-k 1 and --experts 3 --expert-top-k 3 (equal to --experts) run and print the
    three kinds of line; parameters= equals the count of the GPT with those arguments (0 for --expert-top-k means all experts)."""
    opts = dict(common.SMALL, epochs = 1, generate = 10, experts = experts, expert_top_k = top_k)
    res  = common.run_example(opts)
    check_ok(res)
    check_output(res, opts, 1, experts, None if top_k == 0 else top_k)


def test_ac09_experts_without_a_top_k_means_every_expert_contributes():
    """AC-09 / section 4: --experts 3 alone (--expert-top-k left at 0) maps to expert_top_k = None: the first epoch line equals the run of the
    same steps here with num_experts = 3 and expert_top_k = None, and differs from the run with top 2."""
    opts = dict(common.SMALL, experts = 3)
    res  = common.run_example(opts)
    check_ok(res)
    printed = common.parse_epoch_lines(res.out)[0]
    train_pt, valid_pt, count, _ = common.first_epoch_by_hand(opts, 3, None)
    assert abs(printed[2] - train_pt) <= 1e-3 and abs(printed[3] - valid_pt) <= 1e-3, (printed, train_pt, valid_pt)
    assert common.parse_run_line(res.out)['parameters'] == count
    assert common.epoch_line_strings(res.out)[0] != common.epoch_line_strings(common.run_example(MOE).out)[0]


def test_ac09_the_same_options_and_seed_give_identical_epoch_lines_with_experts():
    """AC-09: two fresh runs with experts and the same seed print identical epoch lines and generated text (numpy)."""
    a = common.run_example(MOE, fresh = True)
    b = common.run_example(MOE, fresh = True)
    check_ok(a)
    check_ok(b)
    assert common.epoch_line_strings(a.out) == common.epoch_line_strings(b.out) and len(common.epoch_line_strings(a.out)) == 2
    assert common.parse_block(a.out) == common.parse_block(b.out) and common.parse_block(a.out) is not None


def test_ac09_the_help_lists_the_two_options():
    """AC-09 / section 4: --help prints --experts and --expert-top-k."""
    res = common.run_raw(['--help'])
    assert res.returncode == 0, res.tail()
    assert '--experts' in res.out and '--expert-top-k' in res.out
