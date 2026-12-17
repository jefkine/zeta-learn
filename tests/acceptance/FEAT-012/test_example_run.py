# -*- coding: utf-8 -*-
"""FEAT-012 AC-11: the example run as a subprocess from its own directory (MPLBACKEND=Agg, 4 threads, PYTHONPATH set to the repository root so that
the ztlearn of the tree under test is the one imported) with the SMALL options of FEAT-008 and the option --positional. The output contract is
FEAT-008 section 4 (unchanged); the references are computed here: the parameter count from the closed formula of the sizes and from a GPT built
with the same arguments, the first epoch from the same steps done with the public API (the order of FEAT-008 section 4: read the text,
tokenizer, split, windows, B.seed, GPT, compile with adam, fit one epoch with validation data), with the tolerances of FEAT-008 AC-05 (1e-3 on the
losses per token; the perplexity relative 1e-3 plus the printed precision). 'Without the option the output is unchanged' is checked with
machine-independent comparisons only (two runs against each other, the first epoch by hand, the parameter count of a plain GPT); no printed digit
or sampled character of a training run is compared with a stored value."""

import math

import pytest

import f12common as common

MOE  = dict(common.SMALL, **common.MOE_OPTS)
E, K = common.MOE_OPTS['experts'], common.MOE_OPTS['expert_top_k']


def option(value):
    return ('--positional', value)


def check_ok(res):
    assert res.returncode == 0, res.tail()


def vocabulary(opts):
    o = common.merged(opts)
    return len(set(common.read_text(o['text'], o['chars'])))


def formula_count(opts, positional, experts = None):
    o = common.merged(opts)
    return common.expected_count(vocabulary(opts), o['length'], o['embedding'], o['layers'], o['heads'], None, experts, positional = positional)


def counts_expected(opts):
    o        = common.merged(opts)
    text     = common.read_text(o['text'], o['chars'])
    n_tokens = len(text)
    n_valid  = int(n_tokens * o['validation'])
    return dict(chars = n_tokens, vocab = vocabulary(opts), train_windows = common.window_count(n_tokens - n_valid, o['length'], o['step']),
                valid_windows = common.window_count(n_valid, o['length'], o['length']))


def check_output(res, opts, epochs, parameters):
    o      = common.merged(opts)
    counts = common.parse_run_line(res.out)
    want   = dict(counts_expected(opts), parameters = parameters)
    assert counts == want, (counts, want)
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
def test_ac11_the_example_with_positional_rotary_runs_in_every_configuration_and_prints_the_three_kinds_of_line(backend_name, mode):
    """AC-11 / FR-06: with small options and --positional rotary the example exits 0 on numpy and torch in manual and auto mode; one run
    line whose parameters= equals the count the test computes from the sizes (the learned count less length * embedding), one epoch line per
    epoch (2) in the FEAT-008 format and a generated block of len(prompt) + 50 characters starting with the prompt."""
    common.need(backend_name)
    res = common.run_example(common.SMALL, backend_name, mode, extra = option('rotary'))
    check_ok(res)
    counts, lines = check_output(res, common.SMALL, 2, formula_count(common.SMALL, 'rotary'))
    for _, _, tl, vl, vp in lines:
        assert tl > 0 and vl > 0 and vp > 1


def test_ac11_the_parameters_in_the_run_line_equal_the_count_of_the_same_gpt_built_by_hand():
    """AC-11 / spec section 5: parameters= with --positional rotary equals the count of GPT(..., positional = 'rotary') built here with the
    same sizes, is smaller than that of the run without the option by exactly length * embedding (worked out here from the sizes), and
    equals the count of the 'sinusoidal' run; the other numbers of the run line are those of the run without the option."""
    plain = common.run_example(common.SMALL)
    rot   = common.run_example(common.SMALL, extra = option('rotary'))
    sinus = common.run_example(common.SMALL, extra = option('sinusoidal'))
    for res in (plain, rot, sinus):
        check_ok(res)
    a, b, c = (common.parse_run_line(r.out) for r in (plain, rot, sinus))
    assert a['parameters'] - b['parameters'] == common.SMALL['length'] * common.SMALL['embedding']
    assert b['parameters'] == c['parameters']
    assert (a['chars'], a['vocab'], a['train_windows'], a['valid_windows']) == (b['chars'], b['vocab'], b['train_windows'], b['valid_windows'])
    _, _, count, _ = common.first_epoch_by_hand(dict(common.SMALL, epochs = 1), positional = 'rotary')
    assert b['parameters'] == count


def test_ac11_the_first_epoch_line_equals_the_same_steps_done_with_the_public_api_with_rotary():
    """AC-11: the three numbers of the first epoch line of --positional rotary equal those obtained here from the same seed and steps (GPT(...,
    positional = 'rotary'), compile with adam, fit one epoch with validation data) on numpy within 1e-3 (the perplexity: relative 1e-3 plus
    the printed precision)."""
    res = common.run_example(common.SMALL, extra = option('rotary'))
    check_ok(res)
    printed = common.parse_epoch_lines(res.out)[0]
    train_pt, valid_pt, count, _ = common.first_epoch_by_hand(common.SMALL, positional = 'rotary')
    assert abs(printed[2] - train_pt) <= 1e-3, (printed, train_pt)
    assert abs(printed[3] - valid_pt) <= 1e-3, (printed, valid_pt)
    assert abs(printed[4] - math.exp(valid_pt)) <= 0.0051 + 1e-3 * math.exp(valid_pt), (printed, valid_pt)
    assert common.parse_run_line(res.out)['parameters'] == count


@pytest.mark.parametrize('backend_name, mode', [('numpy', 'manual'), ('torch', 'auto')], ids = ['numpy-manual', 'torch-auto'])
def test_ac11_the_rotary_first_epoch_equals_the_run_of_the_test_on_each_backend(backend_name, mode):
    """AC-11: on numpy / manual and torch / auto the first epoch line of --positional rotary equals the in-process run of the test on the
    same backend and mode within 1e-3 (the example does not choose the backend: the environment does)."""
    common.need(backend_name)
    res = common.run_example(common.SMALL, backend_name, mode, extra = option('rotary'))
    check_ok(res)
    printed = common.parse_epoch_lines(res.out)[0]
    train_pt, valid_pt, _, _ = common.first_epoch_by_hand(common.SMALL, positional = 'rotary', backend_name = backend_name, mode = mode)
    assert abs(printed[2] - train_pt) <= 1e-3 and abs(printed[3] - valid_pt) <= 1e-3, (printed, train_pt, valid_pt)


def test_ac11_the_first_epoch_with_rotary_differs_from_the_runs_with_the_other_values():
    """AC-11 (control): the first epoch line of --positional rotary is not that of 'learned' or of 'sinusoidal' (the option reaches the
    model)."""
    a = common.epoch_line_strings(common.run_example(common.SMALL, extra = option('rotary')).out)
    b = common.epoch_line_strings(common.run_example(common.SMALL, extra = option('learned')).out)
    c = common.epoch_line_strings(common.run_example(common.SMALL, extra = option('sinusoidal')).out)
    assert a and b and c and a[0] != b[0] and a[0] != c[0] and b[0] != c[0]


def test_ac11_positional_sinusoidal_works_the_same_way():
    """AC-11: --positional sinusoidal exits 0, prints the three kinds of line, parameters= equals the closed formula for the sinusoidal
    model, and the first epoch equals the in-process run of GPT(..., positional = 'sinusoidal') within 1e-3."""
    res = common.run_example(common.SMALL, extra = option('sinusoidal'))
    check_ok(res)
    counts, lines = check_output(res, common.SMALL, 2, formula_count(common.SMALL, 'sinusoidal'))
    train_pt, valid_pt, count, _ = common.first_epoch_by_hand(common.SMALL, positional = 'sinusoidal')
    assert abs(lines[0][2] - train_pt) <= 1e-3 and abs(lines[0][3] - valid_pt) <= 1e-3 and counts['parameters'] == count


def test_ac11_without_the_option_the_lines_are_those_of_the_learned_run_of_the_test():
    """AC-11 / FR-06: without --positional the first epoch line equals what the same steps give here with a GPT built without the new
    argument (within the tolerances of FEAT-008 AC-05), parameters= equals the closed formula for 'learned' and that count; the run with
    --positional learned prints identical run line, epoch lines and generated block (two runs against each other)."""
    plain = common.run_example(common.SMALL)
    check_ok(plain)
    printed = common.parse_epoch_lines(plain.out)[0]
    train_pt, valid_pt, count, _ = common.first_epoch_by_hand(common.SMALL)
    assert abs(printed[2] - train_pt) <= 1e-3 and abs(printed[3] - valid_pt) <= 1e-3, (printed, train_pt, valid_pt)
    check_output(plain, common.SMALL, 2, formula_count(common.SMALL, 'learned'))
    assert common.parse_run_line(plain.out)['parameters'] == count
    explicit = common.run_example(common.SMALL, extra = option('learned'), fresh = True)
    check_ok(explicit)
    assert common.run_line_string(explicit.out) == common.run_line_string(plain.out)
    assert common.epoch_line_strings(explicit.out) == common.epoch_line_strings(plain.out)
    assert common.parse_block(explicit.out) == common.parse_block(plain.out)


def test_ac11_two_runs_with_rotary_print_the_same_lines():
    """AC-11 (machine-independent form): two fresh runs with --positional rotary and the same seed print an identical run line, identical
    epoch lines and an identical generated block (numpy)."""
    a = common.run_example(common.SMALL, fresh = True, extra = option('rotary'))
    b = common.run_example(common.SMALL, fresh = True, extra = option('rotary'))
    check_ok(a)
    check_ok(b)
    assert common.run_line_string(a.out) == common.run_line_string(b.out)
    assert common.epoch_line_strings(a.out) == common.epoch_line_strings(b.out) and len(common.epoch_line_strings(a.out)) == 2
    assert common.parse_block(a.out) == common.parse_block(b.out) and common.parse_block(a.out) is not None


def test_ac11_the_option_combines_with_the_experts_and_tie_options():
    """AC-11 / spec section 4: --positional rotary with --experts 3 --expert-top-k 2 exits 0 and prints the three kinds of line; parameters=
    equals the closed formula for a rotary model with 3 experts, and the first epoch equals GPT(..., positional = 'rotary', num_experts = 3,
    expert_top_k = 2) done here within 1e-3; with --tie-weights as well it exits 0 and has vocab * embedding + vocab fewer parameters."""
    res = common.run_example(MOE, extra = option('rotary'))
    check_ok(res)
    counts, lines = check_output(res, MOE, 2, formula_count(MOE, 'rotary', experts = E))
    train_pt, valid_pt, count, _ = common.first_epoch_by_hand(MOE, positional = 'rotary', experts = E, expert_top_k = K)
    assert abs(lines[0][2] - train_pt) <= 1e-3 and abs(lines[0][3] - valid_pt) <= 1e-3 and counts['parameters'] == count
    tied = common.run_example(common.SMALL, extra = option('rotary') + ('--tie-weights',))
    check_ok(tied)
    vocab, dim = counts['vocab'], common.SMALL['embedding']
    base = common.parse_run_line(common.run_example(common.SMALL, extra = option('rotary')).out)['parameters']
    assert base - common.parse_run_line(tied.out)['parameters'] == vocab * dim + vocab


def test_ac11_the_option_can_stand_anywhere_among_the_options():
    """AC-11: --positional rotary placed before and after the other options gives the same lines (same run line, same epoch lines)."""
    last  = common.run_example(common.SMALL, extra = option('rotary'))
    first = common.run_raw(list(option('rotary')) + common.to_args(common.SMALL))
    check_ok(last)
    check_ok(first)
    assert common.run_line_string(first.out) == common.run_line_string(last.out)
    assert common.epoch_line_strings(first.out) == common.epoch_line_strings(last.out)


def test_ac11_the_help_lists_the_option_and_its_choices():
    """AC-11 / spec section 4: --help exits 0, lists --positional with the three choices and still lists the earlier options."""
    res = common.run_raw(['--help'])
    assert res.returncode == 0, res.tail()
    assert '--positional' in res.out
    for word in ('learned', 'sinusoidal', 'rotary', '--tie-weights', '--experts', '--expert-top-k', '--seed'):
        assert word in res.out, word


@pytest.mark.parametrize('bad', ['rope', 'Rotary', '', 'none'], ids = ['rope', 'capital', 'empty', 'none'])
def test_ac11_a_value_outside_the_choices_exits_non_zero_before_training(bad):
    """AC-11 / section 9: --positional with a value outside learned, sinusoidal, rotary makes argparse stop with its own error (exit
    status 2, a message on stderr that names the argument) and nothing of the run is printed. Control: a valid value is accepted."""
    check_ok(common.run_example(common.SMALL, extra = option('rotary')))
    res = common.run_raw(common.to_args(common.SMALL) + ['--positional', bad])
    assert res.returncode == 2, res.tail()
    assert 'error' in res.err and 'positional' in res.err, res.err
    assert 'shakespeare gpt:' not in res.out and '--- generated ---' not in res.out and 'epoch' not in res.out


def test_ac11_the_option_without_a_value_is_an_argparse_error():
    """AC-11: --positional as the last word with no value exits with status 2 and prints nothing of the run."""
    res = common.run_raw(common.to_args(common.SMALL) + ['--positional'])
    assert res.returncode == 2 and 'positional' in res.err and 'shakespeare gpt:' not in res.out


def test_ac11_the_example_with_an_odd_head_size_and_rotary_exits_with_an_error_before_training():
    """AC-11 / section 9: --positional rotary with --embedding 18 --heads 6 (head size 3, odd) exits non-zero with a message that gives the
    head size, and prints no run line (the model is refused before training); with --positional learned the same sizes run."""
    opts = dict(common.SMALL, embedding = 18, heads = 6, epochs = 1, generate = 0)
    res = common.run_raw(common.to_args(opts) + list(option('rotary')))
    assert res.returncode != 0 and '3' in res.err and 'shakespeare gpt:' not in res.out and 'Traceback' not in res.err, res.tail()
    check_ok(common.run_raw(common.to_args(opts) + list(option('learned'))))
