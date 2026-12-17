# -*- coding: utf-8 -*-
"""FEAT-011 AC-12: the example run as a subprocess from its own directory (MPLBACKEND=Agg, 4 threads, PYTHONPATH set to the repository root) with
the SMALL options of FEAT-008 and the flag --tie-weights. The output contract is FEAT-008 section 4 (unchanged); the references are computed
here: the parameter count from the closed formula of the sizes and from a GPT built with the same arguments, the first epoch from the same steps
done with the public API (the order of FEAT-008 section 4: read the text, tokenizer, split, windows, B.seed, GPT, compile with adam, fit one
epoch with validation data), with the tolerances of FEAT-008 AC-05 (1e-3 on the losses per token; the perplexity relative 1e-3 plus the printed
precision). 'Without the flag the output is unchanged' is checked with machine-independent comparisons only (two runs against each other, the
first epoch by hand, the parameter count of a plain GPT); no printed digit or sampled character of a training run is compared with a stored
value."""

import math

import pytest

import f11common as common

FLAG  = ('--tie-weights',)
MOE   = dict(common.SMALL, **common.MOE_OPTS)
E, K  = common.MOE_OPTS['experts'], common.MOE_OPTS['expert_top_k']


def check_ok(res):
    assert res.returncode == 0, res.tail()


def vocabulary(opts):
    o = common.merged(opts)
    return len(set(common.read_text(o['text'], o['chars'])))


def formula_count(opts, tie, experts = None):
    """ the number of weights from the sizes alone (closed formula of f11common.expected_count) """
    o = common.merged(opts)
    return common.expected_count(vocabulary(opts), o['length'], o['embedding'], o['layers'], o['heads'], None, experts, tie = tie)


def counts_expected(opts):
    o      = common.merged(opts)
    text   = common.read_text(o['text'], o['chars'])
    n_tokens = len(text)
    n_valid = int(n_tokens * o['validation'])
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
def test_ac12_the_example_with_tie_weights_runs_in_every_configuration_and_prints_the_three_kinds_of_line(backend_name, mode):
    """AC-12 / section 5: with small options and --tie-weights the example exits 0 on numpy and torch in manual and auto mode; one run line
    whose parameters= equals the count the test computes from the sizes (the untied count less vocab * embedding + vocab), one epoch line
    per epoch (2) in the FEAT-008 format and a generated block of len(prompt) + 50 characters starting with the prompt."""
    common.need(backend_name)
    res = common.run_example(common.SMALL, backend_name, mode, extra = FLAG)
    check_ok(res)
    counts, lines = check_output(res, common.SMALL, 2, formula_count(common.SMALL, True))
    for _, _, tl, vl, vp in lines:
        assert tl > 0 and vl > 0 and vp > 1


def test_ac12_the_parameters_in_the_run_line_are_the_untied_count_less_the_output_matrix():
    """AC-12 / section 4: parameters= with --tie-weights is smaller than without by exactly vocab * embedding + vocab, worked out here from
    the sizes, and the other numbers of the run line are those of the run without the flag; the count equals that of GPT(..., tie_weights =
    True) built by this test."""
    plain = common.run_example(common.SMALL)
    tied  = common.run_example(common.SMALL, extra = FLAG)
    check_ok(plain)
    check_ok(tied)
    a, b = common.parse_run_line(plain.out), common.parse_run_line(tied.out)
    vocab, dim = a['vocab'], common.SMALL['embedding']
    assert a['parameters'] - b['parameters'] == vocab * dim + vocab
    assert (a['chars'], a['vocab'], a['train_windows'], a['valid_windows']) == (b['chars'], b['vocab'], b['train_windows'], b['valid_windows'])
    _, _, count, _ = common.first_epoch_by_hand(dict(common.SMALL, epochs = 1), tie_weights = True)
    assert b['parameters'] == count


def test_ac12_the_first_epoch_line_equals_the_same_steps_done_with_the_public_api_with_tie_weights():
    """AC-12: the three numbers of the first epoch line of --tie-weights equal those obtained here from the same seed and steps (GPT(...,
    tie_weights = True), compile with adam, fit one epoch with validation data) on numpy within 1e-3 (the perplexity: relative 1e-3 plus the
    printed precision)."""
    res = common.run_example(common.SMALL, extra = FLAG)
    check_ok(res)
    printed = common.parse_epoch_lines(res.out)[0]
    train_pt, valid_pt, count, _ = common.first_epoch_by_hand(common.SMALL, tie_weights = True)
    assert abs(printed[2] - train_pt) <= 1e-3, (printed, train_pt)
    assert abs(printed[3] - valid_pt) <= 1e-3, (printed, valid_pt)
    assert abs(printed[4] - math.exp(valid_pt)) <= 0.0051 + 1e-3 * math.exp(valid_pt), (printed, valid_pt)
    assert common.parse_run_line(res.out)['parameters'] == count


def test_ac12_the_first_epoch_with_the_flag_differs_from_the_run_without():
    """AC-12 (control): the first epoch line with --tie-weights is not that without it (the flag reaches the model)."""
    a = common.epoch_line_strings(common.run_example(common.SMALL, extra = FLAG).out)
    b = common.epoch_line_strings(common.run_example(common.SMALL).out)
    assert a and b and a[0] != b[0]


def test_ac12_without_the_flag_the_first_epoch_line_equals_the_untied_run_of_the_test():
    """AC-12: without --tie-weights the numbers of the first epoch line equal what the same steps give here with a GPT built without the new
    argument (within the tolerances of FEAT-008 AC-05), and the parameters= of the run line equals that count."""
    plain = common.run_example(common.SMALL)
    check_ok(plain)
    printed = common.parse_epoch_lines(plain.out)[0]
    train_pt, valid_pt, count, _ = common.first_epoch_by_hand(common.SMALL)
    assert abs(printed[2] - train_pt) <= 1e-3 and abs(printed[3] - valid_pt) <= 1e-3, (printed, train_pt, valid_pt)
    assert common.parse_run_line(plain.out)['parameters'] == count


def test_ac12_without_the_flag_the_run_line_holds_the_counts_of_a_plain_gpt():
    """AC-12 / section 5: the run line of a run without the flag holds the counts worked out here (chars, vocab, windows) and parameters= equal
    to the closed formula for the untied model and to the count of a plain GPT (no tie_weights argument) built by this test."""
    res = common.run_example(common.SMALL)
    check_ok(res)
    check_output(res, common.SMALL, 2, formula_count(common.SMALL, False))
    _, _, count, _ = common.first_epoch_by_hand(dict(common.SMALL, epochs = 1))
    assert common.parse_run_line(res.out)['parameters'] == count


def test_ac12_two_runs_without_the_flag_print_the_same_lines_and_two_with_it_print_the_same_lines():
    """AC-12 (machine-independent form of 'the output is unchanged'): two fresh runs with the same other options and seed print an identical
    run line, identical epoch lines and an identical generated block, without the flag and with it (numpy)."""
    for extra in ((), FLAG):
        a = common.run_example(common.SMALL, fresh = True, extra = extra)
        b = common.run_example(common.SMALL, fresh = True, extra = extra)
        check_ok(a)
        check_ok(b)
        assert common.run_line_string(a.out) == common.run_line_string(b.out)
        assert common.epoch_line_strings(a.out) == common.epoch_line_strings(b.out) and len(common.epoch_line_strings(a.out)) == 2
        assert common.parse_block(a.out) == common.parse_block(b.out) and common.parse_block(a.out) is not None


def test_ac12_the_flag_combines_with_the_experts_options():
    """AC-12 / section 5: --tie-weights with --experts 3 --expert-top-k 2 exits 0 and prints the three kinds of line; parameters= equals the
    closed formula for a tied model with 3 experts, and the first epoch equals the same steps done here with GPT(..., num_experts = 3,
    expert_top_k = 2, tie_weights = True) within 1e-3."""
    res = common.run_example(MOE, extra = FLAG)
    check_ok(res)
    counts, lines = check_output(res, MOE, 2, formula_count(MOE, True, experts = E))
    printed = lines[0]
    train_pt, valid_pt, count, _ = common.first_epoch_by_hand(MOE, tie_weights = True, experts = E, expert_top_k = K)
    assert abs(printed[2] - train_pt) <= 1e-3 and abs(printed[3] - valid_pt) <= 1e-3, (printed, train_pt, valid_pt)
    assert counts['parameters'] == count


def test_ac12_the_flag_can_stand_anywhere_among_the_options():
    """AC-12: --tie-weights placed before and after the other options gives the same lines (same run line, same epoch lines)."""
    last  = common.run_example(common.SMALL, extra = FLAG)
    first = common.run_raw(list(FLAG) + common.to_args(common.SMALL))
    check_ok(last)
    check_ok(first)
    assert common.run_line_string(first.out) == common.run_line_string(last.out)
    assert common.epoch_line_strings(first.out) == common.epoch_line_strings(last.out)


def test_ac12_the_help_lists_the_flag():
    """AC-12 / section 4: --help prints --tie-weights and still lists the earlier options."""
    res = common.run_raw(['--help'])
    assert res.returncode == 0, res.tail()
    for option in ('--tie-weights', '--experts', '--expert-top-k', '--seed'):
        assert option in res.out, option


@pytest.mark.parametrize('misuse', [['--tie-weights', '1'], ['--tie-weights=yes'], ['--tie-weights', 'True']], ids = ['value', 'equals', 'word'])
def test_ac12_a_value_for_the_flag_is_an_argparse_error(misuse):
    """AC-12 / section 9: --tie-weights takes no value: a value given to it (or a stray word after it) makes argparse stop with its own error
    (exit status 2, a message on stderr that names the argument) and nothing of the run is printed. Control: the flag alone is accepted."""
    check_ok(common.run_example(common.SMALL, extra = FLAG))
    res = common.run_raw(common.to_args(common.SMALL) + misuse)
    assert res.returncode == 2, res.tail()
    assert 'error' in res.err and ('tie-weights' in res.err or 'unrecognized' in res.err), res.err
    assert 'shakespeare gpt:' not in res.out and '--- generated ---' not in res.out
