# -*- coding: utf-8 -*-
"""FEAT-010 AC-09 (failure paths of spec section 4): each bad value of --experts / --expert-top-k ends the run before training with a
one-line message and a non-zero exit. Each case: non-zero exit status, exactly one non-blank line on standard error, no traceback, and no
epoch line (nothing else is required of the output). Interpretation: the message names the option (the word 'expert' appears)."""

import os

import pytest

import f10common as common

BASE = dict(common.SMALL, epochs = 1, generate = 10)


def fails(extra_opts):
    # control: the example exists and the same options with valid expert options run (otherwise a missing option would look like a handled error)
    assert os.path.isfile(common.EXAMPLE), 'the example does not exist'
    control = common.run_example(dict(BASE, **common.MOE_OPTS))
    assert control.returncode == 0, control.tail()
    res = common.run_example(dict(BASE, **extra_opts))
    assert "can't open file" not in res.err, res.tail()
    assert res.returncode != 0, res.tail()
    assert not common.EPOCH_RE.search(res.out) and 'epoch 1/' not in res.out, res.tail()
    assert 'Traceback' not in res.err, res.tail()
    lines = [l for l in res.err.splitlines() if l.strip()]
    assert len(lines) == 1, res.tail()
    assert 'expert' in lines[0].lower(), lines[0]
    return res


@pytest.mark.parametrize('opts', [dict(experts = -1), dict(experts = -4, expert_top_k = 0)], ids = ['experts-minus-1', 'experts-minus-4'])
def test_ac09_a_negative_experts_value_is_refused(opts):
    """AC-09 / section 4: --experts -1 (also with --expert-top-k 0) gives a non-zero exit, one non-blank line on standard error naming the
    option, no traceback and no epoch line."""
    fails(opts)


@pytest.mark.parametrize('opts', [dict(experts = 3, expert_top_k = -1), dict(experts = 0, expert_top_k = -2)], ids = ['top-k-minus-1-with-experts', 'top-k-minus-2-without'])
def test_ac09_a_negative_expert_top_k_value_is_refused(opts):
    """AC-09 / section 4: --expert-top-k -1 (with --experts 3, and with --experts 0) gives a non-zero exit, one line on standard error, no
    traceback and no epoch line."""
    fails(opts)


@pytest.mark.parametrize('opts', [dict(experts = 3, expert_top_k = 4), dict(experts = 1, expert_top_k = 2), dict(experts = 2, expert_top_k = 50)],
                         ids = ['4-above-3', '2-above-1', '50-above-2'])
def test_ac09_expert_top_k_above_experts_is_refused(opts):
    """AC-09 / section 4: --expert-top-k above --experts gives a non-zero exit, one line on standard error, no traceback and no epoch line."""
    fails(opts)


@pytest.mark.parametrize('opts', [dict(expert_top_k = 1), dict(experts = 0, expert_top_k = 2)], ids = ['top-k-only', 'experts-zero'])
def test_ac09_expert_top_k_above_zero_with_experts_zero_is_refused(opts):
    """AC-09 / section 4: --expert-top-k above 0 with --experts 0 (given or by default) gives a non-zero exit, one line on standard error,
    no traceback and no epoch line."""
    fails(opts)


def test_ac09_a_non_integer_value_is_rejected_by_the_option_parser():
    """AC-09: --experts two is rejected (the option is an integer): a non-zero exit, a message on standard error, no epoch line."""
    control = common.run_example(dict(BASE, **common.MOE_OPTS))
    assert control.returncode == 0, control.tail()
    res = common.run_example(dict(BASE, experts = 'two'))
    assert res.returncode != 0 and not common.EPOCH_RE.search(res.out)
    assert 'experts' in res.err
