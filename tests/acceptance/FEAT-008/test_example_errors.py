# -*- coding: utf-8 -*-
"""FEAT-008 AC-08: the failure paths of section 9 for the example. Each case: non-zero exit status, a one-line message on standard error
(no traceback), and no epoch line. Interpretation: 'one-line' is read as exactly one non-blank line on stderr; an unknown option is
rejected by the option parser (non-zero exit, a message), which prints more than one line."""

import os

import pytest

import f8common as common

BASE = dict(common.SMALL, epochs = 1, generate = 10)


def fails(opts, extra = (), one_line = True):
    # control: the example exists and the same options without the defect run (otherwise a missing file would look like a handled error)
    assert os.path.isfile(common.EXAMPLE), 'the example does not exist'
    control = common.run_example(BASE)
    assert control.returncode == 0, control.tail()
    res = common.run_example(opts, extra = extra)
    assert "can't open file" not in res.err, res.tail()
    assert res.returncode != 0, res.tail()
    assert not common.EPOCH_RE.search(res.out) and 'epoch 1/' not in res.out, res.tail()
    assert 'Traceback' not in res.err, res.tail()
    lines = [l for l in res.err.splitlines() if l.strip()]
    assert lines, 'no message on standard error\n' + res.tail()
    if one_line:
        assert len(lines) == 1, res.tail()
    return res


def test_ac08_missing_text_file():
    """AC-08 / section 9: a text file that does not exist ends the run before training."""
    fails(dict(BASE, text = 'no_such_file.txt'))


@pytest.mark.parametrize('name', ['../datasets/text/tinyshakespeare_short.txt', 'sub/tinyshakespeare_short.txt', '/etc/hostname'])
def test_ac08_text_name_with_a_path_separator_is_rejected(name):
    """AC-08 / section 12: --text is a file name; a name containing a path separator is rejected."""
    fails(dict(BASE, text = name))


@pytest.mark.parametrize('opts', [dict(chars = 20, length = 64),                          # no window at all
                                  dict(chars = 70, length = 64, validation = 0.9),         # training text shorter than a window
                                  dict(chars = 300, length = 64, validation = 0.1)],       # 30 validation tokens: no validation window
                         ids = ['no-window', 'no-training-window', 'no-validation-window'])
def test_ac08_text_too_short_for_one_training_and_one_validation_window(opts):
    """AC-08 / section 9: a text too short for one training window and one validation window ends the run before training."""
    fails(dict(BASE, **opts))


def test_ac08_prompt_character_outside_the_vocabulary_is_named():
    """AC-08 / section 5: --prompt @ when @ is not in the text: non-zero exit, a message naming the character, no epoch line."""
    assert '@' not in common.read_text(common.SHORT_TEXT, BASE['chars'])
    res = fails(dict(BASE, prompt = '@'))
    assert '@' in res.err


def test_ac08_empty_prompt_with_generate_above_zero():
    """AC-08 / section 9: an empty prompt when --generate is above 0 ends the run before training."""
    fails(dict(BASE, prompt = ''))


def test_ac08_empty_prompt_is_fine_when_nothing_is_generated():
    """AC-08 (interpretation): section 9 names the empty prompt only for --generate above 0, so with --generate 0 the run succeeds and prints no block."""
    res = common.run_example(dict(BASE, prompt = '', generate = 0))
    assert res.returncode == 0, res.tail()
    assert common.parse_block(res.out) is None and common.parse_epoch_lines(res.out)


def test_ac08_heads_not_dividing_embedding_shows_the_message_of_gpt():
    """AC-08 / section 9: model sizes that GPT rejects: --heads 3 with --embedding 16 shows GPT's ValueError message (num_heads (3) must divide embedding_dim (16))."""
    res = fails(dict(BASE, heads = 3, embedding = 16))
    assert 'num_heads (3) must divide embedding_dim (16)' in res.err


def test_ac08_zero_layers_shows_the_message_of_gpt():
    """AC-08 / section 9: --layers 0 is rejected by GPT; its message (num_layers must be an integer of at least 1) is shown."""
    res = fails(dict(BASE, layers = 0))
    assert 'num_layers' in res.err and 'at least 1' in res.err


def test_ac08_unknown_option_is_rejected_by_the_option_parser():
    """AC-08 / section 9: an unknown option gives a non-zero exit, a message on standard error and no epoch line."""
    res = fails(BASE, extra = ['--no-such-option', '1'], one_line = False)
    assert 'no-such-option' in res.err
