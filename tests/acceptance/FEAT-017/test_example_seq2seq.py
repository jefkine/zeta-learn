# -*- coding: utf-8 -*-
"""FEAT-017 AC-06 (FR-01, FR-04): the seq2seq example, run as a subprocess from its own directory (MPLBACKEND=Agg, 4 threads, PYTHONPATH the
repository root), with tiny sizes.

 * --help shows the defaults 0.0003 (--lr) and 32 (--batch-size) in the help text of the two options, and the defaults of the options, read from the
   file with ast, are 0.0003 and 32 while every other default is the one of ca25cee (defaults_ca25cee.json);
 * a tiny run prints only: the run line (first line), one `epoch i/n:` line per epoch and one `->` line per --show: no line containing START:,
   FINISH:, TIMER: or Computing, no empty line, no carriage return; on numpy and torch, manual and auto;
 * the option list and the error exits are those of FEAT-015 (the twelve options; one `error:` line and a non-zero exit for the values the example
   checks itself, no traceback)."""

import ast
import functools
import re

import pytest

import f17common as common

OPTIONS = ['--task', '--digits', '--samples', '--embedding', '--layers', '--heads', '--epochs', '--batch-size', '--lr', '--positional', '--show', '--seed']
SMALL   = ['--samples', '200', '--embedding', '16', '--layers', '1', '--heads', '2', '--epochs', '2', '--batch-size', '32', '--show', '4', '--seed', '1']
OLD     = common.stored('defaults_ca25cee.json')['examples/text/seq2seq/seq2seq_transformer.py']


class Result:
    def __init__(self, proc):
        self.returncode, self.out, self.err = common.text_of(proc)

    def tail(self):
        return 'exit {}\nSTDOUT:\n{!r}\nSTDERR:\n{}'.format(self.returncode, self.out[-2500:], self.err[-2500:])


@functools.lru_cache(maxsize = None)
def run_example(args, backend = 'numpy', mode = 'manual'):
    return Result(common.run([common.sys.executable, common.SEQ2SEQ] + list(args), timeout = 900, extra_env = common.config_env(backend, mode),
                             cwd = common.SEQ2SEQ_DIR))


def defaults_in_file():
    out = {}
    for node in ast.walk(ast.parse(common.read('examples/text/seq2seq/seq2seq_transformer.py'))):
        if isinstance(node, ast.Call) and getattr(node.func, 'attr', '') == 'add_argument' and node.args:
            out[ast.literal_eval(node.args[0])] = [ast.literal_eval(k.value) for k in node.keywords if k.arg == 'default']
    return out


def test_ac06_the_defaults_in_the_file_are_the_new_lr_and_batch_size_and_the_others_are_unchanged():
    """AC-06 / FR-01: --lr has default 0.0003 and --batch-size 32 (the numbers, read with ast); every other option keeps the default of ca25cee (same set of options)."""
    got = defaults_in_file()
    assert got['--lr'] == [0.0003] and got['--batch-size'] == [32], got
    assert sorted(o for o in got if o not in ('--help', '--min-digits')) == sorted(OLD)   # --min-digits: added by a later task (FEAT-016), approved at its Gate A
    for option, default in OLD.items():
        if option not in ('--lr', '--batch-size'):
            assert [repr(v) for v in got[option]] == [default], (option, got[option], default)


def option_help(text, option):
    flat    = re.sub(r'\s+', ' ', text)
    segment = flat[flat.rfind(option) + len(option):]       # the last mention is the entry of the options list, after the usage line
    cut     = re.search(r' -(?:-[a-z]|[a-z],)', segment)
    return segment[:cut.start()] if cut else segment


def test_ac06_help_shows_the_new_defaults_and_lists_the_options():
    """AC-06: --help exits 0, lists the twelve options and the help text of --lr contains 0.0003 and that of --batch-size contains 32 (as a number, not as part of another number)."""
    res = run_example(('--help',))
    assert res.returncode == 0, res.tail()
    for option in OPTIONS:
        assert option in res.out, option
    assert re.search(r'(?<![\d.])0\.0003(?![\d])', option_help(res.out, '--lr')), option_help(res.out, '--lr')
    assert re.search(r'(?<![\d.])32(?![\d.])', option_help(res.out, '--batch-size')), option_help(res.out, '--batch-size')


def test_ac06_the_line_checker_rejects_noise():
    """AC-06 (control of the checker): a clean sample passes; a START line, a blank line, a progress bar and a carriage return are each reported."""
    clean = 'seq2seq transformer: task=sort parameters=1234\nepoch 1/1: train loss/token 1.0000 | valid loss/token 1.0000 | valid exact match 0.0000\n1 -> 1 (1)\n'
    assert quiet_problems(clean, 1, 1) == []
    for label, text in {'start': '\nSTART: x\n' + clean, 'blank': clean.replace('\nepoch', '\n\nepoch'), 'bar': clean + 'Computing: [###] 100%\n',
                        'cr': clean.replace('1/1:', '1/1:\r')}.items():
        assert quiet_problems(text, 1, 1), label


def quiet_problems(out, epochs, show):
    """ what is wrong with the standard output of a tiny run: a list of messages (empty when only the run line, the epoch lines and the --show lines are printed) """
    problems = []
    if '\r' in out:
        problems.append('carriage return')
    lines = out.split('\n')
    if lines and lines[-1] == '':
        lines = lines[:-1]
    for i, line in enumerate(lines):
        if line.strip() == '':
            problems.append('empty line {}'.format(i + 1))
        for word in common.NOISE:
            if word in line:
                problems.append('{} in line {}'.format(word, i + 1))
    if not lines or common.SEQ2SEQ_EPOCH.match(lines[0]) or '->' in lines[0]:
        problems.append('the first line is not a run line')
    epoch = [l for l in lines if common.SEQ2SEQ_EPOCH.match(l)]
    shown = [l for l in lines if '->' in l]
    if len(epoch) != epochs:
        problems.append('{} epoch lines, expected {}'.format(len(epoch), epochs))
    if len(shown) != show:
        problems.append('{} show lines, expected {}'.format(len(shown), show))
    if len(lines) != 1 + epochs + show:
        problems.append('{} lines, expected {}'.format(len(lines), 1 + epochs + show))
    return problems


@pytest.mark.parametrize('backend, mode', common.CONFIGS, ids = common.CONFIG_IDS)
def test_ac06_a_tiny_run_prints_only_the_run_line_the_epoch_lines_and_the_show_lines(backend, mode):
    """AC-06: with 200 samples, 2 epochs and --show 4 the run exits 0 and the standard output is the run line (naming the task sort), two `epoch i/2:` lines and four `->` lines: no START:, FINISH:, TIMER: or Computing, no empty line, no carriage return."""
    res = run_example(tuple(SMALL), backend, mode)
    assert res.returncode == 0 and 'Traceback' not in res.err, res.tail()
    assert quiet_problems(res.out, 2, 4) == [], res.tail()
    first = res.out.split('\n')[0]
    assert 'sort' in first and [int(v) for v in re.findall(r'\d+', first) if int(v) >= 1000], first
    assert [common.SEQ2SEQ_EPOCH.match(l).group(1, 2) for l in res.out.split('\n') if common.SEQ2SEQ_EPOCH.match(l)] == [('1', '2'), ('2', '2')]


def test_ac06_show_zero_leaves_the_run_line_and_the_epoch_lines_only():
    """AC-06: --show 0 with one epoch prints exactly two lines: the run line and the epoch line."""
    res = run_example(('--samples', '100', '--embedding', '16', '--layers', '1', '--heads', '2', '--epochs', '1', '--batch-size', '32', '--show', '0'))
    assert res.returncode == 0, res.tail()
    assert quiet_problems(res.out, 1, 0) == [], res.tail()


SEMANTIC = [('digits-zero', ['--digits', '0']), ('layers-zero', ['--layers', '0']), ('heads-zero', ['--heads', '0']),
            ('batch-size-zero', ['--batch-size', '0']), ('embedding-heads', ['--embedding', '15', '--heads', '4']),
            ('lr-negative', ['--lr', '-0.5']), ('lr-zero', ['--lr', '0']), ('show-negative', ['--show', '-1']), ('samples-zero', ['--samples', '0']),
            ('samples-too-few', ['--samples', '3'])]
BY_PARSER = [('task', ['--task', 'divide']), ('positional', ['--positional', 'rotary']), ('digits-text', ['--digits', 'many']), ('lr-text', ['--lr', 'fast'])]


@pytest.mark.parametrize('label, extra', SEMANTIC + BY_PARSER, ids = [l for l, _ in SEMANTIC + BY_PARSER])
def test_ac06_the_error_exits_are_those_of_feat_015(label, extra):
    """AC-06: invalid option values end with a non-zero exit, an `error:` message on standard error, no traceback and no epoch line; for the values the example checks itself the message is the only non-blank line on standard error."""
    base = ['--samples', '100', '--embedding', '16', '--layers', '1', '--heads', '2', '--epochs', '1', '--batch-size', '32', '--show', '0']
    opts = list(base)
    for i in range(0, len(extra), 2):
        if extra[i] in opts:
            j = opts.index(extra[i])
            del opts[j:j + 2]
    res = run_example(tuple(opts + extra))
    assert res.returncode != 0 and 'Traceback' not in res.err, res.tail()
    assert not [l for l in res.out.split('\n') if common.SEQ2SEQ_EPOCH.match(l)], res.tail()
    lines = [l for l in res.err.splitlines() if l.strip()]
    assert any('error:' in l for l in lines), res.tail()
    if (label, extra) in SEMANTIC:
        assert len(lines) == 1, res.tail()
