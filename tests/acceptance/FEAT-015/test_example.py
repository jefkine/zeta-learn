# -*- coding: utf-8 -*-
"""FEAT-015 AC-09: the example examples/text/seq2seq/seq2seq_transformer.py, run as a subprocess from its own directory (MPLBACKEND=Agg, 4
threads, PYTHONPATH the repository root, so that it imports the ztlearn of the tree under test) with small options.

What is required of the output (the rest of its format is the implementer's):
  * a run line: a line that is not an epoch line, contains the task name and an integer that is the parameter count (it grows when --layers
    or --embedding grows: the test compares two runs);
  * per epoch a line starting `epoch i/n:` containing `train loss/token`, `valid loss/token` and `valid exact match`, each followed by a number
    (the losses above 0, the exact match between 0 and 1 and a multiple of 1/(held-out count) to the printed precision: 10% of the samples are
    held out);
  * with --show N exactly N lines containing `->`, each `source -> output (target)`: the digits of the source and of the parenthesised
    target are checked against the task (sort: ascending digits; reverse: reversed; add: the sum of the two numbers with one more digit, leading
    zeros kept), and the output has as many digits as the target;
  * invalid option values end in a message with `error:` on standard error, no traceback, no epoch line and a non-zero exit; for the values
    that the example checks itself (not by an option type or choice) the message is the only non-blank line on standard error."""

import ast
import os
import re

import pytest

import f15common as common

THREAD_ENV = {'OMP_NUM_THREADS': '4', 'OPENBLAS_NUM_THREADS': '4'}
OPTIONS    = ['--task', '--digits', '--samples', '--embedding', '--layers', '--heads', '--epochs', '--batch-size', '--lr', '--positional', '--show', '--seed']

SMALL = {'--samples': 200, '--embedding': 16, '--layers': 1, '--heads': 2, '--epochs': 2, '--batch-size': 32, '--show': 4, '--seed': 1}
HELD_OUT = 20      # 10% of 200 samples


class Result:
    def __init__(self, proc):
        self.returncode, self.out, self.err = proc.returncode, proc.stdout, proc.stderr

    def tail(self):
        return 'exit {}\nSTDOUT:\n{}\nSTDERR:\n{}'.format(self.returncode, self.out[-2500:], self.err[-2500:])


_CACHE = {}


def run_example(args, backend = 'numpy', mode = 'manual', fresh = False):
    key = (tuple(args), backend, mode)
    if key not in _CACHE or fresh:
        extra = dict(THREAD_ENV)
        if backend != 'numpy':
            extra['ZTLEARN_BACKEND'] = backend
        if mode != 'manual':
            extra['ZTLEARN_DIFF'] = mode
        proc = common.run([common.sys.executable, common.EXAMPLE] + list(args), timeout = 900, extra_env = extra, cwd = common.EXAMPLE_DIR)
        _CACHE[key] = Result(proc)
    return _CACHE[key]


def args_of(task = None, digits = None, **overrides):
    opts = dict(SMALL)
    opts.update({'--' + k.replace('_', '-'): v for k, v in overrides.items()})
    out = []
    if task is not None:
        out += ['--task', task]
    if digits is not None:
        out += ['--digits', str(digits)]
    for k, v in opts.items():
        if v is not None:
            out += [k, str(v)]
    return out


def need(backend_name):
    if backend_name == 'torch':
        pytest.importorskip('torch')


NUM = r'(-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)'
EPOCH_START = re.compile(r'^epoch (\d+)/(\d+):')


def epoch_lines(out):
    return [l for l in out.splitlines() if EPOCH_START.match(l)]


def fields(line):
    """ (train loss/token, valid loss/token, valid exact match) as floats, and the printed number of decimals of the exact match """
    vals = []
    for name in ('train loss/token', 'valid loss/token', 'valid exact match'):
        m = re.search(re.escape(name) + r'\s*[:=]?\s*' + NUM, line)
        assert m, '{!r} followed by a number is not in: {}'.format(name, line)
        vals.append(m.group(1))
    decimals = len(vals[2].split('.')[1]) if '.' in vals[2] else 0
    return [float(v) for v in vals], decimals


def run_line(out):
    others = [l for l in out.splitlines() if l.strip() and not EPOCH_START.match(l) and '->' not in l]
    assert others, 'no run line in the output:\n' + out[-800:]
    return others[0]


def show_lines(out):
    return [l for l in out.splitlines() if '->' in l]


def check_ok(res):
    assert res.returncode == 0, res.tail()
    assert 'Traceback' not in res.err, res.tail()


def digits_of(text):
    return re.findall(r'\d', text)


def parse_show(line):
    m = re.match(r'^(.*?)->(.*)$', line)
    assert m, line
    left, right = m.group(1), m.group(2)
    p = re.search(r'\(([^()]*)\)\s*$', right)
    assert p, 'no (target) at the end of: ' + line
    return ''.join(digits_of(left)), ''.join(digits_of(right[:p.start()])), ''.join(digits_of(p.group(1)))


def correct_target(task, source, digits):
    if task == 'sort':
        return ''.join(sorted(source))
    if task == 'reverse':
        return source[::-1]
    a, b = source[:digits], source[digits:]
    return str(int(a) + int(b)).zfill(digits + 1)


TASKS = [('sort', 5), ('reverse', 4), ('add', 2)]


# ------------------------------------------------------------------ runs

@pytest.mark.parametrize('backend_name, mode', common.CONFIGS, ids = common.CONFIG_IDS)
def test_ac09_the_example_runs_in_every_configuration_and_prints_the_three_kinds_of_line(backend_name, mode):
    """AC-09: with small options (--task sort --digits 5, 200 samples, 2 epochs, --show 4) the example exits 0 on numpy and torch in manual and
    auto mode, prints a run line with the task name and a parameter count, one line `epoch i/n:` per epoch (i from 1, n = 2) with the three
    fields, and four `source -> output (target)` lines."""
    need(backend_name)
    res = run_example(args_of('sort', 5), backend_name, mode)
    check_ok(res)
    line = run_line(res.out)
    assert 'sort' in line and [int(v) for v in re.findall(r'\d+', line) if int(v) >= 1000], line
    lines = epoch_lines(res.out)
    assert [EPOCH_START.match(l).groups() for l in lines] == [('1', '2'), ('2', '2')], lines
    for l in lines:
        (train, valid, exact), _ = fields(l)
        assert train > 0 and valid > 0 and 0.0 <= exact <= 1.0, l
    assert len(show_lines(res.out)) == 4, res.out[-600:]


@pytest.mark.parametrize('task, digits', TASKS)
def test_ac09_each_task_runs_and_the_show_lines_follow_the_task(task, digits):
    """AC-09 / section 4: each of --task sort, reverse and add exits 0; the --show lines have the digits of the source and of the (target) of
    the task (sort: the digits in ascending order; reverse: reversed; add with --digits d: source a followed by b, d digits each, target
    the sum with d + 1 digits, leading zeros kept), and the output has as many digits as the target."""
    res = run_example(args_of(task, digits, show = 5))
    check_ok(res)
    assert task in run_line(res.out)
    shown = show_lines(res.out)
    assert len(shown) == 5, res.out[-600:]
    for line in shown:
        source, output, target = parse_show(line)
        assert len(source) == (2 * digits if task == 'add' else digits), line
        assert target == correct_target(task, source, digits), line
        assert len(output) == len(target), line


def test_ac09_the_defaults_are_the_sort_task_with_six_digits():
    """AC-09 / section 4: without --task the task is sort (the run line names it) and without --digits the source has 6 digits (the --show
    lines)."""
    res = run_example(['--samples', '100', '--embedding', '16', '--layers', '1', '--heads', '2', '--epochs', '1', '--batch-size', '32', '--show', '3'])
    check_ok(res)
    assert 'sort' in run_line(res.out)
    for line in show_lines(res.out):
        source, _, target = parse_show(line)
        assert len(source) == 6 and target == ''.join(sorted(source)), line


def test_ac09_the_exact_match_is_a_fraction_of_the_held_out_sources():
    """AC-09 / section 4: 90% of the samples train and 10% are held out: with 200 samples the printed valid exact match is k / 20 for a whole k
    (to the printed precision), in every epoch line."""
    res = run_example(args_of('reverse', 3, epochs = 3))
    check_ok(res)
    lines = epoch_lines(res.out)
    assert len(lines) == 3
    for l in lines:
        (_, _, exact), decimals = fields(l)
        slack = 0.5 * 10 ** (-decimals) * HELD_OUT + 1e-9
        assert abs(exact * HELD_OUT - round(exact * HELD_OUT)) <= slack, (l, exact)


def test_ac09_the_parameter_count_of_the_run_line_grows_with_layers_and_embedding():
    """AC-09: the run line's largest integer (the parameter count) is larger with --layers 2 than with --layers 1 and larger with
    --embedding 32 than with --embedding 16, the other options equal."""
    def count(**kw):
        res = run_example(args_of('sort', 4, epochs = 1, show = 0, **kw))
        check_ok(res)
        return max(int(v) for v in re.findall(r'\d+', run_line(res.out)))
    base = count()
    assert count(layers = 2) > base and count(embedding = 32) > base


def test_ac09_show_zero_prints_no_example_line_and_the_other_lines_stay():
    """AC-09: --show 0 exits 0, prints the run line and the epoch lines and no line with `->`."""
    res = run_example(args_of('sort', 4, epochs = 1, show = 0))
    check_ok(res)
    assert run_line(res.out) and len(epoch_lines(res.out)) == 1 and not show_lines(res.out)


def test_ac09_the_sinusoidal_positional_option_runs():
    """AC-09: --positional sinusoidal and --positional learned both run (exit 0, the epoch lines)."""
    for positional in ('sinusoidal', 'learned'):
        res = run_example(args_of('reverse', 3, epochs = 1, positional = positional, show = 2))
        check_ok(res)
        assert len(epoch_lines(res.out)) == 1 and len(show_lines(res.out)) == 2


def test_ac09_help_lists_the_options_and_says_that_add_needs_more_epochs():
    """AC-09 / section 4: --help exits 0 and lists --task, --digits, --samples, --embedding, --layers, --heads, --epochs, --batch-size, --lr,
    --positional, --show and --seed; the text of --task names sort, reverse and add and says that add needs many more epochs."""
    res = run_example(['--help'])
    assert res.returncode == 0, res.tail()
    for option in OPTIONS:
        assert option in res.out, option
    text = re.sub(r'\s+', ' ', res.out)
    segment = text[text.rfind('--task') + len('--task'):]       # the last mention is the entry of the options list, after the usage line
    cut = re.search(r' -(?:-[a-z]|[a-z],)', segment)
    task_help = (segment[:cut.start()] if cut else segment).lower()
    for word in ('sort', 'reverse', 'add', 'epoch', 'more'):
        assert word in task_help, (word, task_help)


# ------------------------------------------------------------------ errors

SEMANTIC = [('digits-zero', ['--digits', '0']), ('layers-zero', ['--layers', '0']), ('heads-zero', ['--heads', '0']),
            ('batch-size-zero', ['--batch-size', '0']), ('embedding-heads', ['--embedding', '15', '--heads', '4']),
            ('lr-negative', ['--lr', '-0.5']), ('lr-zero', ['--lr', '0']), ('show-negative', ['--show', '-1']), ('samples-zero', ['--samples', '0']),
            ('samples-too-few', ['--samples', '3'])]
BY_PARSER = [('task', ['--task', 'divide']), ('positional', ['--positional', 'rotary']), ('digits-text', ['--digits', 'many']), ('lr-text', ['--lr', 'fast'])]


def failing(extra, one_line):
    control = run_example(args_of('sort', 4, epochs = 1, show = 0))
    assert control.returncode == 0, control.tail()
    opts = args_of('sort', 4, epochs = 1, show = 0)
    # the extra options replace the ones of the control
    for i in range(0, len(extra), 2):
        while extra[i] in opts:
            j = opts.index(extra[i])
            del opts[j:j + 2]
    res = run_example(opts + extra)
    assert "can't open file" not in res.err, res.tail()
    assert res.returncode != 0, res.tail()
    assert not epoch_lines(res.out), res.tail()
    assert 'Traceback' not in res.err, res.tail()
    lines = [l for l in res.err.splitlines() if l.strip()]
    assert any('error:' in l for l in lines), res.tail()
    if one_line:
        assert len(lines) == 1, res.tail()
    return res


@pytest.mark.parametrize('label, extra', SEMANTIC, ids = [l for l, _ in SEMANTIC])
def test_ac09_invalid_option_values_end_with_a_one_line_error_and_a_non_zero_exit(label, extra):
    """AC-09 / section 4: --digits 0, --layers 0, --heads 0, --batch-size 0, --embedding 15 with --heads 4, --lr -0.5, --lr 0, --show -1,
    --samples 0 and --samples 3 end with a non-zero exit, exactly one non-blank line on standard error, containing `error:`, no traceback
    and no epoch line (the control run with the same options without the defect exits 0)."""
    failing(extra, one_line = True)


@pytest.mark.parametrize('label, extra', BY_PARSER, ids = [l for l, _ in BY_PARSER])
def test_ac09_values_the_option_parser_refuses_give_an_error_message_and_a_non_zero_exit(label, extra):
    """AC-09 / section 4: --task divide, --positional rotary, --digits many and --lr fast end with a non-zero exit and an `error:` message on
    standard error (the usage text of the option parser may precede it), no traceback and no epoch line."""
    failing(extra, one_line = False)


def test_ac09_an_unknown_option_is_refused():
    """AC-09: an unknown option gives a non-zero exit, a message on standard error naming it and no epoch line."""
    res = run_example(args_of('sort', 4, epochs = 1, show = 0) + ['--no-such-option', '1'])
    assert res.returncode != 0 and 'no-such-option' in res.err and not epoch_lines(res.out) and 'Traceback' not in res.err


# ------------------------------------------------------------------ files and imports

def snapshot(*dirs):
    out = {}
    for d in dirs:
        for base, subdirs, names in os.walk(d):
            subdirs[:] = [s for s in subdirs if s not in ('__pycache__', '.git', '.venv', '.pytest_cache', 'node_modules', '_build')]
            for n in names:
                p = os.path.join(base, n)
                st = os.stat(p)
                out[p] = (st.st_size, st.st_mtime_ns)
    return out


def test_ac09_the_example_writes_no_file():
    """AC-09 / section 4: a run leaves the example directory, the library's datasets directory, the examples directory and the files of the
    repository root as they were (names, sizes, modification times; __pycache__ left out), and reports no download."""
    watch = [common.EXAMPLE_DIR, os.path.join(common.ROOT, 'ztlearn', 'datasets'), os.path.join(common.ROOT, 'examples', 'text')]
    root_files = {n: os.stat(os.path.join(common.ROOT, n)).st_mtime_ns for n in os.listdir(common.ROOT) if os.path.isfile(os.path.join(common.ROOT, n))}
    assert os.path.isfile(common.EXAMPLE), 'the example does not exist'
    before = snapshot(*watch)
    res = run_example(args_of('sort', 4, epochs = 1, show = 1), fresh = True)
    check_ok(res)
    assert snapshot(*watch) == before
    assert root_files == {n: os.stat(os.path.join(common.ROOT, n)).st_mtime_ns for n in root_files}
    assert 'ownload' not in res.out + res.err


def test_ac09_the_example_imports_no_torch_and_does_not_ask_about_the_backend():
    """AC-09 / section 4 (static): the example file exists, parses, imports no torch (the backend is chosen by the environment), does not call
    get_backend, set_backend, get_differentiation or set_differentiation and does not read ZTLEARN_BACKEND or ZTLEARN_DIFF; if it imports numpy it
    is as a module (no star import). That numpy is used only for making the data is a reading criterion (MANUAL.md, V-02)."""
    assert os.path.isfile(common.EXAMPLE), 'the example does not exist'
    text = common.read(common.EXAMPLE)
    tree = ast.parse(text)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            assert not any(a.name.split('.')[0] == 'torch' for a in node.names)
        if isinstance(node, ast.ImportFrom) and node.level == 0:
            assert (node.module or '').split('.')[0] != 'torch'
            assert not (node.module or '').startswith('numpy') or all(a.name != '*' for a in node.names)
    for word in ('get_backend', 'set_backend', 'get_differentiation', 'set_differentiation', 'ZTLEARN_BACKEND', 'ZTLEARN_DIFF', 'autodiff'):
        assert word not in text, word


def test_ac09_the_example_uses_the_new_api():
    """AC-09 / FR-05 (static): the example builds a Transformer, prepares its data with seq2seq_pairs and measures exact match with translate."""
    text = common.read(common.EXAMPLE)
    for name in ('Transformer', 'seq2seq_pairs', 'translate'):
        assert common.whole_word(name).search(text), name
