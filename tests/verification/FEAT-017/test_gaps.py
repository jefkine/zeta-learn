# -*- coding: utf-8 -*-
# Verifier gap tests for FEAT-017. Subprocess based so output is captured at the fd level.
import os
import re
import sys
import json
import shutil
import subprocess
import tempfile

import pytest

ROOT   = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..'))
DRIVER = os.path.join(os.path.dirname(__file__), 'driver.py')
PY     = os.path.join(ROOT, '.venv', 'bin', 'python')
BASE   = 'ca25cee447d7c4fefa976bad269d3654e91fc788'

try:
    import torch  # noqa
    HAVE_TORCH = True
except Exception:
    HAVE_TORCH = False

TMP = tempfile.mkdtemp(prefix = 'f17v_')


@pytest.fixture(scope = 'session')
def base_tree():
    d = tempfile.mkdtemp(prefix = 'f17base_')
    p = subprocess.run('git -C {} archive {} ztlearn | tar -x -C {}'.format(ROOT, BASE, d), shell = True, capture_output = True, text = True)
    if p.returncode != 0:
        pytest.fail('git archive refused: ' + p.stderr)
    return d


def run(cfg, root = None, env_extra = None):
    out = os.path.join(TMP, 'o{}.json'.format(abs(hash(json.dumps(cfg, sort_keys = True) + str(root) + str(env_extra)))))
    env = dict(os.environ, MPLBACKEND = 'Agg', OMP_NUM_THREADS = '2', OPENBLAS_NUM_THREADS = '2')
    env.pop('ZTLEARN_BACKEND', None); env.pop('ZTLEARN_DIFF', None)
    env.update(env_extra or {})
    p   = subprocess.run([PY, DRIVER, json.dumps(cfg), out, root or ROOT], capture_output = True, text = True, cwd = TMP, env = env)
    res = json.load(open(out)) if os.path.exists(out) else None
    return p.stdout, p.stderr, p.returncode, res


def norm(s):
    s = re.sub(r'\d{2}:\d{2}:\d{2}', 'T', s)
    s = re.sub(r'(Mon|Tue|Wed|Thu|Fri|Sat|Sun), \d{2} \w{3} \d{4}', 'D', s)
    s = re.sub(r'TIMER: (\w+) [^\n]*', r'TIMER: \1 X', s)
    s = re.sub(r'\d+:\d{2}:\d{2}(\.\d+)?', 'DUR', s)
    return s


CONFIGS = [('numpy', 'manual'), ('numpy', 'auto')] + ([('torch', 'manual'), ('torch', 'auto')] if HAVE_TORCH else [])


def combos():
    for method in ('fit', 'evaluate'):
        for valid in ((False, True) if method == 'fit' else (False,)):
            for shuffle in (False, True):
                for epochs in ((1, 3) if method == 'fit' else (1,)):
                    yield dict(method = method, valid = valid, shuffle = shuffle, epochs = epochs)


def matrix():
    for backend, diff in CONFIGS:
        for c in combos():
            if (backend, diff) == ('numpy', 'manual') or (c['shuffle'] and c['epochs'] == 1) or (c['valid'] and c['epochs'] == 3):
                yield (backend, diff, c)


@pytest.mark.parametrize('backend,diff,c', list(matrix()), ids = lambda v: v if isinstance(v, str) else '{method}-v{valid}-s{shuffle}-e{epochs}'.format(**v))
def test_quiet_equals_logged_sequential(backend, diff, c):
    base = dict(c, backend = backend, diff = diff)
    o, e, rc, quiet = run(dict(base, log = False))
    assert rc == 0 and o == '' and e == '', (o, e)
    o2, e2, rc2, logged = run(dict(base, log = True))
    assert rc2 == 0 and 'START:' in o2
    o3, _, _, omitted = run(base)
    assert norm(o2) == norm(o3)
    for k in ('stats', 'after', 'draw', 'before'):
        assert quiet[k] == logged[k] == omitted[k], k


@pytest.mark.parametrize('kind', ['gpt', 'trans'])
@pytest.mark.parametrize('backend,diff', CONFIGS[:2] + CONFIGS[2:3])
def test_quiet_equals_logged_models(kind, backend, diff):
    base = dict(kind = kind, backend = backend, diff = diff, valid = True, epochs = 2)
    o, e, rc, quiet = run(dict(base, log = False))
    assert rc == 0 and o == '' and e == '', (rc, o, e)
    o2, e2, rc2, logged = run(dict(base, log = True))
    assert rc2 == 0 and 'START:' in o2
    assert quiet['stats'] == logged['stats'] and quiet['after'] == logged['after'] and quiet['draw'] == logged['draw']
    o, e, rc, ev = run(dict(base, method = 'evaluate', log = False))
    assert rc == 0 and o == '' and e == '' and ev['err'] is None


@pytest.mark.parametrize('c', [dict(method = 'fit', valid = True, epochs = 2, shuffle = True), dict(method = 'evaluate', shuffle = False)])
@pytest.mark.parametrize('verbose', [False, True])
def test_positional_log_matches_keyword(c, verbose):
    kw = dict(c, verbose = verbose, log = False)
    if verbose:
        _, _, _, r = run(kw)
        assert r['err'].startswith('ValueError') and 'log' in r['err'] and 'verbose' in r['err']
        return
    o, e, rc, a = run(kw)
    o2, e2, rc2, b = run(dict(kw, positional = True))
    assert o == o2 == '' and e == e2 == '' and a['stats'] == b['stats']


@pytest.mark.parametrize('bad', [None, 0, 1, 0.0, 1.5, 'no', 'False', '', [], [True], {}])
@pytest.mark.parametrize('method', ['fit', 'evaluate'])
@pytest.mark.parametrize('how', ['kw', 'pos'])
def test_invalid_log_leaves_everything_untouched(bad, method, how):
    _, _, _, ref = run(dict(method = 'none'))
    cfg = dict(method = method, log = bad, valid = True, epochs = 2)
    if how == 'pos':
        cfg['positional'] = True
    o, e, rc, r = run(cfg)
    assert o == '' and e == '', (o, e)
    assert r['err'] and r['err'].startswith('ValueError') and 'log' in r['err'], r['err']
    assert r['after'] == r['before'] == ref['before']
    assert r['draw'] == ref['draw']


@pytest.mark.parametrize('method', ['fit', 'evaluate'])
def test_verbose_true_log_false_contradiction_untouched(method):
    _, _, _, ref = run(dict(method = 'none'))
    o, e, rc, r = run(dict(method = method, log = False, verbose = True, valid = True))
    assert o == '' and e == ''
    assert r['err'].startswith('ValueError') and 'verbose' in r['err'] and 'log' in r['err']
    assert r['after'] == ref['before'] and r['draw'] == ref['draw']


@pytest.mark.parametrize('method', ['fit', 'evaluate'])
@pytest.mark.parametrize('log', ['omit', True])
def test_verbose_output_same_as_base(base_tree, method, log):
    cfg = dict(method = method, valid = True, epochs = 2, verbose = True, log = log, shuffle = False)
    o1, e1, rc1, r1 = run(cfg)
    o0, e0, rc0, r0 = run(dict(cfg, log = 'omit'), root = base_tree)
    assert rc1 == rc0 == 0
    assert norm(o1) == norm(o0) and e1 == e0 and 'VALIDATION' in o1
    assert r1['stats'] == r0['stats']


@pytest.mark.parametrize('method', ['fit', 'evaluate'])
@pytest.mark.parametrize('kind', ['seq', 'gpt'])
@pytest.mark.parametrize('log', ['omit', True])
def test_default_output_same_as_base(base_tree, method, kind, log):
    cfg = dict(kind = kind, method = method, valid = True, epochs = 2, log = log, shuffle = False)
    o1, e1, rc1, r1 = run(cfg)
    o0, e0, rc0, r0 = run(dict(cfg, log = 'omit'), root = base_tree)
    assert rc1 == rc0 == 0 and o1 and 'START:' in o1
    assert norm(o1) == norm(o0) and e1 == e0
    assert r1['stats'] == r0['stats'] and r1['after'] == r0['after']


# ---------- in-process: errors inside a quiet fit, LogIfBusy ----------

def small():
    import numpy as np
    from ztlearn import backend as B
    from ztlearn.dl.layers import Dense
    from ztlearn.dl.models import Sequential
    from ztlearn.optimizers import register_opt
    B.seed(1)
    m = Sequential()
    m.add(Dense(3, activation = 'relu', input_shape = (4,)))
    m.add(Dense(2, activation = 'softmax'))
    m.compile(loss = 'categorical_crossentropy', optimizer = register_opt(optimizer_name = 'sgd', lr = 0.01))
    return m, np.random.RandomState(0).rand(8, 4), np.eye(2)[np.arange(8) % 2]


def test_exception_inside_quiet_fit_propagates_and_prints_nothing(capfd):
    m, x, y = small()
    with pytest.raises(Exception):
        m.fit(x, y[:, :1].repeat(5, axis = 1)[:, :5], 4, 2, log = False)   # label width does not match the output
    out, err = capfd.readouterr()
    assert out == '' and err == ''
    with pytest.raises(Exception):
        m.fit(x[:, :3], y, 4, 1, log = False)                              # wrong feature size
    out, err = capfd.readouterr()
    assert out == '' and err == ''


def test_logifbusy_variants(capfd):
    from ztlearn.utils import LogIfBusy

    @LogIfBusy
    def plain(a, b = 2):
        return a + b

    @LogIfBusy
    def withlog(a, log = True, *rest, **kw):
        return (a, log, rest, kw)

    @LogIfBusy
    def varargs(*args, **kwargs):
        return args, kwargs

    @LogIfBusy
    def kwonly(a, *, log = False):
        return a

    @LogIfBusy
    def logdefaultfalse(a, log = False):
        return a

    assert plain(1) == 3 and 'START:' in capfd.readouterr().out
    assert varargs(1, log = False) == ((1,), {'log': False})     # no declared log parameter: logged as today
    assert 'START:' in capfd.readouterr().out
    assert withlog(1, False) == (1, False, (), {}) and capfd.readouterr().out == ''
    assert withlog(1, log = False) == (1, False, (), {}) and capfd.readouterr().out == ''
    assert withlog(1, True, 5, x = 1)[2] == (5,) and 'START:' in capfd.readouterr().out
    assert withlog(1) and 'START:' in capfd.readouterr().out
    assert kwonly(3, log = True) == 3 and 'START:' in capfd.readouterr().out
    assert kwonly(3) == 3 and capfd.readouterr().out == ''
    assert logdefaultfalse(1) == 1 and capfd.readouterr().out == ''
    with pytest.raises(TypeError) as ei:
        plain()
    assert 'a' in str(ei.value)
    assert 'START' in capfd.readouterr().out    # as at ca25cee: the decorator logs, then the call fails
    with pytest.raises(TypeError):
        withlog()                                                 # missing argument: the function's own TypeError
    with pytest.raises(TypeError):
        withlog(1, 2, log = True)                                 # multiple values for log
    capfd.readouterr()


def test_logifbusy_bad_call_message_is_the_functions_own(capfd):
    from ztlearn.utils import LogIfBusy

    def f(a, log = True):
        return a
    try:
        f()
    except TypeError as e:
        plain_msg = str(e)
    try:
        LogIfBusy(f)()
    except TypeError as e:
        wrapped_msg = str(e)
    assert plain_msg == wrapped_msg
    capfd.readouterr()


def test_logifbusy_on_method_is_bound_and_keeps_metadata(capfd):
    from ztlearn.utils import LogIfBusy

    class A:
        @LogIfBusy
        def go(self, x, log = True):
            return x

    a = A()
    assert a.go(1, log = False) == 1 and capfd.readouterr().out == ''
    assert a.go(1) == 1 and 'START:' in capfd.readouterr().out
    assert A.go.__name__ == 'go'


def test_logifbusy_nonbool_log_on_generic_function_raises(capfd):
    # behaviour note: LogIfBusy now rejects a non-bool `log` of ANY wrapped function (before it prints START)
    from ztlearn.utils import LogIfBusy

    @LogIfBusy
    def g(log = None):
        return 'ran'
    with pytest.raises(ValueError):
        g()
    capfd.readouterr()


def test_classical_estimator_fit_still_logs(capfd):
    import numpy as np
    from ztlearn.ml.regression import LinearRegression
    lr = LinearRegression(epochs = 2) if 'epochs' in LinearRegression.__init__.__code__.co_varnames else LinearRegression()
    x = np.random.RandomState(0).rand(10, 2); y = x.sum(1)
    capfd.readouterr()
    lr.fit(x, y)
    out = capfd.readouterr().out
    assert 'START:' in out and 'TIMER:' in out


# ---------- version ----------

def py(code, env_extra = None, cwd = TMP):
    env = dict(os.environ, **(env_extra or {}))
    env.pop('ZTLEARN_BACKEND', None) if not env_extra else None
    env['PYTHONPATH'] = ROOT
    return subprocess.run([PY, '-c', code], capture_output = True, text = True, cwd = cwd, env = env)


def read_version():
    ns = {}
    exec(open(os.path.join(ROOT, 'ztlearn', '__version__.py')).read(), ns)
    return '.'.join(map(str, ns['VERSION']))


@pytest.mark.parametrize('env', [None, {'ZTLEARN_BACKEND': 'torch'}])
@pytest.mark.parametrize('order', [
    'import ztlearn',
    'import ztlearn.__version__; import ztlearn',
    'from ztlearn.__version__ import VERSION, __version__; import ztlearn',
    'import ztlearn; from ztlearn.__version__ import VERSION, __version__',
    'import ztlearn.dl; import ztlearn.backend',
    'from ztlearn import __version__',
    'from ztlearn.dl.models import Sequential; import ztlearn',
])
def test_version_is_str_in_every_import_order(order, env):
    if env and not HAVE_TORCH:
        return
    code = order + '\nimport ztlearn, sys\nassert type(ztlearn.__version__) is str, type(ztlearn.__version__)\n' \
           'from ztlearn.__version__ import VERSION, __version__ as v\nassert v == ztlearn.__version__ == ".".join(map(str, VERSION))\n' \
           'assert sys.modules["ztlearn.__version__"].__name__ == "ztlearn.__version__"\nprint(ztlearn.__version__)'
    p = py(code, env)
    assert p.returncode == 0, p.stderr
    assert p.stdout.strip() == read_version()


def test_numpy_import_does_not_import_torch():
    p = py('import sys, ztlearn\nassert "torch" not in sys.modules\nprint("ok")')
    assert p.returncode == 0, p.stderr


def test_import_as_binds_the_string_now():
    p = py('import ztlearn.__version__ as m\nprint(type(m).__name__)')
    assert p.returncode == 0 and p.stdout.strip() == 'str'


def test_setup_py_version():
    p = subprocess.run([PY, 'setup.py', '--version'], capture_output = True, text = True, cwd = ROOT)
    assert p.returncode == 0 and p.stdout.strip().splitlines()[-1] == read_version(), p.stderr


# ---------- static ----------

def git(*a):
    return subprocess.run(['git', '-C', ROOT] + list(a), capture_output = True, text = True).stdout


DONE   = '6b19be5' # the commit of FEAT-017


def test_only_expected_library_and_example_files_differ_from_base():
    # compared with the commit of FEAT-017, not with the working tree: later tasks change other files on purpose (bounded with the human's approval, 2026-12-19)
    names = set(git('diff', '--name-only', BASE, DONE, '--', 'ztlearn', 'examples').split())
    untracked = set(git('ls-files', '--others', '--exclude-standard', '--', 'ztlearn', 'examples').split())
    assert names == {'ztlearn/__init__.py', 'ztlearn/dl/models/trainer.py', 'ztlearn/utils/time_deco_utils.py',
                     'examples/text/seq2seq/seq2seq_transformer.py', 'examples/text/shakespeare/shakespeare_gpt.py'}, names
    assert untracked == set(), untracked


def test_trainer_diff_touches_only_log_related_lines():
    d = git('diff', '-U0', BASE, '--', 'ztlearn/dl/models/trainer.py')
    removed = [l for l in d.splitlines() if l.startswith('-') and not l.startswith('---')]
    for l in removed:
        assert re.search(r'verbose|if not verbose:|else:|^-\s*$|^-\s+\S*$', l), l
    for name in ('train_on_batch', 'test_on_batch', 'def predict'):
        assert name not in ''.join(l for l in d.splitlines() if l.startswith(('+', '-')))


def test_changelog_identifiers_exist():
    text = open(os.path.join(ROOT, 'CHANGELOG.md')).read()
    assert text.index('### Unreleased') > text.index('## 2.1.0')
    assert len([l for l in text.splitlines() if l.startswith('## ')]) >= 1
    for need in ('Trainer.fit', 'Trainer.evaluate', 'LogIfBusy', 'log = False', 'verbose = True', 'ValueError'):
        assert need in text


def test_changed_locked_tests_diff_is_exactly_the_described_lines():
    for f in ('tests/acceptance/REL-001/test_unchanged.py', 'tests/acceptance/FEAT-015/test_unchanged.py'):
        d = git('diff', '-U0', BASE, '--', f)
        rem = [l for l in d.splitlines() if l.startswith('-') and not l.startswith('---')]
        add = [l for l in d.splitlines() if l.startswith('+') and not l.startswith('+++')]
        assert len(rem) <= 1, rem
        assert all('assert' not in l or 'LATER_CHANGES' in l or 'isfile' in l for l in add), add


def test_relaxed_pins_still_fail_for_other_files(tmp_path):
    # REL-001 relaxed test, on a temporary copy of the tree: a change to an unlisted file must still be detected
    # the two lists as they were at the commit of FEAT-017: later tasks extend them on purpose (bounded with the human's approval, 2026-12-19)
    text = git('show', DONE + ':tests/acceptance/REL-001/test_unchanged.py')
    m = re.search(r"LATER_CHANGES = \[(.*?)\]", text)
    listed = re.findall(r"'([^']+)'", m.group(1))
    assert sorted(listed) == ['ztlearn/__init__.py', 'ztlearn/dl/models/trainer.py', 'ztlearn/utils/time_deco_utils.py']
    # FEAT-015: only trainer.py listed
    t15 = git('show', DONE + ':tests/acceptance/FEAT-015/test_unchanged.py')
    assert re.findall(r"LATER_CHANGES = \[(.*?)\]", t15)[0].strip() == "'ztlearn/dl/models/trainer.py'"
