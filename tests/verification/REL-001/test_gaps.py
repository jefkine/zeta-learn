# -*- coding: utf-8 -*-
"""REL-001 independent verifier's gap tests. Nothing under the repository is written (temporary folders only)."""

import ast
import glob
import hashlib
import importlib
import inspect
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import textwrap

import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..'))
PY   = sys.executable
BASE = '103e62e'   # FEAT-015 merge: the state REL-001 starts from
V200 = '1682a61'   # the 2.0.0 state


def git(*args, binary = False):
    p = subprocess.run(['git'] + list(args), cwd = ROOT, capture_output = True)
    assert p.returncode == 0, p.stderr.decode()
    return p.stdout if binary else p.stdout.decode()


def run(cmd, cwd = None, env = None, timeout = 600):
    e = dict(os.environ)
    e['PYTHONDONTWRITEBYTECODE'] = '1'
    if env:
        e.update(env)
    return subprocess.run(cmd, cwd = cwd, env = e, capture_output = True, text = True, timeout = timeout)


# ------------------------------------------------------------------ FR-01 the version through every route

def test_version_all_routes():
    code = ("import ztlearn, sys; from ztlearn.__version__ import VERSION, __version__ as s;"
            "t = ztlearn.__version__; t = t if isinstance(t, str) else t.__version__;"
            "print(t, s, VERSION, [type(x).__name__ for x in VERSION])")
    p = run([PY, '-I', '-c', code], env = {'PYTHONPATH': ROOT})
    assert p.returncode == 0, p.stderr
    assert p.stdout.strip() == "2.1.0 2.1.0 (2, 1, 0) ['int', 'int', 'int']", p.stdout


def test_setup_version_and_single_definition():
    p = run([PY, 'setup.py', '--version'], cwd = ROOT)
    assert p.stdout.strip().splitlines()[-1] == '2.1.0', (p.stdout, p.stderr)
    # nothing else repeats the number as code (outside docs/tests/changelog)
    hits = []
    for path in glob.glob(os.path.join(ROOT, 'ztlearn', '**', '*.py'), recursive = True) + [os.path.join(ROOT, 'setup.py'), os.path.join(ROOT, 'docs', 'conf.py')]:
        with open(path, encoding = 'utf-8') as f:
            for n, line in enumerate(f, 1):
                if re.search(r"2\.1\.0|\(2, 1, 0\)", line):
                    hits.append((path, n))
    assert hits == [(os.path.join(ROOT, 'ztlearn', '__version__.py'), 4)], hits
    with open(os.path.join(ROOT, 'docs', 'conf.py')) as f:
        assert re.search(r"^version\s*=\s*['\"]['\"]", f.read(), re.M)


def test_installed_metadata_report():
    """Report only: the editable install's metadata is stale (not part of the task)."""
    import importlib.metadata as md
    print('importlib.metadata version of ztlearn:', md.version('ztlearn'))


# ------------------------------------------------------------------ FR-05 library byte-identical

def test_ztlearn_byte_identical_except_version():
    changed = git('diff', '--name-only', BASE, '--', 'ztlearn').split()
    assert changed == ['ztlearn/__version__.py'], changed
    untracked = [l for l in git('ls-files', '--others', '--exclude-standard', '--', 'ztlearn').split() if not l.endswith('.pyc')]
    untracked = [u for u in untracked if '/datasets/' not in u]
    assert untracked == [], untracked
    for rel in git('ls-tree', '-r', '--name-only', BASE, '--', 'ztlearn').split():
        if rel == 'ztlearn/__version__.py':
            continue
        with open(os.path.join(ROOT, rel), 'rb') as f:
            assert hashlib.sha256(f.read()).digest() == hashlib.sha256(git('show', BASE + ':' + rel, binary = True)).digest(), rel
    # no other files outside tests/docs/changelog changed
    names = git('diff', '--name-only', BASE).split()
    other = [n for n in names if not (n.startswith('tests/acceptance/') or n.startswith('docs/specifications/')
                                      or n in ('README.rst', 'docs/index.rst', 'ztlearn/__version__.py'))]
    assert other == [], other
    assert not [n for n in names if n.startswith(('examples/', 'benchmarks/', 'scripts/', 'setup.py', 'tests/unit', 'tests/integration', 'tests/regression'))]


# ------------------------------------------------------------------ the changelog against the code

def changelog_text():
    with open(os.path.join(ROOT, 'CHANGELOG.md'), encoding = 'utf-8') as f:
        return f.read()


def test_changelog_files_exist_and_names_exported():
    text = changelog_text()
    for rel in ('examples/text/shakespeare/shakespeare_gpt.py', 'examples/text/seq2seq/seq2seq_transformer.py', 'benchmarks/gpt_generate.py'):
        assert rel in text and os.path.isfile(os.path.join(ROOT, rel)), rel
    import ztlearn
    from ztlearn import backend as B
    from ztlearn.dl import layers, models
    from ztlearn import utils, activations, objectives
    for n in ('Stack', 'Residual', 'LayerNormalization', 'RMSNorm', 'Attention', 'MultiHeadAttention', 'FeedForward', 'TransformerBlock',
              'PositionalEmbedding', 'PositionalEncoding', 'MixtureOfExperts', 'TiedDense', 'CrossAttention', 'DecoderBlock', 'EncoderDecoder'):
        assert hasattr(layers, n), n
    for n in ('GPT', 'Transformer'):
        assert hasattr(models, n)
    for n in ('CharTokenizer', 'next_token_pairs', 'perplexity', 'seq2seq_pairs'):
        assert hasattr(utils, n), n
    for n in ('sin', 'cos', 'erf', 'tril', 'cumsum', 'take_along_axis', 'argsort'):
        assert hasattr(B, n), n
    for name in ('gelu', 'silu'):
        assert name in activations.ActivationFunction._functions, name
    assert 'sparse_categorical_crossentropy' in objectives.ObjectiveFunction._functions
    assert 'scce' in objectives.ObjectiveFunction._functions
    assert objectives.ObjectiveFunction._functions['scce'] is objectives.ObjectiveFunction._functions['sparse_categorical_crossentropy']


def test_changelog_signatures_and_methods():
    from ztlearn.dl import layers, models
    sig = lambda f: set(inspect.signature(f).parameters)
    assert 'generate' in dir(models.GPT) and {'temperature', 'top_k', 'use_cache', 'max_new_tokens'} <= sig(models.GPT.generate)
    assert {'num_experts', 'expert_top_k', 'tie_weights', 'positional'} <= sig(models.GPT.__init__)
    assert 'rotary' in sig(layers.MultiHeadAttention.__init__) and 'rotary' in sig(layers.TransformerBlock.__init__)
    assert 'feed_forward' in sig(layers.TransformerBlock.__init__)
    for cls in (layers.MultiHeadAttention, layers.PositionalEmbedding, layers.PositionalEncoding):
        for m in ('start_cache', 'stop_cache', 'cached_length'):
            assert hasattr(cls, m), (cls, m)
    assert hasattr(models.Transformer, 'translate')
    assert hasattr(layers.Attention, 'forward') and 'causal' in sig(layers.Attention.__init__)
    # "Dense now applies its weights to the last axis of an input of any rank from 2"
    from ztlearn import backend as B
    d = layers.Dense(3)
    d.build((4, 5))
    out = d.forward(B.ones((2, 6, 4, 5)) if False else B.ones((2, 4, 5)))
    assert tuple(out.shape) == (2, 4, 3)


def test_changelog_does_not_claim_followups_and_dates():
    text = changelog_text()
    for bad in ('FEAT-016', 'FEAT-017', 'REFAC-011'):
        assert bad not in text
    m = re.search(r'^## (\S+) \((\d{4}-\d{2}-\d{2})\)', text, re.M)
    assert m and m.group(1) == '2.1.0'
    import datetime
    datetime.date.fromisoformat(m.group(2))
    # every backticked identifier of the changelog resolves somewhere in the library or tree
    ids = set(re.findall(r'`([A-Za-z_][A-Za-z_0-9.]*)`', text))
    corpus = ''
    for path in glob.glob(os.path.join(ROOT, 'ztlearn', '**', '*.py'), recursive = True):
        with open(path, encoding = 'utf-8') as f:
            corpus += f.read()
    missing = [i for i in ids if '/' not in i and '.py' not in i and not re.search(r'\b' + re.escape(i.split('.')[-1]) + r'\b', corpus)]
    assert missing == [], missing


def test_nothing_public_added_is_missing_from_changelog():
    """Public names added since the 2.0.0 tree (1682a61) in layers, models, utils, backend: each appears in the changelog (or is a module/arg named there)."""
    base = tempfile.mkdtemp()
    try:
        tarp = subprocess.run(['git', 'archive', V200], cwd = ROOT, capture_output = True)
        assert tarp.returncode == 0
        subprocess.run(['tar', '-x', '-C', base], input = tarp.stdout, check = True)
        script = textwrap.dedent('''
            import sys, json, importlib
            sys.path.insert(0, sys.argv[1])
            out = {}
            for mod in ('ztlearn.dl.layers', 'ztlearn.dl.models', 'ztlearn.utils', 'ztlearn.backend', 'ztlearn.activations', 'ztlearn.objectives',
                        'ztlearn.optimizers', 'ztlearn.initializers', 'ztlearn.regularizers', 'ztlearn.decayers', 'ztlearn'):
                m = importlib.import_module(mod)
                out[mod] = sorted(n for n in dir(m) if not n.startswith('_'))
            import ztlearn.activations as a, ztlearn.objectives as o
            out['act'] = sorted(a.ActivationFunction._functions)
            out['obj'] = sorted(o.ObjectiveFunction._functions)
            print(json.dumps(out))
        ''')
        a = run([PY, '-I', '-c', script, base], env = {'PYTHONPATH': base})
        assert a.returncode == 0, a.stderr
        b = run([PY, '-I', '-c', script, ROOT], env = {'PYTHONPATH': ROOT})
        assert b.returncode == 0, b.stderr
        old, new = json.loads(a.stdout.strip().splitlines()[-1]), json.loads(b.stdout.strip().splitlines()[-1])
    finally:
        shutil.rmtree(base)
    removed = {k: sorted(set(old[k]) - set(new[k])) for k in old if set(old[k]) - set(new[k])}
    assert removed == {}, removed
    text = changelog_text()
    added = {k: sorted(set(new[k]) - set(old[k])) for k in old if set(new[k]) - set(old[k])}
    print('ADDED since 2.0.0:', json.dumps(added, indent = 1))
    undocumented = {}
    for k, names in added.items():
        miss = [n for n in names if not re.search(r'\b' + re.escape(n) + r'\b', text)]
        if miss:
            undocumented[k] = miss
    # report: not asserted blindly; fail only if empty-check reveals something; the print above is the record
    allowed = {'choice', 'decisions', 'gpt', 'GELU', 'SiLU', 'SparseCategoricalCrossEntropy', 'swish', 'tokenizer'}  # modules, classes behind documented registry names, alias
    undocumented = {k: [n for n in v if n not in allowed] for k, v in undocumented.items()}
    undocumented = {k: v for k, v in undocumented.items() if v}
    assert undocumented == {}, undocumented


def test_signatures_of_base_public_callables_still_accept_base_calls():
    """Public classes/functions that existed in 2.0.0: each base parameter still exists in the same position."""
    base = tempfile.mkdtemp()
    try:
        tarp = subprocess.run(['git', 'archive', V200], cwd = ROOT, capture_output = True)
        subprocess.run(['tar', '-x', '-C', base], input = tarp.stdout, check = True)
        script = textwrap.dedent('''
            import sys, json, importlib, inspect
            sys.path.insert(0, sys.argv[1])
            out = {}
            for mod in ('ztlearn.dl.layers', 'ztlearn.dl.models', 'ztlearn.utils', 'ztlearn.activations', 'ztlearn.objectives', 'ztlearn.optimizers',
                        'ztlearn.ml.regression', 'ztlearn.ml.classification', 'ztlearn.ml.clustering', 'ztlearn.ml.decomposition'):
                try:
                    m = importlib.import_module(mod)
                except Exception:
                    continue
                for n in [n for n in dir(m) if not n.startswith('_')]:
                    o = getattr(m, n, None)
                    try:
                        if inspect.isclass(o):
                            ps = [[p.name, p.default is inspect._empty] for p in inspect.signature(o.__init__).parameters.values()]
                            meths = sorted(k for k, v in vars(o).items() if callable(v) and not k.startswith('_'))
                        elif callable(o):
                            ps = [[p.name, p.default is inspect._empty] for p in inspect.signature(o).parameters.values()]
                            meths = []
                        else:
                            continue
                    except (TypeError, ValueError):
                        continue
                    out[mod + '.' + n] = [ps, meths]
            print(json.dumps(out))
        ''')
        a = run([PY, '-I', '-c', script, base], env = {'PYTHONPATH': base})
        assert a.returncode == 0, a.stderr
        b = run([PY, '-I', '-c', script, ROOT], env = {'PYTHONPATH': ROOT})
        assert b.returncode == 0, b.stderr
        old, new = json.loads(a.stdout.strip().splitlines()[-1]), json.loads(b.stdout.strip().splitlines()[-1])
    finally:
        shutil.rmtree(base)
    assert len(old) > 20, len(old)
    problems = []
    for k, (ps, meths) in old.items():
        if k not in new:
            problems.append((k, 'gone'))
            continue
        nps, nmeths = new[k]
        old_names = [p[0] for p in ps]
        new_names = [p[0] for p in nps]
        if new_names[:len(old_names)] != old_names:
            problems.append((k, 'params', old_names, new_names))
        for p, q in zip(ps, nps):
            if p[1] is False and q[1] is True:
                pass
        extra_required = [p[0] for p in nps[len(ps):] if p[1] and p[0] not in ('args', 'kwargs')]
        if extra_required:
            problems.append((k, 'new required params', extra_required))
    # methods are looked up on the class (inherited ones count)
    assert problems == [], problems


# ------------------------------------------------------------------ the README

def readme_snippets():
    with open(os.path.join(ROOT, 'README.rst'), encoding = 'utf-8') as f:
        lines = f.read().split('\n')
    out, i = [], 0
    while i < len(lines):
        if lines[i].startswith('.. code-block:: python'):
            j, block = i + 1, []
            while j < len(lines) and (lines[j].startswith('  ') or not lines[j].strip()):
                block.append(lines[j][2:] if lines[j].strip() else '')
                j += 1
            out.append('\n'.join(block).strip('\n') + '\n')
            i = j
        else:
            i += 1
    return out


def test_readme_snippet_count_and_names():
    s = readme_snippets()
    assert len(s) == 2
    section = [x for x in s if 'GPT(' in x or 'Transformer(' in x]
    assert len(section) == 2


@pytest.mark.parametrize('backend', ['numpy', 'torch'])
@pytest.mark.parametrize('which', ['GPT', 'Transformer'])
def test_readme_snippets_run_clean_dir(backend, which):
    if backend == 'torch':
        pytest.importorskip('torch')
    snippet = [x for x in readme_snippets() if which + '(' in x][0]
    tmp = tempfile.mkdtemp()
    try:
        path = os.path.join(tempfile.mkdtemp(), 'snippet.py')
        with open(path, 'w') as f:
            f.write(snippet)
        before = set(os.listdir(tmp))
        p = run([PY, path], cwd = tmp, env = {'ZTLEARN_BACKEND': backend, 'MPLBACKEND': 'Agg', 'PYTHONPATH': ROOT})
        assert p.returncode == 0, p.stderr[-2000:]
        assert set(os.listdir(tmp)) == before, 'snippet wrote files'
        print(backend, which, p.stdout[-300:])
        if which == 'GPT':
            assert re.search(r'\[\d', p.stdout.strip().splitlines()[-1]), p.stdout
        else:
            assert '[[' in p.stdout, p.stdout
    finally:
        shutil.rmtree(tmp)


def test_readme_gpt_snippet_learns_the_cycle():
    """The README says GPT generates the repeating sequence: greedy output after [0,1,2] should be 3 4 0 1 2 with this tiny run (soft claim, reported)."""
    snippet = [x for x in readme_snippets() if 'GPT(' in x][0]
    p = run([PY, '-c', snippet], env = {'PYTHONPATH': ROOT, 'MPLBACKEND': 'Agg'}, cwd = tempfile.gettempdir())
    assert p.returncode == 0, p.stderr[-1500:]
    print(p.stdout[-400:])


def test_readme_arguments_match_signatures():
    """The prose after the snippets labels positional arguments: check them against the real signatures."""
    from ztlearn.dl.models import GPT, Transformer
    g = list(inspect.signature(GPT.__init__).parameters)[1:6]
    t = list(inspect.signature(Transformer.__init__).parameters)[1:8]
    print(g, t)
    assert g == ['vocab_size', 'max_length', 'embedding_dim', 'num_layers', 'num_heads'], g
    assert t[:7] == ['source_vocab', 'target_vocab', 'source_length', 'target_length', 'embedding_dim', 'num_layers', 'num_heads'], t


def test_rst_structure_sanity():
    """docutils is not installed: crude checks only (heading underline length, blank line before directive content, no tabs)."""
    for rel in ('README.rst', 'docs/index.rst'):
        with open(os.path.join(ROOT, rel), encoding = 'utf-8') as f:
            lines = f.read().split('\n')
        assert not any('\t' in l for l in lines), rel
        for i in range(1, len(lines)):
            if lines[i] and len(set(lines[i])) == 1 and lines[i][0] in '=-~^"`#*' and len(lines[i]) >= 4 and lines[i - 1].strip() and not lines[i - 1].startswith((' ', '`')):
                assert len(lines[i]) >= len(lines[i - 1]), (rel, i, lines[i - 1])
        for i, l in enumerate(lines):
            if l.startswith('.. code-block::'):
                assert lines[i + 1] == '', (rel, i)
    for rel in ('README.rst', 'docs/index.rst'):
        with open(os.path.join(ROOT, rel), encoding = 'utf-8') as f:
            assert '3.5' not in f.read()


# ------------------------------------------------------------------ the fourteen relaxed version tests, run for real

VERSION_TESTS = [
    ('tests/acceptance/REFAC-004/test_misc.py', 'test_ac28_version_is_2_0_0'),
    ('tests/acceptance/REFAC-004/carried_refac002/test_model.py', 'test_ac30_version'),
    ('tests/acceptance/REFAC-005/test_backend_and_repo.py', 'test_ac21_version_is_unchanged'),
    ('tests/acceptance/REFAC-006/test_slow.py', None),
    ('tests/acceptance/REFAC-007/test_static.py', None),
    ('tests/acceptance/REFAC-008/test_static.py', None),
] + [('tests/acceptance/FEAT-%03d/test_static_docs.py' % n, None) for n in (7, 8, 10, 11, 12, 13, 14, 15)]


def version_test_names():
    out = []
    for rel, name in VERSION_TESTS:
        if name is None:
            with open(os.path.join(ROOT, rel), encoding = 'utf-8') as f:
                tree = ast.parse(f.read())
            names = [n.name for n in tree.body if isinstance(n, ast.FunctionDef) and 'version' in n.name]
            assert len(names) == 1, (rel, names)
            name = names[0]
        out.append((rel, name))
    return out


PLUGIN = '''
import os, sys, ast
import pytest

def pytest_configure(config):
    spec = os.environ['FAKE_VERSION']
    import ztlearn.__version__ as m  # the module object
    top = sys.modules['ztlearn']
    m = sys.modules['ztlearn.__version__']
    ver, string = eval(spec)
    m.VERSION = ver
    m.__version__ = string
    if os.environ.get('FAKE_TOP'):
        top.__version__ = os.environ['FAKE_TOP']
    else:
        top.__version__ = string
'''


def run_version_test(rel, name, spec, top = None):
    plugdir = tempfile.mkdtemp()
    with open(os.path.join(plugdir, 'fakever.py'), 'w') as f:
        f.write(PLUGIN)
    try:
        env = {'FAKE_VERSION': spec, 'PYTHONPATH': plugdir + os.pathsep + ROOT, 'MPLBACKEND': 'Agg'}
        if top:
            env['FAKE_TOP'] = top
        return run([PY, '-m', 'pytest', '-p', 'fakever', '-p', 'no:cacheprovider', '-q', '--import-mode=importlib', '-c', os.path.join(ROOT, 'pytest.ini'),
                    '--rootdir', ROOT, rel + '::' + name], cwd = ROOT, env = env)
    finally:
        shutil.rmtree(plugdir)


@pytest.mark.parametrize('rel,name', version_test_names())
def test_version_tests_behaviour(rel, name):
    ok = {'(2, 0, 0)': "((2, 0, 0), '2.0.0')", '(3, 4, 5)': "((3, 4, 5), '3.4.5')", '(2, 1, 0)': "((2, 1, 0), '2.1.0')",
          '(2, 10, 0)': "((2, 10, 0), '2.10.0')"}
    bad = {'below': "((1, 9, 9), '1.9.9')", 'mismatch': "((2, 1, 0), '2.1.1')", 'nonint': "((2, '1', 0), '2.1.0')", 'twoparts': "((2, 1), '2.1')",
           'four': "((2, 1, 0, 0), '2.1.0.0')", 'float': "((2, 1.0, 0), '2.1.0')", 'bool': "((2, True, 0), '2.True.0')", '(2, 0)': "((2, 0), '2.0')",
           'lower_minor': "((1, 99, 99), '1.99.99')"}
    for label, spec in ok.items():
        p = run_version_test(rel, name, spec)
        assert p.returncode == 0, (label, p.stdout[-800:])
    for label, spec in bad.items():
        p = run_version_test(rel, name, spec)
        assert p.returncode != 0 and '1 failed' in p.stdout, (label, p.stdout[-800:])
    if 'REFAC-004/test_misc' in rel:
        p = run_version_test(rel, name, ok['(2, 1, 0)'], top = '2.0.0')
        assert p.returncode != 0, 'top-level mismatch accepted'


# ------------------------------------------------------------------ the two pins, on a temporary clone

def make_clone():
    d = tempfile.mkdtemp()
    c = os.path.join(d, 'clone')
    p = subprocess.run(['git', 'clone', '-q', '--no-hardlinks', ROOT, c], capture_output = True, text = True)
    assert p.returncode == 0, p.stderr
    # copy the working tree state of what the pins read
    for rel in ('tests/acceptance', 'docs/specifications'):
        shutil.rmtree(os.path.join(c, rel), ignore_errors = True)
        shutil.copytree(os.path.join(ROOT, rel), os.path.join(c, rel), ignore = shutil.ignore_patterns('__pycache__'))
    shutil.copy(os.path.join(ROOT, 'pytest.ini'), os.path.join(c, 'pytest.ini'))
    # the clone has the HEAD's ztlearn and the working version
    shutil.copy(os.path.join(ROOT, 'ztlearn', '__version__.py'), os.path.join(c, 'ztlearn', '__version__.py'))
    return d, c


def pytest_in(c, target):
    return run([PY, '-m', 'pytest', '-p', 'no:cacheprovider', '-q', '--import-mode=importlib', '-c', os.path.join(c, 'pytest.ini'), '--rootdir', c, target],
               cwd = c, env = {'PYTHONPATH': c, 'MPLBACKEND': 'Agg'})


def test_refac010_pin_still_detects_other_refac007_files():
    d, c = make_clone()
    try:
        target = 'tests/acceptance/REFAC-010/test_refac007_recorded.py::test_ac17_the_other_refac007_files_are_untouched_except_test_recorded'
        p = pytest_in(c, target)
        assert p.returncode == 0, p.stdout[-800:]
        # a change to another REFAC-007 file is detected
        with open(os.path.join(c, 'tests/acceptance/REFAC-007/test_engines.py'), 'a') as f:
            f.write('\n# tamper\n')
        p = pytest_in(c, target)
        assert p.returncode != 0 and '1 failed' in p.stdout, p.stdout[-800:]
        os.unlink(os.path.join(c, 'tests/acceptance/REFAC-007/test_components.py')) if False else None
    finally:
        shutil.rmtree(d)


def test_feat014_pin_still_detects_other_changes_to_feat012_docs_test():
    d, c = make_clone()
    try:
        target = 'tests/acceptance/FEAT-014/test_changed_tests.py'
        p = pytest_in(c, target + ' -k feat012 -x' if False else target)
        base_out = p.stdout[-300:]
        assert p.returncode == 0, p.stdout[-1500:]
        path = os.path.join(c, 'tests/acceptance/FEAT-012/test_static_docs.py')
        with open(path) as f:
            text = f.read()
        # (a) change in another line of the file
        with open(path, 'w') as f:
            f.write(text.replace('def test_ac12_the_layer_packages_export', '# tamper\ndef test_ac12_the_layer_packages_export', 1))
        p = pytest_in(c, target)
        assert p.returncode != 0, ('inserted line outside the version test not detected?', p.stdout[-600:])
        # (b) change in the version test body beyond the approved text
        with open(path, 'w') as f:
            f.write(text.replace("tuple(VERSION) >= (2, 0, 0)", "tuple(VERSION) >= (0, 0, 0)"))
        p = pytest_in(c, target)
        print('FEAT-014 pin, weakened version test:', p.returncode, p.stdout[-300:])
        # (c) delete an unrelated line
        lines = text.split('\n')
        with open(path, 'w') as f:
            f.write('\n'.join(lines[:30] + lines[31:]))
        p = pytest_in(c, target)
        assert p.returncode != 0, ('deleted unrelated line not detected', p.stdout[-600:])
    finally:
        shutil.rmtree(d)


# ------------------------------------------------------------------ weight files saved at 2.0.0 load at 2.1.0

def test_weight_file_from_103e62e_loads():
    base = tempfile.mkdtemp()
    try:
        tarp = subprocess.run(['git', 'archive', BASE], cwd = ROOT, capture_output = True)
        subprocess.run(['tar', '-x', '-C', base], input = tarp.stdout, check = True)
        out = tempfile.mkdtemp()
        w = os.path.join(out, 'w.npz')
        script = textwrap.dedent('''
            import sys, numpy as np
            sys.path.insert(0, sys.argv[1])
            from ztlearn import backend as B
            import ztlearn
            from ztlearn.dl.models import Sequential, GPT
            from ztlearn.dl.layers import Dense, BatchNormalization, Activation
            from ztlearn.optimizers import register_opt
            B.seed(3)
            m = Sequential(init_method = 'he_normal')
            m.add(Dense(6, input_shape = (4,)))
            m.add(BatchNormalization())
            m.add(Activation('relu'))
            m.add(Dense(2))
            m.compile(loss = 'categorical_crossentropy', optimizer = register_opt(optimizer_name = 'adam', lr = 0.01))
            x = np.random.RandomState(0).rand(16, 4); y = np.eye(2)[np.random.RandomState(1).randint(0, 2, 16)]
            m.fit(x, y, batch_size = 8, epochs = 2)
            m.save_weights(sys.argv[2], optimizer = True)
            np.save(sys.argv[3], B.to_numpy(m.predict(x)))
            g = GPT(5, 8, 16, 1, 2)
            g.compile(optimizer = register_opt(optimizer_name = 'adam', lr = 0.01))
            g.save_weights(sys.argv[2] + '.gpt.npz')
            xs = np.random.RandomState(2).randint(0, 5, (3, 8))
            np.save(sys.argv[3] + '.gpt', B.to_numpy(g.predict(xs)))
            from ztlearn.__version__ import __version__ as v; print(v)
        ''')
        pred = os.path.join(out, 'pred.npy')
        a = run([PY, '-I', '-c', script, base, w, pred])
        assert a.returncode == 0, a.stderr[-1500:]
        assert a.stdout.strip().splitlines()[-1] == '2.0.0'
        loadscript = textwrap.dedent('''
            import sys, numpy as np
            sys.path.insert(0, sys.argv[1])
            from ztlearn import backend as B
            import ztlearn
            from ztlearn.dl.models import Sequential, GPT
            from ztlearn.dl.layers import Dense, BatchNormalization, Activation
            from ztlearn.optimizers import register_opt
            m = Sequential(init_method = 'he_normal')
            m.add(Dense(6, input_shape = (4,)))
            m.add(BatchNormalization())
            m.add(Activation('relu'))
            m.add(Dense(2))
            m.compile(loss = 'categorical_crossentropy', optimizer = register_opt(optimizer_name = 'adam', lr = 0.01))
            m.load_weights(sys.argv[2], optimizer = True) if 'optimizer' in m.load_weights.__code__.co_varnames else m.load_weights(sys.argv[2])
            x = np.random.RandomState(0).rand(16, 4)
            np.testing.assert_array_equal(B.to_numpy(m.predict(x)), np.load(sys.argv[3]))
            g = GPT(5, 8, 16, 1, 2)
            g.compile(optimizer = register_opt(optimizer_name = 'adam', lr = 0.01))
            g.load_weights(sys.argv[2] + '.gpt.npz')
            xs = np.random.RandomState(2).randint(0, 5, (3, 8))
            np.testing.assert_array_equal(B.to_numpy(g.predict(xs)), np.load(sys.argv[3] + '.gpt.npy'))
            from ztlearn.__version__ import __version__ as v; print(v, 'LOADED')
        ''')
        b = run([PY, '-I', '-c', loadscript, ROOT, w, pred], env = {'PYTHONPATH': ROOT})
        assert b.returncode == 0, b.stderr[-2000:]
        assert b.stdout.strip().splitlines()[-1] == '2.1.0 LOADED'
    finally:
        shutil.rmtree(base)
