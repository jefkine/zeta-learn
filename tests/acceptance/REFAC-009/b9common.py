# -*- coding: utf-8 -*-
"""Shared helpers of the REFAC-009 acceptance tests: run pytest on tests/unit and tests/regression in a subprocess in a
named configuration and parse the output. The library is not imported."""

import os
import re
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..'))

TARGETS = ['tests/unit', 'tests/regression']

CONFIGS = {
    'numpy'      : {},
    'numpy-auto' : {'ZTLEARN_DIFF': 'auto'},
    'torch'      : {'ZTLEARN_BACKEND': 'torch'},
    'torch-auto' : {'ZTLEARN_BACKEND': 'torch', 'ZTLEARN_DIFF': 'auto'}
}

RESULT_RE = re.compile(r'^(PASSED|FAILED|ERROR|SKIPPED|XFAIL|XPASS)\s+(\S+::.+?)(?:\s+-\s.*)?$')

BLOCKER = """
import sys, importlib.abc
class Block(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path, target = None):
        if name == 'torch' or name.startswith('torch.'):
            raise ImportError("No module named 'torch' (blocked by the test)")
sys.meta_path.insert(0, Block())
"""

DROP = ('ZTLEARN_BACKEND', 'ZTLEARN_DIFF', 'PYTHONHASHSEED', 'PYTHONPATH')


def run(cmd, extra_env = None, cwd = None, pythonpath = None, timeout = 3000):
    env = {k: v for k, v in os.environ.items() if k not in DROP}
    env['PYTHONPATH'] = os.pathsep.join(pythonpath or [ROOT])
    env['MPLBACKEND'] = 'Agg'
    env.update(extra_env or {})
    return subprocess.run(cmd, capture_output = True, text = True, env = env, cwd = cwd or ROOT, timeout = timeout)


def pytest_cmd(targets, extra = ()):
    return [sys.executable, '-m', 'pytest'] + list(targets) + ['-q', '-p', 'no:cacheprovider'] + list(extra)


def parse_results(stdout):
    res = {}
    for line in stdout.splitlines():
        m = RESULT_RE.match(line.strip())
        if m:
            res[m.group(2)] = m.group(1)
    return res


def parse_collected(stdout):
    return [l.strip() for l in stdout.splitlines() if l.strip().startswith('tests/') and '::' in l]


def summary_line(stdout):
    lines = [l for l in stdout.strip().splitlines() if re.search(r'\bin [0-9.]+s\b', l)]
    return lines[-1] if lines else ''


def stored_ids():
    with open(os.path.join(HERE, 'collected-ids-e52c32d.txt')) as f:
        return [l.strip() for l in f if '::' in l]


def make_scratch(dest):
    """ a scratch copy of the library and of the two suites (and pytest.ini): faults are injected there only """
    ign = shutil.ignore_patterns('__pycache__', '*.gz', '*.csv', '*.data', '*.arff', '*.pyc')
    shutil.copytree(os.path.join(ROOT, 'ztlearn'), os.path.join(dest, 'ztlearn'), ignore = ign)
    os.makedirs(os.path.join(dest, 'tests'))
    for t in ('unit', 'regression'):
        shutil.copytree(os.path.join(ROOT, 'tests', t), os.path.join(dest, 'tests', t), ignore = ign)
    shutil.copy(os.path.join(ROOT, 'pytest.ini'), os.path.join(dest, 'pytest.ini'))
    return dest


def inject(scratch, relpath, old, new):
    path = os.path.join(scratch, relpath)
    with open(path) as f:
        text = f.read()
    assert text.count(old) == 1, '{}: expected exactly one occurrence of {!r}, found {}'.format(relpath, old, text.count(old))
    with open(path, 'w') as f:
        f.write(text.replace(old, new))
