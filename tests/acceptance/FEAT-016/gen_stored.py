# -*- coding: utf-8 -*-
"""Generator of the stored reference files of FEAT-016. Run from the repo root:

    .venv/bin/python tests/acceptance/FEAT-016/gen_stored.py

Everything is produced by the code of commit 6b19be5 (the base of this task), extracted with `git archive` into a temporary folder; the working tree is
never used. unmasked_6b19be5.json: AC-02, the results of f16common.unmasked_scenario (layers, model, translate, draw). locked_files_6b19be5.json: AC-14, the
per-line sha256 of every locked test file that this task changes (read with `git show`)."""

import ast
import hashlib
import io
import json
import os
import subprocess
import sys
import tarfile
import tempfile

HERE   = os.path.dirname(os.path.abspath(__file__))
ROOT   = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
COMMIT = '6b19be5'
LOCKED = ['tests/acceptance/FEAT-014/test_unchanged.py', 'tests/acceptance/FEAT-004/conftest.py', 'tests/acceptance/REFAC-004/test_float_type.py',
          'tests/acceptance/REFAC-006/test_components.py', 'tests/acceptance/REFAC-008/test_components.py', 'tests/acceptance/FEAT-017/test_example_seq2seq.py',
          'tests/acceptance/FEAT-015/test_interface.py']
CODE   = ('import sys, json; sys.path.insert(0, {root!r}); sys.path.insert(0, {here!r}); import f16common as c; print(json.dumps(c.unmasked_scenario("numpy")))')


def git(*args):
    return subprocess.run(['git'] + list(args), cwd = ROOT, capture_output = True, check = True).stdout


def sha(text):
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def main():
    tmp = tempfile.mkdtemp()
    with tarfile.open(fileobj = io.BytesIO(git('archive', COMMIT)), mode = 'r:') as tar:
        tar.extractall(tmp)
    env  = {k: v for k, v in os.environ.items() if k not in ('ZTLEARN_BACKEND', 'ZTLEARN_DIFF')}
    proc = subprocess.run([sys.executable, '-I', '-c', CODE.format(root = tmp, here = HERE)], cwd = tmp, env = env, capture_output = True, text = True, check = True)
    with open(os.path.join(HERE, 'unmasked_{}.json'.format(COMMIT)), 'w') as f:
        json.dump(json.loads(proc.stdout.strip().splitlines()[-1]), f)
    locked = {}
    for path in LOCKED:
        body = git('show', '{}:{}'.format(COMMIT, path)).decode('utf-8')
        locked[path] = {'sha256': sha(body), 'lines': [sha(l) for l in body.split('\n')],
                        'functions': [n.name for n in ast.parse(body).body if isinstance(n, ast.FunctionDef)]}
    with open(os.path.join(HERE, 'locked_files_{}.json'.format(COMMIT)), 'w') as f:
        json.dump(locked, f, indent = 1, sort_keys = True)


if __name__ == '__main__':
    main()
