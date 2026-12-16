# -*- coding: utf-8 -*-
"""Generator of the stored reference files of FEAT-006 (AC-14 and AC-15). Run from the repo root:

    .venv/bin/python tests/acceptance/FEAT-006/gen_stored.py

Everything is read from the tree of commit 69cd74e through `git show` and `git ls-tree`, so the output does not depend on the working
tree (in particular not on the four locked test files that section 7 lets this task change) and running the script twice gives
byte-identical files.

tree_digests_69cd74e.json  : sha256 of every tracked file under ztlearn/ at 69cd74e (AC-14: none may differ, except layers/__init__.py).
layers_init_69cd74e.json   : sha256 of every line of ztlearn/dl/layers/__init__.py at 69cd74e (AC-14: inserted lines only).
backend_all_69cd74e.json   : the __all__ list of numpy_backend.py and torch_backend.py at 69cd74e (read with ast) (AC-14).
locked_files_69cd74e.json  : for the four locked test files of section 7, the sha256 of the whole file and of every line at 69cd74e
                             (AC-15).
"""

import ast
import hashlib
import json
import os
import subprocess

HERE   = os.path.dirname(os.path.abspath(__file__))
ROOT   = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
COMMIT = '69cd74e'

LOCKED = ['tests/acceptance/REFAC-004/test_float_type.py',
          'tests/acceptance/REFAC-006/a6common.py',
          'tests/acceptance/FEAT-004/test_changed_tests.py',
          'tests/acceptance/FEAT-005/test_changed_tests.py']

LAYERS_INIT = 'ztlearn/dl/layers/__init__.py'


def git(*args):
    return subprocess.run(['git'] + list(args), cwd = ROOT, capture_output = True, check = True).stdout


def blob(path):
    return git('show', '{}:{}'.format(COMMIT, path))


def sha(data):
    return hashlib.sha256(data).hexdigest()


def line_digests(data):
    return [sha(line.encode('utf-8')) for line in data.decode('utf-8').split('\n')]


def all_list(path):
    tree = ast.parse(blob(path).decode('utf-8'))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(getattr(t, 'id', None) == '__all__' for t in node.targets):
            return list(ast.literal_eval(node.value))
    raise RuntimeError('no __all__ in ' + path)


def dump(name, value):
    with open(os.path.join(HERE, name), 'w') as f:
        json.dump(value, f, indent = 1, sort_keys = True)
        f.write('\n')


def main():
    names = [n for n in git('ls-tree', '-r', '--name-only', COMMIT, 'ztlearn').decode().split('\n') if n and not n.endswith('.pyc')]
    dump('tree_digests_{}.json'.format(COMMIT), {n: sha(blob(n)) for n in names})

    dump('layers_init_{}.json'.format(COMMIT), line_digests(blob(LAYERS_INIT)))

    lists = {'numpy': all_list('ztlearn/backend/numpy_backend.py'), 'torch': all_list('ztlearn/backend/torch_backend.py')}
    assert len(lists['numpy']) == len(set(lists['numpy'])) and sorted(lists['numpy']) == sorted(lists['torch'])
    dump('backend_all_{}.json'.format(COMMIT), lists)

    locked = {}
    for path in LOCKED:
        data = blob(path)
        locked[path] = {'sha256': sha(data), 'lines': line_digests(data)}
    dump('locked_files_{}.json'.format(COMMIT), locked)

    print(len(names), 'tree files;', len(lists['numpy']), 'backend names;', len(locked), 'locked files')


if __name__ == '__main__':
    main()
