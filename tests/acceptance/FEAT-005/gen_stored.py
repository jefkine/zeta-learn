# -*- coding: utf-8 -*-
"""Generator of the stored reference files of FEAT-005 (AC-03, AC-14 and AC-15). Run from the repo root:

    .venv/bin/python tests/acceptance/FEAT-005/gen_stored.py

Everything is read from the tree of commit 699b9b8 (through `git show`, `git ls-tree` and `git archive`), so the output does not depend
on the working tree (in particular not on the two locked test files that this task edits) and running the script twice gives
byte-identical files.

backend_all_699b9b8.json    : the __all__ list of numpy_backend.py and torch_backend.py at 699b9b8 (read with ast).
tree_digests_699b9b8.json   : sha256 of every file under ztlearn/backend/, ztlearn/autodiff/ and ztlearn/differentiation/ at 699b9b8.
locked_files_699b9b8.json   : for the two locked test files that section 7 lets this task change, the sha256 of the whole file and of
                              every line at 699b9b8 (AC-15: no existing line may be removed or altered).
core_segments_699b9b8.json  : sha256 of the source text of every top-level statement of ztlearn/dl/layers/core.py other than the class
                              Dense, keyed by kind and name (AC-14: only Dense may change).
dense_699b9b8.json          : forward, input gradient and parameter gradients of a 2-D Dense layer, and the parameters after three
                              training steps of a small model, for numpy and torch in manual and auto mode (AC-03: bit-identical
                              afterwards). Computed by a child process that imports ztlearn from a `git archive` of 699b9b8.
"""

import ast
import hashlib
import json
import os
import subprocess
import sys
import tempfile

HERE   = os.path.dirname(os.path.abspath(__file__))
ROOT   = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
COMMIT = '699b9b8'

LOCKED = ['tests/acceptance/REFAC-004/test_float_type.py',
          'tests/acceptance/REFAC-006/a6common.py']

TREES = ['ztlearn/backend', 'ztlearn/autodiff', 'ztlearn/differentiation']

CORE = 'ztlearn/dl/layers/core.py'


def git(*args):
    return subprocess.run(['git'] + list(args), cwd = ROOT, capture_output = True, check = True).stdout


def blob(path):
    return git('show', '{}:{}'.format(COMMIT, path))


def all_list(path):
    tree = ast.parse(blob(path).decode('utf-8'))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(getattr(t, 'id', None) == '__all__' for t in node.targets):
            return list(ast.literal_eval(node.value))
    raise RuntimeError('no __all__ in ' + path)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def dump(name, value):
    with open(os.path.join(HERE, name), 'w') as f:
        json.dump(value, f, indent = 1, sort_keys = True)
        f.write('\n')


def segment_key(node, index):
    if isinstance(node, (ast.ClassDef, ast.FunctionDef)):
        return '{}:{}'.format(type(node).__name__, node.name)
    return '{}:{}'.format(type(node).__name__, index)


def core_segments():
    text = blob(CORE).decode('utf-8')
    out  = {}
    for index, node in enumerate(ast.parse(text).body):
        if isinstance(node, ast.ClassDef) and node.name == 'Dense':
            continue
        out[segment_key(node, index)] = sha(ast.get_source_segment(text, node).encode('utf-8'))
    return out


def dense_records():
    """ run f5common.dense_records in a child process whose ztlearn is the tree of COMMIT """
    with tempfile.TemporaryDirectory() as folder:
        archive = subprocess.run(['git', 'archive', COMMIT, 'ztlearn'], cwd = ROOT, capture_output = True, check = True).stdout
        subprocess.run(['tar', '-x', '-C', folder], input = archive, check = True)
        code = ("import json, os, sys\n"
                "sys.path.insert(0, {here!r})\n"
                "import ztlearn\n"
                "assert os.path.realpath(ztlearn.__file__).startswith(os.path.realpath({folder!r})), ztlearn.__file__\n"
                "import f5common\n"
                "print('RESULT:' + json.dumps(f5common.dense_records()))\n").format(here = HERE, folder = folder)
        env = {k: v for k, v in os.environ.items() if k not in ('ZTLEARN_BACKEND', 'ZTLEARN_DIFF')}
        env['PYTHONPATH'] = folder
        proc = subprocess.run([sys.executable, '-c', code], cwd = folder, capture_output = True, text = True, env = env)
        if proc.returncode != 0:
            raise RuntimeError(proc.stdout[-2000:] + proc.stderr[-3000:])
        line = [l for l in proc.stdout.splitlines() if l.startswith('RESULT:')][0]
        return json.loads(line[len('RESULT:'):])


def main():
    lists = {'numpy': all_list('ztlearn/backend/numpy_backend.py'), 'torch': all_list('ztlearn/backend/torch_backend.py')}
    assert len(lists['numpy']) == len(set(lists['numpy'])) and sorted(lists['numpy']) == sorted(lists['torch'])
    dump('backend_all_{}.json'.format(COMMIT), lists)

    names = git('ls-tree', '-r', '--name-only', COMMIT, *TREES).decode().split()
    dump('tree_digests_{}.json'.format(COMMIT), {n: sha(blob(n)) for n in names if not n.endswith('.pyc')})

    locked = {}
    for path in LOCKED:
        data = blob(path)
        locked[path] = {'sha256': sha(data), 'lines': [sha(line.encode('utf-8')) for line in data.decode('utf-8').split('\n')]}
    dump('locked_files_{}.json'.format(COMMIT), locked)

    dump('core_segments_{}.json'.format(COMMIT), core_segments())

    records = dense_records()
    dump('dense_{}.json'.format(COMMIT), records)
    print(len(lists['numpy']), 'names;', len(names), 'tree files;', len(locked), 'locked files;', len(records), 'dense records')


if __name__ == '__main__':
    main()
