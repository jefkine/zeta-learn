# -*- coding: utf-8 -*-
"""Generator of the stored reference files of FEAT-003 (AC-12 and AC-13). Run from the repo root:

    .venv/bin/python tests/acceptance/FEAT-003/gen_stored.py

Everything is read from the tree of commit 97c1770 (through `git show`, `git ls-tree` and `git archive`), so the output does not
depend on the working tree and running the script twice gives byte-identical files.

backend_all_97c1770.json   : the __all__ list of numpy_backend.py and torch_backend.py at 97c1770 (read with ast; 119 names each).
tree_digests_97c1770.json  : sha256 of every file under ztlearn/backend/ and ztlearn/autodiff/ at 97c1770 (AC-12).
locked_files_97c1770.json  : for the four locked test files that section 7 of the specification lets this task change, the sha256 of
                             the whole file and of every line at 97c1770 (AC-13: no existing line may be removed or altered).
ln1d_97c1770.json          : forward and backward results of LayerNormalization1D at 97c1770 (AC-12: bit-identical afterwards). They are
                             computed by a child process that imports ztlearn from a `git archive` of 97c1770, never from the working tree.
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
COMMIT = '97c1770'

LOCKED = ['tests/acceptance/REFAC-004/test_float_type.py',
          'tests/acceptance/REFAC-006/a6common.py',
          'tests/acceptance/REFAC-006/test_components.py',
          'tests/acceptance/REFAC-008/test_components.py']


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


def ln1d_records():
    """ run f3common.ln1d_records in a child process whose ztlearn is the tree of COMMIT """
    with tempfile.TemporaryDirectory() as folder:
        archive = subprocess.run(['git', 'archive', COMMIT, 'ztlearn'], cwd = ROOT, capture_output = True, check = True).stdout
        subprocess.run(['tar', '-x', '-C', folder], input = archive, check = True)
        code = ("import json, os, sys\n"
                "sys.path.insert(0, {here!r})\n"
                "import ztlearn\n"
                "assert os.path.realpath(ztlearn.__file__).startswith(os.path.realpath({folder!r})), ztlearn.__file__\n"
                "import f3common\n"
                "print('RESULT:' + json.dumps(f3common.ln1d_records()))\n").format(here = HERE, folder = folder)
        env = {k: v for k, v in os.environ.items() if k not in ('ZTLEARN_BACKEND', 'ZTLEARN_DIFF')}
        env['PYTHONPATH'] = folder
        proc = subprocess.run([sys.executable, '-c', code], cwd = folder, capture_output = True, text = True, env = env)
        if proc.returncode != 0:
            raise RuntimeError(proc.stdout[-2000:] + proc.stderr[-3000:])
        line = [l for l in proc.stdout.splitlines() if l.startswith('RESULT:')][0]
        return json.loads(line[len('RESULT:'):])


def main():
    lists = {'numpy': all_list('ztlearn/backend/numpy_backend.py'), 'torch': all_list('ztlearn/backend/torch_backend.py')}
    assert len(lists['numpy']) == len(lists['torch']) == len(set(lists['numpy'])) == 119 and sorted(lists['numpy']) == sorted(lists['torch'])
    dump('backend_all_{}.json'.format(COMMIT), lists)

    names = git('ls-tree', '-r', '--name-only', COMMIT, 'ztlearn/backend', 'ztlearn/autodiff').decode().split()
    dump('tree_digests_{}.json'.format(COMMIT), {n: sha(blob(n)) for n in names if not n.endswith('.pyc')})

    locked = {}
    for path in LOCKED:
        data = blob(path)
        locked[path] = {'sha256': sha(data), 'lines': [sha(line.encode('utf-8')) for line in data.decode('utf-8').split('\n')]}
    dump('locked_files_{}.json'.format(COMMIT), locked)

    records = ln1d_records()
    dump('ln1d_{}.json'.format(COMMIT), records)
    print(len(lists['numpy']), 'names;', len(names), 'tree files;', len(locked), 'locked files;', len(records), 'LayerNormalization1D cases')


if __name__ == '__main__':
    main()
