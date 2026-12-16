# -*- coding: utf-8 -*-
"""Generator of the stored reference files of FEAT-008 (AC-09). Run from the repo root:

    .venv/bin/python tests/acceptance/FEAT-008/gen_stored.py

Everything is read from the tree of commit 88a3e4a through `git show`, so the output does not depend on the working tree and running the
script twice gives byte-identical files.

backend_all_88a3e4a.json     : the __all__ list of numpy_backend.py and torch_backend.py at 88a3e4a, read with ast.
examples_88a3e4a.json        : the sha256 of the three existing Shakespeare examples at 88a3e4a.
utils_all_88a3e4a.json       : the __all__ list of ztlearn/utils/__init__.py at 88a3e4a.
"""

import ast
import hashlib
import json
import os
import subprocess

HERE   = os.path.dirname(os.path.abspath(__file__))
ROOT   = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
COMMIT = '88a3e4a'

EXAMPLES = ['examples/text/shakespeare/shakespeare_rnn.py', 'examples/text/shakespeare/shakespeare_gru.py', 'examples/text/shakespeare/shakespeare_lstm.py']


def blob(path):
    return subprocess.run(['git', 'show', '{}:{}'.format(COMMIT, path)], cwd = ROOT, capture_output = True, check = True).stdout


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
    lists = {'numpy': all_list('ztlearn/backend/numpy_backend.py'), 'torch': all_list('ztlearn/backend/torch_backend.py')}
    assert len(lists['numpy']) == len(set(lists['numpy'])) and sorted(lists['numpy']) == sorted(lists['torch'])
    dump('backend_all_{}.json'.format(COMMIT), lists)
    dump('examples_{}.json'.format(COMMIT), {p: hashlib.sha256(blob(p)).hexdigest() for p in EXAMPLES})
    dump('utils_all_{}.json'.format(COMMIT), all_list('ztlearn/utils/__init__.py'))
    print(len(lists['numpy']), 'backend names;', len(EXAMPLES), 'examples')


if __name__ == '__main__':
    main()
