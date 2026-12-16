# -*- coding: utf-8 -*-
"""Generator of the stored reference files of FEAT-007 (AC-15 and AC-16). Run from the repo root:

    .venv/bin/python tests/acceptance/FEAT-007/gen_stored.py

Everything is read from the tree of commit bafcd41 through `git show`, so the output does not depend on the working tree (in particular
not on the one locked test file that section 7 lets this task change) and running the script twice gives byte-identical files.

backend_all_bafcd41.json         : the __all__ list of numpy_backend.py and torch_backend.py at bafcd41, read with ast (AC-15).
feat006_static_docs_bafcd41.json : for tests/acceptance/FEAT-006/test_static_docs.py: the sha256 of the whole file, of every line, the
                                   names of its top-level test functions, the two functions that section 7 removes and the line range
                                   they occupy (AC-16).
"""

import ast
import hashlib
import json
import os
import subprocess

HERE   = os.path.dirname(os.path.abspath(__file__))
ROOT   = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
COMMIT = 'bafcd41'

CHANGED = 'tests/acceptance/FEAT-006/test_static_docs.py'
REMOVED = ['test_ac14_no_file_that_existed_at_69cd74e_differs_from_it_except_the_layers_export_list',
           'test_ac14_the_only_new_python_files_are_in_the_new_package']


def git(*args):
    return subprocess.run(['git'] + list(args), cwd = ROOT, capture_output = True, check = True).stdout


def blob(path):
    return git('show', '{}:{}'.format(COMMIT, path))


def sha(data):
    return hashlib.sha256(data).hexdigest()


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

    data  = blob(CHANGED)
    text  = data.decode('utf-8')
    lines = text.split('\n')
    tree  = ast.parse(text)
    funcs = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
    first, second = (funcs[name] for name in REMOVED)
    assert not first.decorator_list and not second.decorator_list
    assert first.end_lineno < second.lineno and all(not l.strip() for l in lines[first.end_lineno:second.lineno - 1]), 'the two functions are not adjacent'
    start = first.lineno - 1        # 0-based index of the first line of the removed block
    end   = second.end_lineno       # 0-based index after the last line of the removed block
    dump('feat006_static_docs_{}.json'.format(COMMIT), {
        'commit': COMMIT,
        'path': CHANGED,
        'sha256': sha(data),
        'lines': [sha(l.encode('utf-8')) for l in lines],
        'test_names': [n.name for n in tree.body if isinstance(n, ast.FunctionDef) and n.name.startswith('test_')],
        'removed': REMOVED,
        'block_start': start,
        'block_end': end,
    })
    print(len(lists['numpy']), 'backend names;', len(lines), 'lines of', CHANGED, '; removed block', start + 1, '-', end)


if __name__ == '__main__':
    main()
