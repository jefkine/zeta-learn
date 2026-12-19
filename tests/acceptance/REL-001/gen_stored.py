# -*- coding: utf-8 -*-
"""Generator of the stored reference files of REL-001 (AC-05, AC-06). Run from the repo root:

    .venv/bin/python tests/acceptance/REL-001/gen_stored.py

Everything is read from commit 103e62e (the base of this task) through `git ls-tree` and `git show`, never from the working tree, so the output does
not depend on the working tree and running the script twice gives the same JSON. The tests read the JSON files and need no git.

files_103e62e.json         : AC-05: for every file tracked under ztlearn/ at 103e62e: the sha256 of its bytes. For ztlearn/__version__.py also the
                             text of the file, split into lines (key '__version_lines__').
locked_files_103e62e.json  : AC-06: for each of the fourteen locked test files that assert 2.0.0 at 103e62e: the sha256 of the file, of every line,
                             the name and the line range (first_line, last_line, 1-based, inclusive) of the version test, and for every top-level
                             statement its kind, name (functions and classes) and the sha256 of its source segment (decorators included).
"""

import ast
import hashlib
import json
import os
import subprocess

HERE   = os.path.dirname(os.path.abspath(__file__))
ROOT   = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
COMMIT = '103e62e'

# file -> name of its version test
LOCKED = {
    'tests/acceptance/REFAC-004/test_misc.py'                      : 'test_ac28_version_is_2_0_0',
    'tests/acceptance/REFAC-004/carried_refac002/test_model.py'    : 'test_ac30_version',
    'tests/acceptance/REFAC-005/test_backend_and_repo.py'          : 'test_ac21_version_is_unchanged',
    'tests/acceptance/REFAC-006/test_slow.py'                      : 'test_ac23_version_is_unchanged',
    'tests/acceptance/REFAC-007/test_static.py'                    : 'test_ac12_version_is_unchanged',
    'tests/acceptance/REFAC-008/test_static.py'                    : 'test_ac20_version_is_unchanged',
    'tests/acceptance/FEAT-007/test_static_docs.py'                : 'test_ac15_the_version_is_unchanged',
    'tests/acceptance/FEAT-008/test_static_docs.py'                : 'test_ac09_the_version_is_unchanged',
    'tests/acceptance/FEAT-010/test_static_docs.py'                : 'test_ac10_the_version_is_unchanged',
    'tests/acceptance/FEAT-011/test_static_docs.py'                : 'test_ac13_the_version_is_unchanged',
    'tests/acceptance/FEAT-012/test_static_docs.py'                : 'test_ac12_the_version_is_unchanged',
    'tests/acceptance/FEAT-013/test_static_docs.py'                : 'test_ac11_the_version_is_unchanged',
    'tests/acceptance/FEAT-014/test_static_docs.py'                : 'test_ac10_the_version_is_unchanged',
    'tests/acceptance/FEAT-015/test_static_docs.py'                : 'test_ac11_the_version_is_unchanged',
}


def git(*args):
    return subprocess.run(['git'] + list(args), cwd = ROOT, capture_output = True, check = True).stdout


def blob(path):
    return git('show', '{}:{}'.format(COMMIT, path))


def sha(data):
    if isinstance(data, str):
        data = data.encode('utf-8')
    return hashlib.sha256(data).hexdigest()


def dump(name, data):
    with open(os.path.join(HERE, name), 'w') as f:
        json.dump(data, f, indent = 1, sort_keys = True)
        f.write('\n')


def statements(text):
    out = []
    lines = text.split('\n')
    for node in ast.parse(text).body:
        first = min([node.lineno] + [d.lineno for d in getattr(node, 'decorator_list', [])])
        seg   = '\n'.join(lines[first - 1:node.end_lineno])
        out.append([type(node).__name__, getattr(node, 'name', ''), sha(seg), first, node.end_lineno])
    return out


def main():
    names = [n for n in git('ls-tree', '-r', '--name-only', COMMIT, 'ztlearn').decode().split('\n') if n]
    files = {n: sha(blob(n)) for n in names}
    files['__version_lines__'] = blob('ztlearn/__version__.py').decode('utf-8').split('\n')
    dump('files_{}.json'.format(COMMIT), files)

    locked = {}
    for path, test in LOCKED.items():
        data  = blob(path)
        text  = data.decode('utf-8')
        stmts = statements(text)
        mine  = [s for s in stmts if s[1] == test]
        assert len(mine) == 1, (path, test)
        locked[path] = {'sha256'    : sha(data),
                        'lines'     : [sha(l) for l in text.split('\n')],
                        'test'      : test,
                        'first_line': mine[0][3],
                        'last_line' : mine[0][4],
                        'statements': stmts}
    dump('locked_files_{}.json'.format(COMMIT), locked)


if __name__ == '__main__':
    main()
