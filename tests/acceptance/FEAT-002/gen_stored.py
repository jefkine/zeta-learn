# -*- coding: utf-8 -*-
"""Generator of backend_all_cf4503e.json and refac008_cases_cf4503e.json (FEAT-002 AC-13 and AC-14). Run from the repo root:

    .venv/bin/python tests/acceptance/FEAT-002/gen_stored.py

Both files are read from the tree of commit cf4503e through `git show`, so the output does not depend on the working tree and
running the script twice gives byte-identical files.

backend_all_cf4503e.json   : the __all__ list of numpy_backend.py and torch_backend.py at cf4503e (read with ast; torch is not
                             imported).
refac008_cases_cf4503e.json: for every conformance case of tests/acceptance/REFAC-008/test_functions.py at cf4503e, a digest of
                             (function name, arguments, keyword arguments), and the keys of EXCLUDED. AC-14 uses it to show
                             that no existing case changed and that nothing was added to the exclusion list.
"""

import ast
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import tempfile

HERE   = os.path.dirname(os.path.abspath(__file__))
ROOT   = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
COMMIT = 'cf4503e'


def show(path):
    return subprocess.run(['git', 'show', '{}:{}'.format(COMMIT, path)], cwd = ROOT, capture_output = True, text = True, check = True).stdout


def all_list(path):
    tree = ast.parse(show(path))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(getattr(t, 'id', None) == '__all__' for t in node.targets):
            return list(ast.literal_eval(node.value))
    raise RuntimeError('no __all__ in ' + path)


def digest(value):
    """ a stable digest of an argument tree of numpy arrays, lists, tuples, dicts and plain values """
    import numpy as np
    h = hashlib.sha256()

    def feed(v):
        if isinstance(v, np.ndarray):
            h.update('array {} {}|'.format(v.dtype.str, v.shape).encode())
            h.update(np.ascontiguousarray(v).tobytes())
        elif isinstance(v, (list, tuple)):
            h.update('{}[{}|'.format(type(v).__name__, len(v)).encode())
            for item in v:
                feed(item)
        elif isinstance(v, dict):
            for key in sorted(v):
                h.update('key {}|'.format(key).encode())
                feed(v[key])
        else:
            h.update('{}:{!r}|'.format(type(v).__name__, v).encode())
    feed(value)
    return h.hexdigest()


def load_refac008_table():
    with tempfile.TemporaryDirectory() as folder:
        for name in ('test_functions.py', 't8common.py'):
            with open(os.path.join(folder, name), 'w') as f:
                f.write(show('tests/acceptance/REFAC-008/' + name))
        sys.path.insert(0, folder)
        try:
            spec = importlib.util.spec_from_file_location('refac008_functions_at_commit', os.path.join(folder, 'test_functions.py'))
            mod  = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
        finally:
            sys.path.pop(0)
        return mod


def main():
    lists = {'numpy': all_list('ztlearn/backend/numpy_backend.py'), 'torch': all_list('ztlearn/backend/torch_backend.py')}
    assert len(lists['numpy']) == len(lists['torch']) == 112 and sorted(lists['numpy']) == sorted(lists['torch'])
    with open(os.path.join(HERE, 'backend_all_{}.json'.format(COMMIT)), 'w') as f:
        json.dump(lists, f, indent = 1)
        f.write('\n')

    sys.path.insert(0, ROOT)
    mod   = load_refac008_table()
    cases = {}
    for cid, name, args, kwargs in mod.CASES:
        assert cid not in cases, cid
        cases[cid] = {'name': name, 'digest': digest([name, args, kwargs])}
    out = {'cases': cases, 'excluded': sorted(mod.EXCLUDED)}
    with open(os.path.join(HERE, 'refac008_cases_{}.json'.format(COMMIT)), 'w') as f:
        json.dump(out, f, indent = 1, sort_keys = True)
        f.write('\n')
    print(len(lists['numpy']), 'names;', len(cases), 'cases;', len(mod.EXCLUDED), 'excluded')


if __name__ == '__main__':
    main()
