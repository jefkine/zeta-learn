# -*- coding: utf-8 -*-
"""Generator of the stored reference files of FEAT-009 (AC-08, AC-10, AC-11, AC-12). Run from the repo root:

    .venv/bin/python tests/acceptance/FEAT-009/gen_stored.py

Everything is read from the tree of commit 5acfb2a: the digests through `git show`, the numerical values by running the library as it is in that
commit (`git archive` of ztlearn/ into a temporary folder, a child process with that folder first on the path, which checks that ztlearn was
imported from there). So the output does not depend on the working tree (in particular not on the three locked test files that section 7 lets this
task change, nor on the implementation of this task), and running the script twice gives byte-identical files.

block_5acfb2a.json        : AC-08: for TransformerBlock(2) and a causal RMS variant, with every parameter set from a closed formula
                            (f9common.formula_values): the sublayer names and classes, the parameter names and shapes, the output and the
                            gradients of one forward / backward pass (numpy, float64, manual); and the values the initializers draw for
                            TransformerBlock(2) added to a Sequential after B.seed(123).
gpt_5acfb2a.npz           : AC-10: the weight file save_weights wrote for a small GPT whose parameters are set from the formula.
gpt_5acfb2a.json          : AC-10: the logits of that GPT on fixed tokens and its greedy continuation.
init_digests_5acfb2a.json : AC-11: sha256 of every line of ztlearn/dl/layers/__init__.py and ztlearn/dl/layers/transformer/__init__.py.
backend_all_5acfb2a.json  : AC-11: the __all__ list of numpy_backend.py and torch_backend.py (read with ast).
locked_files_5acfb2a.json : AC-12: for the four locked test files of section 7, the sha256 of the whole file and of every line; for
                            the two FEAT-006 files (test_structure.py, test_changed_tests.py) also the line range of the test that
                            section 7 changes and the names of its top-level functions.
"""

import ast
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile

HERE   = os.path.dirname(os.path.abspath(__file__))
ROOT   = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
COMMIT = '5acfb2a'

GUARDS      = ['tests/acceptance/REFAC-004/test_float_type.py', 'tests/acceptance/REFAC-006/a6common.py']
STRUCTURE   = 'tests/acceptance/FEAT-006/test_structure.py'
NAMED_TEST  = 'test_ac01_constructor_signatures_and_defaults'
CHANGED     = 'tests/acceptance/FEAT-006/test_changed_tests.py'
CHANGED_TEST = 'test_ac15_every_inserted_line_names_feat_006_or_one_of_the_four_classes'
INITS       = ['ztlearn/dl/layers/__init__.py', 'ztlearn/dl/layers/transformer/__init__.py']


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


def digests():
    dump('init_digests_{}.json'.format(COMMIT), {path: line_digests(blob(path)) for path in INITS})

    lists = {'numpy': all_list('ztlearn/backend/numpy_backend.py'), 'torch': all_list('ztlearn/backend/torch_backend.py')}
    assert len(lists['numpy']) == len(set(lists['numpy'])) and sorted(lists['numpy']) == sorted(lists['torch'])
    dump('backend_all_{}.json'.format(COMMIT), lists)

    locked = {}
    for path in GUARDS + [STRUCTURE, CHANGED]:
        data = blob(path)
        locked[path] = {'sha256': sha(data), 'lines': line_digests(data)}
    for path, test in ((STRUCTURE, NAMED_TEST), (CHANGED, CHANGED_TEST)):
        tree = ast.parse(blob(path).decode('utf-8'))
        funcs = [n for n in tree.body if isinstance(n, ast.FunctionDef)]
        named = [n for n in funcs if n.name == test]
        assert len(named) == 1
        # a decorator line belongs to the test (the parametrize line of the changed test): the range starts at the first decorator
        first = min([named[0].lineno] + [d.lineno for d in named[0].decorator_list])
        locked[path]['test'] = {'name': test, 'first_line': first, 'last_line': named[0].end_lineno}
        locked[path]['functions'] = [n.name for n in funcs]
    dump('locked_files_{}.json'.format(COMMIT), locked)
    return len(lists['numpy']), len(locked)


def compute(source, out_dir):
    """ child process: ztlearn is imported from `source` (the tree of the commit) """
    sys.path.insert(0, HERE)
    import numpy as np
    import ztlearn
    assert os.path.abspath(ztlearn.__file__).startswith(os.path.abspath(source)), ztlearn.__file__

    import f9common as common
    from ztlearn import backend as B

    record = {name: common.block_record(name) for name in common.BLOCK_CASES}
    record['seeded_init'] = common.seeded_init_record()
    dump_path = os.path.join(out_dir, 'block_{}.json'.format(COMMIT))
    with open(dump_path, 'w') as f:
        json.dump(record, f, indent = 1, sort_keys = True)
        f.write('\n')

    B.set_backend('numpy')
    B.set_floatx('float64')
    B.set_differentiation('manual')
    model  = common.gpt_model()
    model.save_weights(os.path.join(out_dir, 'gpt_{}'.format(COMMIT)))
    tokens = common.gpt_tokens()
    logits = common.to_np(model.predict(tokens))
    greedy = model.generate(tokens[:, :3], 5, temperature = 0)
    with open(os.path.join(out_dir, 'gpt_{}.json'.format(COMMIT)), 'w') as f:
        json.dump({'logits': logits.tolist(), 'greedy': np.asarray(greedy).tolist(), 'parameters': [p.name for p in model.parameters()]}, f, indent = 1, sort_keys = True)
        f.write('\n')


def main():
    if len(sys.argv) == 4 and sys.argv[1] == '--compute':
        compute(sys.argv[2], sys.argv[3])
        return
    n_all, n_locked = digests()
    with tempfile.TemporaryDirectory() as tmp:
        source = os.path.join(tmp, 'tree')
        os.makedirs(source)
        archive = subprocess.run(['git', 'archive', COMMIT, 'ztlearn'], cwd = ROOT, capture_output = True, check = True).stdout
        subprocess.run(['tar', '-x', '-C', source], input = archive, check = True)
        env = dict(os.environ, PYTHONPATH = source, PYTHONHASHSEED = '0')
        env.pop('ZTLEARN_BACKEND', None)
        env.pop('ZTLEARN_DIFF', None)
        subprocess.run([sys.executable, os.path.abspath(__file__), '--compute', source, HERE], cwd = tmp, env = env, check = True)
    print(n_all, 'backend names;', n_locked, 'locked files; block, gpt and digest files written for', COMMIT)


if __name__ == '__main__':
    main()
