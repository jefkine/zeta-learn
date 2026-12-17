# -*- coding: utf-8 -*-
"""Generator of the stored reference files of FEAT-010 (AC-03, AC-10, AC-11). Run from the repo root:

    .venv/bin/python tests/acceptance/FEAT-010/gen_stored.py

Everything is read from the tree of commit f30bf15 (the base of this task): digests through `git show`, numerical values by running the library as it is in that commit (`git archive` of ztlearn/ into a temporary
folder, child processes with that folder first on the path; the script checks that ztlearn was imported from there). So the output does not depend
on the working tree and running the script twice gives the same JSON (the .npz files hold the same arrays).

default_f30bf15.json      : AC-03: for two default GPT configurations (num_experts not given), every parameter set from the closed formula
                            f10common.formula_values: the parameter names, the logits, the loss and every parameter gradient (numpy, float64,
                            manual). The logits are also those that the stored weight file gives.
weights_<c>_f30bf15.npz   : AC-03: the file save_weights wrote at f30bf15 for each configuration <c>.
backend_all_f30bf15.json  : AC-10: the __all__ list of numpy_backend.py and torch_backend.py (read with ast).
structure_f30bf15.json    : AC-11: sha256 of every line of tests/acceptance/FEAT-007/test_structure.py, the line range of the test that
                            section 7 changes and the names of its top-level functions.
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
COMMIT = 'f30bf15'

STRUCTURE  = 'tests/acceptance/FEAT-007/test_structure.py'
NAMED_TEST = 'test_ac01_the_constructor_signature_and_defaults_are_those_of_section_4'

SIZES   = dict(vocab_size = 5, max_length = 4, embedding_dim = 4, num_layers = 2, num_heads = 2, units = 8)
CASES   = {'layer_learned': dict(normalization = 'layer', positional = 'learned'),
           'rms_sinusoidal': dict(normalization = 'rms', positional = 'sinusoidal')}
BATCH_N = 3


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


def tokens(vocab, length):
    """ the fixed inputs and labels (closed formulas) """
    x = [[(3 * i + 2 * t + 1) % vocab for t in range(length)] for i in range(BATCH_N)]
    y = [[(4 * i + 3 * t + 2) % vocab for t in range(length)] for i in range(BATCH_N)]
    return x, y


def digests():
    lists = {'numpy': all_list('ztlearn/backend/numpy_backend.py'), 'torch': all_list('ztlearn/backend/torch_backend.py')}
    assert len(lists['numpy']) == len(set(lists['numpy'])) and sorted(lists['numpy']) == sorted(lists['torch'])
    dump('backend_all_{}.json'.format(COMMIT), lists)

    data  = blob(STRUCTURE)
    text  = data.decode('utf-8')
    tree  = ast.parse(text)
    funcs = [n for n in tree.body if isinstance(n, ast.FunctionDef)]
    named = [n for n in funcs if n.name == NAMED_TEST]
    assert len(named) == 1
    first = min([named[0].lineno] + [d.lineno for d in named[0].decorator_list])
    dump('structure_{}.json'.format(COMMIT), {
        'path': STRUCTURE, 'sha256': sha(data), 'lines': [sha(l.encode('utf-8')) for l in text.split('\n')],
        'test': {'name': NAMED_TEST, 'first_line': first, 'last_line': named[0].end_lineno}, 'functions': [n.name for n in funcs]})
    return len(lists['numpy'])


def compute(source, out_dir):
    """ child process: ztlearn is imported from `source` (the tree of the commit) """
    sys.path.insert(0, HERE)
    import numpy as np
    import ztlearn
    assert os.path.abspath(ztlearn.__file__).startswith(os.path.abspath(source)), ztlearn.__file__

    import f10common as common
    from ztlearn import backend as B
    from ztlearn.dl.models import GPT

    record = {'sizes': SIZES, 'cases': {}}
    for name, extra in CASES.items():
        B.set_backend('numpy')
        B.set_floatx('float64')
        B.set_differentiation('manual')
        B.seed(1)
        model = GPT(**dict(SIZES, **extra))
        model.compile(optimizer = common.optimizer())
        common.set_formula(model)
        x, y = tokens(SIZES['vocab_size'], SIZES['max_length'])
        logits = common.to_np(model.forward(np.array(x, dtype = np.int64), training = False))
        loss, grads = common.int_grads(model, x, y)
        path = model.save_weights(os.path.join(out_dir, 'weights_{}_{}'.format(name, COMMIT)))
        assert path.endswith('.npz')
        record['cases'][name] = {'kwargs': extra, 'names': [p.name for p in model.parameters()], 'logits': logits.tolist(), 'loss': loss,
                                 'grads': {k: v.tolist() for k, v in grads.items()}}
    with open(os.path.join(out_dir, 'default_{}.json'.format(COMMIT)), 'w') as f:
        json.dump(record, f, indent = 1, sort_keys = True)
        f.write('\n')


def main():
    if len(sys.argv) == 4 and sys.argv[1] == '--compute':
        compute(sys.argv[2], sys.argv[3])
        return
    n_all = digests()
    with tempfile.TemporaryDirectory() as tmp:
        source = os.path.join(tmp, 'tree')
        os.makedirs(source)
        archive = subprocess.run(['git', 'archive', COMMIT, 'ztlearn'], cwd = ROOT, capture_output = True, check = True).stdout
        subprocess.run(['tar', '-x', '-C', source], input = archive, check = True)
        env = dict(os.environ, PYTHONPATH = source, PYTHONHASHSEED = '0')
        env.pop('ZTLEARN_BACKEND', None)
        env.pop('ZTLEARN_DIFF', None)
        subprocess.run([sys.executable, os.path.abspath(__file__), '--compute', source, HERE], cwd = tmp, env = env, check = True)
    print(n_all, 'backend names; default, weights and digest files written for', COMMIT)


if __name__ == '__main__':
    main()
