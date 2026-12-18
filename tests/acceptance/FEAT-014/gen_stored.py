# -*- coding: utf-8 -*-
"""Generator of the stored reference files of FEAT-014 (AC-09, AC-11). Run from the repo root:

    .venv/bin/python tests/acceptance/FEAT-014/gen_stored.py

Everything is read from the tree of commit 6b848b0 (the base of this task): digests through `git show`, numerical values by running the library
as it is in that commit (`git archive` of ztlearn/ into a temporary folder, child process with that folder first on the path; the script checks
that ztlearn was imported from there). So the output does not depend on the working tree and running the script twice gives the same JSON.

files_6b848b0.json         : AC-09: the sha256 of the five files the spec says are unchanged (attention/functions.py, attention/multihead.py,
                             transformer/block.py, layers/base.py, layers/containers.py).
backend_all_6b848b0.json   : AC-09: the __all__ list of numpy_backend.py and torch_backend.py (read with ast).
layers_6b848b0.json        : AC-09: MultiHeadAttention (plain, causal, rotary and causal) and TransformerBlock (layer norm causal, rms rotary
                             causal, non-causal with 4 heads and 12 units) built as f14common.build_single builds them, every parameter set from
                             f14common.formula_values, an input and an incoming gradient from f14common.formula_input: the parameter names, the
                             output, the input gradient, every parameter gradient and (attention layers) attention_weights (numpy, float64, manual).
default_6b848b0.json       : AC-09: four GPT configurations (learned, sinusoidal + rms, rotary, rotary + experts + tie_weights), every parameter set
                             from the closed formula: the parameter names, the logits, the loss, every parameter gradient (numpy, float64, manual)
                             and the array names of the file save_weights writes.
locked_files_6b848b0.json  : AC-11: for tests/acceptance/REFAC-004/test_float_type.py and tests/acceptance/REFAC-006/a6common.py: sha256 of the file,
                             of every line, and the names of its top-level functions; the same for tests/acceptance/FEAT-012/test_static_docs.py
                             plus the line range of the one test that may change ('test': name, first_line, last_line).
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
COMMIT = '6b848b0'

UNCHANGED = ['ztlearn/dl/layers/attention/functions.py', 'ztlearn/dl/layers/attention/multihead.py', 'ztlearn/dl/layers/transformer/block.py',
             'ztlearn/dl/layers/base.py', 'ztlearn/dl/layers/containers.py']
LOCKED    = ['tests/acceptance/REFAC-004/test_float_type.py', 'tests/acceptance/REFAC-006/a6common.py']
CHANGED   = {'tests/acceptance/FEAT-012/test_static_docs.py': 'test_ac12_the_layer_packages_export_the_names_of_ae180a0'}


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


def digests():
    lists = {'numpy': all_list('ztlearn/backend/numpy_backend.py'), 'torch': all_list('ztlearn/backend/torch_backend.py')}
    assert len(lists['numpy']) == len(set(lists['numpy'])) and sorted(lists['numpy']) == sorted(lists['torch'])
    dump('backend_all_{}.json'.format(COMMIT), lists)
    dump('files_{}.json'.format(COMMIT), {p: sha(blob(p)) for p in UNCHANGED})

    record = {}
    for path in LOCKED + sorted(CHANGED):
        data = blob(path)
        text = data.decode('utf-8')
        fns  = [n.name for n in ast.parse(text).body if isinstance(n, ast.FunctionDef)]
        record[path] = {'sha256': sha(data), 'lines': [sha(l.encode('utf-8')) for l in text.split('\n')], 'functions': fns}
        if path in CHANGED:
            node = [n for n in ast.parse(text).body if isinstance(n, ast.FunctionDef) and n.name == CHANGED[path]][0]
            record[path]['test'] = {'name': node.name, 'first_line': node.lineno, 'last_line': node.end_lineno}
    dump('locked_files_{}.json'.format(COMMIT), record)
    return len(lists['numpy'])


def compute(source, out_dir):
    """ child process: ztlearn is imported from `source` (the tree of the commit) """
    sys.path.insert(0, HERE)
    import numpy as np
    import ztlearn
    assert os.path.abspath(ztlearn.__file__).startswith(os.path.abspath(source)), ztlearn.__file__

    import f14common as common
    from ztlearn import backend as B
    from ztlearn.dl.models import GPT

    def setup():
        B.set_backend('numpy')
        B.set_floatx('float64')
        B.set_differentiation('manual')
        B.seed(1)

    layers = {}
    x = common.formula_input((common.LAYER_N, common.LAYER_T, common.LAYER_D), 0.3, 1.5)
    g = common.formula_input((common.LAYER_N, common.LAYER_T, common.LAYER_D), 1.1)
    for case in common.LAYER_CASES:
        setup()
        layer = common.build_single(case)
        out, dx, grads = common.single_pass(layer, x, g)
        entry = {'names': [p.name for p in layer.parameters()], 'output': out.tolist(), 'input_gradient': dx.tolist(),
                 'grads': {k: (None if v is None else v.tolist()) for k, v in grads.items()}}
        if hasattr(layer, 'attention_weights'):
            entry['attention_weights'] = common.to_np(layer.attention_weights).tolist()
        layers[case] = entry
    with open(os.path.join(out_dir, 'layers_{}.json'.format(common.COMMIT)), 'w') as f:
        json.dump({'input_shape': list(x.shape), 'cases': layers}, f, indent = 1, sort_keys = True)
        f.write('\n')

    record = {'sizes': common.GPT_SIZES, 'cases': {}}
    for name, extra in common.GPT_CASES.items():
        setup()
        model = GPT(**dict(common.GPT_SIZES, **extra))
        model.compile(optimizer = common.optimizer())
        common.set_formula(model)
        xs, ys = common.gpt_tokens(common.GPT_SIZES['vocab_size'], common.GPT_SIZES['max_length'])
        logits = common.to_np(model.forward(np.array(xs, dtype = np.int64), training = False))
        loss, grads = common.int_grads(model, xs, ys)
        with tempfile.TemporaryDirectory() as tmp:
            path = model.save_weights(os.path.join(tmp, 'w'))
            with np.load(path, allow_pickle = False) as saved:
                keys = sorted(saved.files)
        record['cases'][name] = {'kwargs': extra, 'names': [p.name for p in model.parameters()], 'logits': logits.tolist(), 'loss': loss,
                                 'grads': {k: v.tolist() for k, v in grads.items()}, 'weight_keys': keys}
    with open(os.path.join(out_dir, 'default_{}.json'.format(common.COMMIT)), 'w') as f:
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
    print(n_all, 'backend names; files, layers, default, backend_all and locked_files written for', COMMIT)


if __name__ == '__main__':
    main()
