# -*- coding: utf-8 -*-
"""Generator of the stored reference files of FEAT-011 (AC-05, AC-07, AC-13, AC-14). Run from the repo root:

    .venv/bin/python tests/acceptance/FEAT-011/gen_stored.py

Everything is read from the tree of commit c42e7ff (the base of this task): digests through `git show`, numerical values by running the library as it is in that commit (`git archive` of ztlearn/ into a temporary
folder, child process with that folder first on the path; the script checks that ztlearn was imported from there). So the output does not depend
on the working tree and running the script twice gives the same JSON (the .npz files hold the same arrays). The expected values of the other
criteria (the forward y = x @ E^T and the gradient of the shared matrix) are not stored: the tests compute them from the formulas of the spec.

embedding_c42e7ff.json     : AC-05: a model Embedding(7, 4, input_length = 5), Flatten, Dense(3) with every parameter set from the closed formula
                             f11common.formula_values: the parameter names, the output of the Embedding layer, the output of the model, the loss
                             and every parameter gradient of one batch (numpy, float64, manual), and the gradient that Embedding.backward sets for
                             a closed-formula incoming gradient, with the gradient it returns.
default_c42e7ff.json       : AC-07: for three default GPT configurations (tie_weights not given at that commit), every parameter set from the closed
                             formula: the parameter names, the logits, the loss and every parameter gradient (numpy, float64, manual).
weights_<c>_c42e7ff.npz    : AC-07: the file save_weights wrote at c42e7ff for each configuration <c>; the logits above are also those that it gives.
backend_all_c42e7ff.json   : AC-13: the __all__ list of numpy_backend.py and torch_backend.py (read with ast).
locked_files_c42e7ff.json  : AC-14: for the four locked files of spec section 7: sha256 of the file, of every line, the names of its top-level
                             functions, and for the two named tests the line range.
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
COMMIT = 'c42e7ff'

FLOAT_CASES   = 'tests/acceptance/REFAC-004/test_float_type.py'
GUARD_CASES   = 'tests/acceptance/REFAC-006/a6common.py'
STRUCTURE     = 'tests/acceptance/FEAT-007/test_structure.py'
CHANGED       = 'tests/acceptance/FEAT-010/test_changed_tests.py'
NAMED_STRUCT  = 'test_ac01_the_constructor_signature_and_defaults_are_those_of_section_4'
NAMED_CHANGED = 'test_ac11_the_named_test_names_the_two_arguments_and_feat_010_and_keeps_its_checks'
FILES         = [FLOAT_CASES, GUARD_CASES, STRUCTURE, CHANGED]
NAMED         = {STRUCTURE: NAMED_STRUCT, CHANGED: NAMED_CHANGED}

SIZES   = dict(vocab_size = 5, max_length = 4, embedding_dim = 4, num_layers = 2, num_heads = 2, units = 8)
CASES   = {'layer_learned' : dict(normalization = 'layer', positional = 'learned'),
           'rms_sinusoidal': dict(normalization = 'rms', positional = 'sinusoidal'),
           'experts_layer' : dict(normalization = 'layer', positional = 'learned', num_experts = 2)}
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

    record = {}
    for path in FILES:
        data  = blob(path)
        text  = data.decode('utf-8')
        tree  = ast.parse(text)
        funcs = [n for n in tree.body if isinstance(n, ast.FunctionDef)]
        entry = {'sha256': sha(data), 'lines': [sha(l.encode('utf-8')) for l in text.split('\n')], 'functions': [n.name for n in funcs]}
        if path in NAMED:
            named = [n for n in funcs if n.name == NAMED[path]]
            assert len(named) == 1
            first = min([named[0].lineno] + [d.lineno for d in named[0].decorator_list])
            entry['test'] = {'name': NAMED[path], 'first_line': first, 'last_line': named[0].end_lineno}
        record[path] = entry
    dump('locked_files_{}.json'.format(COMMIT), record)
    return len(lists['numpy'])


def compute(source, out_dir):
    """ child process: ztlearn is imported from `source` (the tree of the commit) """
    sys.path.insert(0, HERE)
    import numpy as np
    import ztlearn
    assert os.path.abspath(ztlearn.__file__).startswith(os.path.abspath(source)), ztlearn.__file__

    import f11common as common
    from ztlearn import backend as B
    from ztlearn.dl.layers import Embedding, Flatten, Dense
    from ztlearn.dl.models import GPT, Sequential

    # the default GPT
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

    # the Embedding layer and a small model around it
    B.set_backend('numpy')
    B.set_floatx('float64')
    B.set_differentiation('manual')
    B.seed(1)
    model = Sequential()
    model.add(Embedding(common.V, common.D, input_length = common.T))
    model.add(Flatten())
    model.add(Dense(3))
    model.compile(loss = 'mean_squared_error', optimizer = common.optimizer())
    common.set_formula(model)
    x = common.small_tokens()
    y = np.array([[0.1 * (((i + 1) * (j + 2)) % 5) for j in range(3)] for i in range(common.N)])
    emb = model.layers[0]
    emb_out = common.to_np(emb.forward(x, True))
    g_in    = common.small_gradient(common.N, common.T, common.D)
    back    = common.to_np(emb.backward(B.asarray(g_in, dtype = 'float64')))
    layer_grad = common.to_np(emb.weights.grad)
    emb.weights.grad = None
    logits = common.to_np(model.forward(x, training = False))
    loss, grads = common.engine_grads(model, x, y)
    entry = {'tokens': x.tolist(), 'targets': y.tolist(), 'names': [p.name for p in model.parameters()], 'embedding_output': emb_out.tolist(),
             'logits': logits.tolist(), 'loss': loss, 'grads': {k: v.tolist() for k, v in grads.items()},
             'layer_gradient': layer_grad.tolist(), 'layer_returned_shape': list(back.shape), 'layer_returned_abs_sum': float(np.abs(back).sum())}
    with open(os.path.join(out_dir, 'embedding_{}.json'.format(COMMIT)), 'w') as f:
        json.dump(entry, f, indent = 1, sort_keys = True)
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
    print(n_all, 'backend names; embedding, default, weights and digest files written for', COMMIT)


if __name__ == '__main__':
    main()
