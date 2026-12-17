# -*- coding: utf-8 -*-
"""Generator of the stored reference files of FEAT-012 (AC-05, AC-12, AC-13). Run from the repo root:

    .venv/bin/python tests/acceptance/FEAT-012/gen_stored.py

Everything is read from the tree of commit ae180a0 (the base of this task): digests through `git show`, numerical values by running the library
as it is in that commit (`git archive` of ztlearn/ into a temporary folder, child process with that folder first on the path; the script checks
that ztlearn was imported from there). So the output does not depend on the working tree and running the script twice gives the same JSON.
The expected values of the other criteria (the rotation and the rotated attention) are not stored: the tests compute them from the formulas of
the spec.

layers_ae180a0.json        : AC-05: MultiHeadAttention (2 heads, causal and not) and TransformerBlock (layer and rms norm, causal) built without
                             a rotary argument, every parameter set from f12common.formula_values (layer names att / blk), an input from
                             f12common.formula_input and an incoming gradient from the same formula: the parameter names, the output,
                             attention_weights, the input gradient and every parameter gradient (numpy, float64, manual).
default_ae180a0.json       : AC-05: three GPT configurations (layer norm + learned, rms + sinusoidal, experts + learned), every parameter set from
                             the closed formula: the parameter names, the logits, the loss and every parameter gradient (numpy, float64, manual).
weights_<c>_ae180a0.npz    : AC-05: the file save_weights wrote at ae180a0 for each configuration <c>.
functions_ae180a0.json     : AC-12: the sha256 of the source text of every top-level function of ztlearn/dl/layers/attention/functions.py.
exports_ae180a0.json       : AC-12: the public names (dir, without a leading underscore) of ztlearn.dl.layers, ztlearn.dl.layers.attention and
                             ztlearn.dl.layers.transformer.
backend_all_ae180a0.json   : AC-12: the __all__ list of numpy_backend.py and torch_backend.py (read with ast).
locked_files_ae180a0.json  : AC-13: for the three locked files of spec section 7: sha256 of the file, of every line, the names of its top-level
                             functions, and the line range of the named tests (for FEAT-009 the test that pins
                             the wording of the FEAT-006 test).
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
COMMIT = 'ae180a0'

FEAT005 = 'tests/acceptance/FEAT-005/test_attn_structure.py'
FEAT006 = 'tests/acceptance/FEAT-006/test_structure.py'
FEAT009 = 'tests/acceptance/FEAT-009/test_changed_tests.py'
FILES   = [FEAT005, FEAT006, FEAT009]
NAMED   = {FEAT005: 'test_ac04_constructor_signatures_and_defaults', FEAT006: 'test_ac01_constructor_signatures_and_defaults',
           FEAT009: 'test_ac12_the_structure_file_has_the_same_top_level_functions_and_the_named_test_changed_only_in_two_places'}
FUNCTIONS_PY = 'ztlearn/dl/layers/attention/functions.py'

SIZES   = dict(vocab_size = 5, max_length = 4, embedding_dim = 4, num_layers = 2, num_heads = 2, units = 8)
CASES   = {'layer_learned' : dict(normalization = 'layer', positional = 'learned'),
           'rms_sinusoidal': dict(normalization = 'rms', positional = 'sinusoidal'),
           'experts_learned': dict(normalization = 'layer', positional = 'learned', num_experts = 2)}
BATCH_N = 3
DIM, BUILT, T, N = 8, 6, 5, 2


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
    x = [[(3 * i + 2 * t + 1) % vocab for t in range(length)] for i in range(BATCH_N)]
    y = [[(4 * i + 3 * t + 2) % vocab for t in range(length)] for i in range(BATCH_N)]
    return x, y


def digests():
    lists = {'numpy': all_list('ztlearn/backend/numpy_backend.py'), 'torch': all_list('ztlearn/backend/torch_backend.py')}
    assert len(lists['numpy']) == len(set(lists['numpy'])) and sorted(lists['numpy']) == sorted(lists['torch'])
    dump('backend_all_{}.json'.format(COMMIT), lists)

    text  = blob(FUNCTIONS_PY).decode('utf-8')
    tree  = ast.parse(text)
    funcs = {n.name: sha(ast.get_source_segment(text, n).encode('utf-8')) for n in tree.body if isinstance(n, ast.FunctionDef)}
    assert len(funcs) == 6
    dump('functions_{}.json'.format(COMMIT), funcs)

    record = {}
    for path in FILES:
        data  = blob(path)
        text  = data.decode('utf-8')
        tree  = ast.parse(text)
        fns   = [n for n in tree.body if isinstance(n, ast.FunctionDef)]
        entry = {'sha256': sha(data), 'lines': [sha(l.encode('utf-8')) for l in text.split('\n')], 'functions': [n.name for n in fns]}
        if path in NAMED:
            named = [n for n in fns if n.name == NAMED[path]]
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

    import f12common as common
    from ztlearn import backend as B
    from ztlearn.dl.models import GPT

    def setup():
        B.set_backend('numpy')
        B.set_floatx('float64')
        B.set_differentiation('manual')
        B.seed(1)

    # the layers
    layers = {}
    x = common.formula_input((N, T, DIM), 0.3, 1.5)
    g = common.formula_input((N, T, DIM), 1.1)
    for name, kind, kwargs in [('mha_full', 'mha', dict(causal = False)), ('mha_causal', 'mha', dict(causal = True)),
                               ('block_layer_causal', 'block', dict(causal = True, normalization = 'layer')),
                               ('block_rms_causal', 'block', dict(causal = True, normalization = 'rms'))]:
        setup()
        layer = common.make_mha(2, DIM, BUILT, **kwargs) if kind == 'mha' else common.make_block(2, DIM, BUILT, **kwargs)
        out, dx, grads = common.manual_pass(layer, x, g)
        entry = {'kwargs': kwargs, 'names': [p.name for p in layer.parameters()], 'output': out.tolist(), 'input_gradient': dx.tolist(),
                 'grads': {k: v.tolist() for k, v in grads.items()}}
        entry['attention_weights'] = common.to_np(layer.attention_weights).tolist()
        layers[name] = entry
    with open(os.path.join(out_dir, 'layers_{}.json'.format(COMMIT)), 'w') as f:
        json.dump({'input_shape': [N, T, DIM], 'cases': layers}, f, indent = 1, sort_keys = True)
        f.write('\n')

    # the GPT models
    record = {'sizes': SIZES, 'cases': {}}
    for name, extra in CASES.items():
        setup()
        model = GPT(**dict(SIZES, **extra))
        model.compile(optimizer = common.optimizer())
        common.set_formula(model)
        xs, ys = tokens(SIZES['vocab_size'], SIZES['max_length'])
        logits = common.to_np(model.forward(np.array(xs, dtype = np.int64), training = False))
        loss, grads = common.int_grads(model, xs, ys)
        path = model.save_weights(os.path.join(out_dir, 'weights_{}_{}'.format(name, COMMIT)))
        assert path.endswith('.npz')
        record['cases'][name] = {'kwargs': extra, 'names': [p.name for p in model.parameters()], 'logits': logits.tolist(), 'loss': loss,
                                 'grads': {k: v.tolist() for k, v in grads.items()}}
    with open(os.path.join(out_dir, 'default_{}.json'.format(COMMIT)), 'w') as f:
        json.dump(record, f, indent = 1, sort_keys = True)
        f.write('\n')

    # the names exported by the layer packages
    import importlib
    exports = {}
    for module in ('ztlearn.dl.layers', 'ztlearn.dl.layers.attention', 'ztlearn.dl.layers.transformer'):
        exports[module] = sorted(n for n in dir(importlib.import_module(module)) if not n.startswith('_'))
    with open(os.path.join(out_dir, 'exports_{}.json'.format(COMMIT)), 'w') as f:
        json.dump(exports, f, indent = 1, sort_keys = True)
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
    print(n_all, 'backend names; layers, default, weights, function and digest files written for', COMMIT)


if __name__ == '__main__':
    main()
