# -*- coding: utf-8 -*-
"""Generator of the stored reference files of FEAT-013 (AC-04, AC-11, AC-12). Run from the repo root:

    .venv/bin/python tests/acceptance/FEAT-013/gen_stored.py

Everything is read from the tree of commit 60c0b41 (the base of this task): digests through `git show`, numerical values by running the library
as it is in that commit (`git archive` of ztlearn/ into a temporary folder, child process with that folder first on the path; the script checks
that ztlearn was imported from there). So the output does not depend on the working tree and running the script twice gives the same JSON.
The expected values of the incremental mode are not stored: the tests compute them as the rows of a full pass (spec FR-02).

layers_60c0b41.json        : AC-04: MultiHeadAttention (2 heads, causal, rotary off and on), PositionalEmbedding(6) and PositionalEncoding built as
                             f13common.make_mha / make_pos build them, every parameter set from f13common.formula_values (layer names att /
                             pos), an input from f13common.formula_input and an incoming gradient from the same formula: the parameter names, the
                             output, attention_weights (attention layers), the input gradient and every parameter gradient (numpy, float64, manual).
default_60c0b41.json       : AC-04: four GPT configurations (learned, sinusoidal + rms, rotary, rotary + experts + tie_weights), every parameter set
                             from the closed formula: the parameter names, the logits, the loss, every parameter gradient (numpy, float64, manual)
                             and the array names of the file save_weights writes.
functions_60c0b41.json     : AC-11: the results of the nine top-level functions of ztlearn/dl/layers/attention/functions.py (swap_last_axes,
                             causal_mask, masked_softmax, attend, attend_backward, scale_of, rotary_tables, rotate_pairs, rotate_pairs_back) for
                             fixed inputs from the closed formulas, with the calls as they are written at 60c0b41 (numpy, float64).
decisions_60c0b41.json     : AC-11: the sha256 of ztlearn/dl/models/decisions.py.
backend_all_60c0b41.json   : AC-11: the __all__ list of numpy_backend.py and torch_backend.py (read with ast).
locked_file_60c0b41.json   : AC-12: for tests/acceptance/FEAT-007/test_generate_greedy.py: sha256 of the file, of every line, the names of its
                             top-level functions, and the line range of the named test (the one that compares inspect.signature(model.generate)).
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
COMMIT = '60c0b41'

LOCKED = 'tests/acceptance/FEAT-007/test_generate_greedy.py'
NAMED  = 'test_ac05_section_5_rows_about_generate'
DECISIONS_PY = 'ztlearn/dl/models/decisions.py'

SIZES   = dict(vocab_size = 5, max_length = 4, embedding_dim = 4, num_layers = 2, num_heads = 2, units = 8)
CASES   = {'learned'             : dict(positional = 'learned'),
           'sinusoidal_rms'      : dict(positional = 'sinusoidal', normalization = 'rms'),
           'rotary'              : dict(positional = 'rotary'),
           'rotary_experts_tied' : dict(positional = 'rotary', num_experts = 2, expert_top_k = 1, tie_weights = True)}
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

    dump('decisions_{}.json'.format(COMMIT), {'path': DECISIONS_PY, 'sha256': sha(blob(DECISIONS_PY))})

    data  = blob(LOCKED)
    text  = data.decode('utf-8')
    tree  = ast.parse(text)
    fns   = [n for n in tree.body if isinstance(n, ast.FunctionDef)]
    named = [n for n in fns if n.name == NAMED]
    assert len(named) == 1
    first = min([named[0].lineno] + [d.lineno for d in named[0].decorator_list])
    dump('locked_file_{}.json'.format(COMMIT), {'path': LOCKED, 'sha256': sha(data), 'lines': [sha(l.encode('utf-8')) for l in text.split('\n')],
                                                'functions': [n.name for n in fns],
                                                'test': {'name': NAMED, 'first_line': first, 'last_line': named[0].end_lineno}})
    return len(lists['numpy'])


def compute(source, out_dir):
    """ child process: ztlearn is imported from `source` (the tree of the commit) """
    sys.path.insert(0, HERE)
    import numpy as np
    import ztlearn
    assert os.path.abspath(ztlearn.__file__).startswith(os.path.abspath(source)), ztlearn.__file__

    import f13common as common
    from ztlearn import backend as B
    from ztlearn.dl.models import GPT
    from ztlearn.dl.layers.attention import functions as F

    def setup():
        B.set_backend('numpy')
        B.set_floatx('float64')
        B.set_differentiation('manual')
        B.seed(1)

    # the layers
    layers = {}
    x = common.formula_input((N, T, DIM), 0.3, 1.5)
    g = common.formula_input((N, T, DIM), 1.1)
    for name, build in [('mha_causal', lambda: common.make_mha(2, DIM, BUILT, causal = True, rotary = False)),
                        ('mha_rotary_causal', lambda: common.make_mha(2, DIM, BUILT, causal = True, rotary = True)),
                        ('posemb', lambda: common.make_pos('learned', DIM, 6, 4)),
                        ('posenc', lambda: common.make_pos('sinusoidal', DIM, 6, 4))]:
        setup()
        layer = build()
        out, dx, grads = common.manual_pass(layer, x, g)
        entry = {'names': [p.name for p in layer.parameters()], 'output': out.tolist(), 'input_gradient': dx.tolist(),
                 'grads': {k: (None if v is None else v.tolist()) for k, v in grads.items()}}
        if name.startswith('mha'):
            entry['attention_weights'] = common.to_np(layer.attention_weights).tolist()
        layers[name] = entry
    with open(os.path.join(out_dir, 'layers_{}.json'.format(COMMIT)), 'w') as f:
        json.dump({'input_shape': [N, T, DIM], 'cases': layers}, f, indent = 1, sort_keys = True)
        f.write('\n')

    # the GPT models
    import tempfile as tf
    record = {'sizes': SIZES, 'cases': {}}
    for name, extra in CASES.items():
        setup()
        model = GPT(**dict(SIZES, **extra))
        model.compile(optimizer = common.optimizer())
        common.set_formula(model)
        xs, ys = tokens(SIZES['vocab_size'], SIZES['max_length'])
        logits = common.to_np(model.forward(np.array(xs, dtype = np.int64), training = False))
        loss, grads = common.int_grads(model, xs, ys)
        with tf.TemporaryDirectory() as tmp:
            path = model.save_weights(os.path.join(tmp, 'w'))
            with np.load(path, allow_pickle = False) as saved:
                keys = sorted(saved.files)
        record['cases'][name] = {'kwargs': extra, 'names': [p.name for p in model.parameters()], 'logits': logits.tolist(), 'loss': loss,
                                 'grads': {k: v.tolist() for k, v in grads.items()}, 'weight_keys': keys}
    with open(os.path.join(out_dir, 'default_{}.json'.format(COMMIT)), 'w') as f:
        json.dump(record, f, indent = 1, sort_keys = True)
        f.write('\n')

    # the functions of attention/functions.py, with the calls of 60c0b41
    setup()
    q  = B.asarray(common.formula_input((2, 2, 4, 4), 0.2), dtype = 'float64')
    k  = B.asarray(common.formula_input((2, 2, 4, 4), 1.3), dtype = 'float64')
    v  = B.asarray(common.formula_input((2, 2, 4, 4), 2.1), dtype = 'float64')
    gr = B.asarray(common.formula_input((2, 2, 4, 4), 0.9), dtype = 'float64')
    s  = B.asarray(common.formula_input((2, 2, 4, 4), 0.5, 2.0), dtype = 'float64')
    m  = F.causal_mask(4, 'float64')
    swp_in = B.asarray(common.formula_input((2, 3, 4), 0.7), dtype = 'float64')
    out_plain, w_plain   = F.attend(q, k, v)
    out_mask, w_mask     = F.attend(q, k, v, m)
    cos, sin = F.rotary_tables(6, 4, 'float64')
    x5 = B.asarray(common.formula_input((2, 2, 5, 4), 0.4), dtype = 'float64')
    cos5, sin5 = cos[:5], sin[:5]
    fns = {
        'swap_last_axes'     : {'input': swp_in, 'result': F.swap_last_axes(swp_in)},
        'causal_mask'        : {'result': m},
        'masked_softmax_none': {'input': s, 'result': F.masked_softmax(s)},
        'masked_softmax_mask': {'input': s, 'result': F.masked_softmax(s, m)},
        'attend_none'        : {'output': out_plain, 'weights': w_plain},
        'attend_mask'        : {'output': out_mask, 'weights': w_mask},
        'attend_backward'    : dict(zip(('query', 'key', 'value'), F.attend_backward(gr, q, k, v, w_mask))),
        'rotary_tables'      : {'cos': cos, 'sin': sin},
        'rotate_pairs'       : {'result': F.rotate_pairs(x5, cos5, sin5)},
        'rotate_pairs_back'  : {'result': F.rotate_pairs_back(x5, cos5, sin5)},
    }
    flat = {name: {key: common.to_np(val).tolist() for key, val in entry.items()} for name, entry in fns.items()}
    flat['scale_of'] = {'result': float(F.scale_of(q))}
    flat['causal_mask_float32_dtype'] = {'result': common.to_np(F.causal_mask(3, 'float32')).dtype.name}
    with open(os.path.join(out_dir, 'functions_{}.json'.format(COMMIT)), 'w') as f:
        json.dump(flat, f, indent = 1, sort_keys = True)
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
    print(n_all, 'backend names; layers, default, functions and digest files written for', COMMIT)


if __name__ == '__main__':
    main()
