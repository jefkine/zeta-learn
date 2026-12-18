# -*- coding: utf-8 -*-
"""Generator of the stored reference files of FEAT-015 (AC-10, AC-12). Run from the repo root:

    .venv/bin/python tests/acceptance/FEAT-015/gen_stored.py

Everything is read from the tree of commit 5182212 (the base of this task): digests and lists through `git show`, numerical values by running the
library as it is in that commit (`git archive` of ztlearn/ into a temporary folder, child process with that folder first on the path; the script
checks that ztlearn was imported from there). So the output does not depend on the working tree and running the script twice gives the same JSON.

files_5182212.json         : AC-10: the sha256 of every layer file of ztlearn/dl/layers/attention/ and ztlearn/dl/layers/transformer/ that existed at
                             5182212 (the __init__.py files are not among them: they gain lines) and of gpt.py, decisions.py, sequential.py and
                             trainer.py of ztlearn/dl/models/.
backend_all_5182212.json   : AC-10: the __all__ list of numpy_backend.py and torch_backend.py (read with ast).
exports_5182212.json       : AC-10: the public names (dir) of ztlearn.dl.layers, ztlearn.dl.layers.transformer, ztlearn.dl.models and the __all__ of
                             ztlearn.utils at 5182212, so that the test can say that nothing was removed (names added later are tolerated).
layers_5182212.json        : AC-10: TransformerBlock (layer norm causal; rms non-causal with 4 heads and 12 units), DecoderBlock (layer norm causal;
                             rms non-causal with 4 heads, 12 units and relu) and CrossAttention (2 heads) built as f15common.build_stored_layer builds
                             them, every parameter set from f15common.formula_values, inputs and an incoming gradient from f15common.formula_input:
                             the parameter names, the output, the input gradient(s) and every parameter gradient (numpy, float64, manual).
default_5182212.json       : AC-10: four GPT configurations (learned, sinusoidal + rms, rotary, rotary + experts + tie_weights), every parameter set
                             from the closed formula: the parameter names, the logits, the loss, every parameter gradient (numpy, float64, manual),
                             the array names of the file save_weights writes, and the tokens of greedy generate (no sampled text is stored).
tokenizer_5182212.json     : AC-10: the results of CharTokenizer (chars, encode, decode, the error type for an unknown character), next_token_pairs
                             (several windows and steps, the error types) and perplexity (values and error types) on fixed inputs.
locked_files_5182212.json  : AC-12: for tests/acceptance/REFAC-004/test_float_type.py, tests/acceptance/REFAC-006/a6common.py and
                             tests/acceptance/FEAT-008/test_perplexity.py: sha256 of the file,
                             of every line, and the names of its top-level functions.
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
COMMIT = '5182212'

UNCHANGED = ['ztlearn/dl/layers/attention/attention.py', 'ztlearn/dl/layers/attention/cross.py', 'ztlearn/dl/layers/attention/functions.py',
             'ztlearn/dl/layers/attention/multihead.py', 'ztlearn/dl/layers/transformer/block.py', 'ztlearn/dl/layers/transformer/decoder.py',
             'ztlearn/dl/layers/transformer/feedforward.py', 'ztlearn/dl/layers/transformer/mixture.py', 'ztlearn/dl/layers/transformer/positional.py',
             'ztlearn/dl/models/gpt.py', 'ztlearn/dl/models/decisions.py', 'ztlearn/dl/models/sequential.py', 'ztlearn/dl/models/trainer.py']
LOCKED    = ['tests/acceptance/REFAC-004/test_float_type.py', 'tests/acceptance/REFAC-006/a6common.py', 'tests/acceptance/FEAT-008/test_perplexity.py']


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

    # every layer file at the commit is in the list (the list is not a sample)
    listed = git('ls-tree', '-r', '--name-only', COMMIT, 'ztlearn/dl/layers/attention', 'ztlearn/dl/layers/transformer').decode().split()
    assert sorted(p for p in listed if not p.endswith('__init__.py')) == sorted(p for p in UNCHANGED if '/layers/' in p), listed

    record = {}
    for path in LOCKED:
        data = blob(path)
        text = data.decode('utf-8')
        fns  = [n.name for n in ast.parse(text).body if isinstance(n, ast.FunctionDef)]
        record[path] = {'sha256': sha(data), 'lines': [sha(l.encode('utf-8')) for l in text.split('\n')], 'functions': fns}
    dump('locked_files_{}.json'.format(COMMIT), record)
    return len(lists['numpy'])


def compute(source, out_dir):
    """ child process: ztlearn is imported from `source` (the tree of the commit) """
    sys.path.insert(0, HERE)
    import numpy as np
    import ztlearn
    assert os.path.abspath(ztlearn.__file__).startswith(os.path.abspath(source)), ztlearn.__file__

    import f15common as common
    from ztlearn import backend as B
    from ztlearn.dl.models import GPT
    import ztlearn.dl.layers as layers_module
    import ztlearn.dl.layers.transformer as transformer_module
    import ztlearn.dl.models as models_module
    import ztlearn.utils as utils
    from ztlearn.utils import CharTokenizer, next_token_pairs, perplexity

    def setup():
        B.set_backend('numpy')
        B.set_floatx('float64')
        B.set_differentiation('manual')
        B.seed(1)

    record = {'ztlearn.dl.layers': sorted(n for n in dir(layers_module) if not n.startswith('_')),
              'ztlearn.dl.layers.transformer': sorted(n for n in dir(transformer_module) if not n.startswith('_')),
              'ztlearn.dl.models': sorted(n for n in dir(models_module) if not n.startswith('_')),
              'ztlearn.utils.__all__': list(utils.__all__)}
    with open(os.path.join(out_dir, 'exports_{}.json'.format(common.COMMIT)), 'w') as f:
        json.dump(record, f, indent = 1, sort_keys = True)
        f.write('\n')

    cases = {}
    g = common.formula_input((common.LAYER_N, common.LAYER_T, common.LAYER_D), 1.1)
    for case in common.LAYER_CASES:
        setup()
        layer, inputs = common.build_stored_layer(case)
        out, dx, grads = common.stored_pass(layer, inputs, g)
        cases[case] = {'names': [p.name for p in layer.parameters()], 'inputs': [i.tolist() for i in inputs], 'upstream': g.tolist(),
                       'output': out.tolist(), 'input_gradients': [d.tolist() for d in dx],
                       'grads': {k: (None if v is None else v.tolist()) for k, v in grads.items()}}
    with open(os.path.join(out_dir, 'layers_{}.json'.format(common.COMMIT)), 'w') as f:
        json.dump({'cases': cases}, f, indent = 1, sort_keys = True)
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
        greedy = model.generate([[1, 2], [3, 0]], 6, temperature = 0)
        record['cases'][name] = {'kwargs': extra, 'names': [p.name for p in model.parameters()], 'logits': logits.tolist(), 'loss': loss,
                                 'grads': {k: v.tolist() for k, v in grads.items()}, 'weight_keys': keys,
                                 'greedy': greedy.tolist()}
    with open(os.path.join(out_dir, 'default_{}.json'.format(common.COMMIT)), 'w') as f:
        json.dump(record, f, indent = 1, sort_keys = True)
        f.write('\n')

    def outcome(fn):
        try:
            return {'value': fn()}
        except Exception as error:   # the type of the error is part of the record
            return {'error': type(error).__name__}

    def lists(value):
        return value.tolist() if hasattr(value, 'tolist') else value

    text  = 'the quick brown fox, the lazy dog'
    token = CharTokenizer(text)
    seq   = [3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5, 8, 9, 7]
    tok = {'chars': token.chars, 'vocab_size': token.vocab_size, 'encode': token.encode('the dog'), 'decode': token.decode(token.encode('lazy fox')),
           'unknown_character': outcome(lambda: token.encode('Q')), 'bad_id': outcome(lambda: token.decode([999])),
           'empty': outcome(lambda: CharTokenizer('')), 'not_text': outcome(lambda: CharTokenizer(5)),
           'pairs': {'{}-{}'.format(l, s): outcome(lambda l = l, s = s: [lists(a) for a in next_token_pairs(seq, l, s)]) for l, s in ((4, 1), (4, 3), (13, 1), (14, 1), (0, 1), (3, 0))},
           'perplexity': {'0': perplexity(0.0), 'log4': perplexity(float(np.log(4.0))), 'len64': perplexity(64 * float(np.log(10.0)), 64), 'list': perplexity([0.0, 1.0], 1),
                          'big': perplexity(1e6), 'bad_length': outcome(lambda: perplexity(1.0, 0)), 'nan': outcome(lambda: perplexity(float('nan')))}}
    with open(os.path.join(out_dir, 'tokenizer_{}.json'.format(common.COMMIT)), 'w') as f:
        json.dump(tok, f, indent = 1, sort_keys = True)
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
    print(n_all, 'backend names; files, layers, default, exports, tokenizer, backend_all and locked_files written for', COMMIT)


if __name__ == '__main__':
    main()
