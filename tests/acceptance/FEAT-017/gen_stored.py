# -*- coding: utf-8 -*-
"""Generator of the stored reference files of FEAT-017. Run from the repo root:

    .venv/bin/python tests/acceptance/FEAT-017/gen_stored.py

Everything is read from commit ca25cee (the base of this task): the library is extracted with `git archive` into a temporary folder and the
scenarios of scenario.py are run against it, never against the working tree; files are read with `git ls-tree` and `git show`. The tests read the
JSON files and need no git.

logged_ca25cee.json      : AC-03 / AC-05: the output of fit and evaluate (verbose False and True, with and without validation data) and of three
                           decorated calls, as printed at ca25cee with the time stamps and durations replaced by placeholders (f17common.normalize),
                           and the returned statistics.
signatures_ca25cee.json  : AC-01: the parameters (name, kind, default) of Trainer.fit, evaluate, train_on_batch, test_on_batch and predict.
files_ca25cee.json       : AC-08: the sha256 of every file tracked under ztlearn/ and examples/.
defaults_ca25cee.json    : AC-06: the default of every option of the two examples (read with ast from the files at ca25cee), and the help text.
locked_files_ca25cee.json: AC-09: for each locked test file that this task changes: the sha256 of the file, of every line, and its top-level function names.
"""

import ast
import io
import json
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
sys.path.insert(0, HERE)

import f17common as common   # noqa: E402

COMMIT = common.COMMIT

LOCKED = ['tests/acceptance/REL-001/test_unchanged.py', 'tests/acceptance/FEAT-015/test_unchanged.py']
EXAMPLES = ['examples/text/seq2seq/seq2seq_transformer.py', 'examples/text/shakespeare/shakespeare_gpt.py']

LOGGED = ['fit', 'fit_validation', 'fit_verbose', 'fit_validation_verbose', 'evaluate', 'evaluate_verbose']
DECORATED = ['plain', 'method', 'fit_ols']


def git(*args):
    return subprocess.run(['git'] + list(args), cwd = ROOT, capture_output = True, check = True).stdout


def dump(name, data):
    with open(os.path.join(HERE, name), 'w') as f:
        json.dump(data, f, indent = 1, sort_keys = True)
        f.write('\n')


def option_defaults(text):
    out = {}
    for node in ast.walk(ast.parse(text)):
        if isinstance(node, ast.Call) and getattr(node.func, 'attr', '') == 'add_argument' and node.args:
            option = ast.literal_eval(node.args[0])
            kw     = {k.arg: ast.literal_eval(k.value) for k in node.keywords if k.arg in ('default', 'type', 'choices') and not isinstance(k.value, ast.Name)}
            out[option] = repr(kw.get('default'))
    return out


def main():
    tmp = tempfile.mkdtemp()
    try:
        with tarfile.open(fileobj = io.BytesIO(git('archive', COMMIT)), mode = 'r:') as tar:
            tar.extractall(tmp)
        # the downloaded or ignored data files are not needed by the scenarios
        logged = {}
        for case in LOGGED:
            out, stats = common.scenario(['logged', case], root = tmp)
            logged[case] = {'output': common.normalize(out), 'stats': stats}
        for case in DECORATED:
            out, result = common.scenario(['decorator', case], root = tmp)
            logged['decorator_' + case] = {'output': common.normalize(out), 'result': result}
        dump('logged_ca25cee.json', logged)

        _, signatures = common.scenario(['signatures'], root = tmp)
        dump('signatures_ca25cee.json', signatures)
    finally:
        shutil.rmtree(tmp)

    names = [n for n in git('ls-tree', '-r', '--name-only', COMMIT, 'ztlearn', 'examples').decode().split('\n') if n]
    dump('files_ca25cee.json', {n: common.sha(git('show', '{}:{}'.format(COMMIT, n))) for n in names})

    defaults = {}
    for path in EXAMPLES:
        defaults[path] = option_defaults(git('show', '{}:{}'.format(COMMIT, path)).decode('utf-8'))
    dump('defaults_ca25cee.json', defaults)

    locked = {}
    for path in LOCKED:
        data = git('show', '{}:{}'.format(COMMIT, path))
        text = data.decode('utf-8')
        locked[path] = {'sha256'   : common.sha(data),
                        'lines'    : [common.sha(l) for l in text.split('\n')],
                        'functions': [n.name for n in ast.parse(text).body if isinstance(n, ast.FunctionDef)]}
    dump('locked_files_ca25cee.json', locked)


if __name__ == '__main__':
    main()
