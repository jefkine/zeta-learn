# -*- coding: utf-8 -*-
"""Generator of the stored reference files of REFAC-011. Run from the repo root:

    .venv/bin/python tests/acceptance/REFAC-011/gen_stored.py

Everything is produced by the code of commit 6b19be5 (the base of this task), extracted with `git archive` into a temporary folder; the working
tree is never used. The tests read the JSON files and need no git.

tokens_numpy_6b19be5.json / tokens_torch_6b19be5.json : the tokens of GPT.generate (five models) and Transformer.translate (two models) for the
        calls of r11common.py, and the next B.uniform draw after each call (the state of the backend generator).
sources_6b19be5.json : the source text of gpt.py and of choice.py, and, per function of gpt.py, the source segment and its sha256 (AC-06).
files_6b19be5.json   : the sha256 of decisions.py, transformer.py, sequential.py and trainer.py (AC-06).
locked_files_6b19be5.json : for each locked test file that the two tasks change: the sha256 of the file, of every line, and its top-level
        function names (AC-07).
"""

import ast
import hashlib
import io
import json
import os
import subprocess
import sys
import tarfile
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import r11common as common   # noqa: E402

ROOT   = common.ROOT
COMMIT = common.COMMIT

LOCKED = ['tests/acceptance/REL-001/test_unchanged.py', 'tests/acceptance/FEAT-015/test_unchanged.py', 'tests/acceptance/FEAT-014/test_unchanged.py',
          'tests/acceptance/FEAT-017/test_static_docs.py', 'tests/acceptance/FEAT-017/test_changed_tests.py', 'tests/acceptance/FEAT-017/test_example_seq2seq.py']
UNCHANGED = ['ztlearn/dl/models/decisions.py', 'ztlearn/dl/models/transformer.py', 'ztlearn/dl/models/sequential.py', 'ztlearn/dl/models/trainer.py']


def git(*args):
    return subprocess.run(['git'] + list(args), cwd = ROOT, capture_output = True, check = True).stdout


def sha(data):
    return hashlib.sha256(data if isinstance(data, bytes) else data.encode('utf-8')).hexdigest()


def dump(name, data):
    with open(os.path.join(HERE, name), 'w') as f:
        json.dump(data, f, indent = 1, sort_keys = True)
        f.write('\n')


def main():
    tmp = tempfile.mkdtemp()
    with tarfile.open(fileobj = io.BytesIO(git('archive', COMMIT)), mode = 'r:') as tar:
        tar.extractall(tmp)
    for backend in ('numpy', 'torch'):
        try:
            dump('tokens_{}_{}.json'.format(backend, COMMIT), common.scenario(backend, root = tmp))
        except subprocess.CalledProcessError as error:
            print('{}: not generated ({})'.format(backend, error.stderr[-300:]))

    text = git('show', COMMIT + ':ztlearn/dl/models/gpt.py').decode('utf-8')
    segments = {}
    for node in ast.walk(ast.parse(text)):
        if isinstance(node, ast.FunctionDef):
            segments[node.name] = ast.get_source_segment(text, node)
    dump('sources_{}.json'.format(COMMIT), {'gpt': text, 'choice': git('show', COMMIT + ':ztlearn/dl/models/choice.py').decode('utf-8'),
                                          'functions': segments, 'sha256': {n: sha(s) for n, s in segments.items()}})
    dump('files_{}.json'.format(COMMIT), {p: sha(git('show', '{}:{}'.format(COMMIT, p))) for p in UNCHANGED})
    locked = {}
    for path in LOCKED:
        body = git('show', '{}:{}'.format(COMMIT, path)).decode('utf-8')
        locked[path] = {'sha256': sha(body), 'lines': [sha(l) for l in body.split('\n')],
                        'functions': [n.name for n in ast.parse(body).body if isinstance(n, ast.FunctionDef)]}
    dump('locked_files_{}.json'.format(COMMIT), locked)


if __name__ == '__main__':
    main()
