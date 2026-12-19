# -*- coding: utf-8 -*-
"""REFAC-005 acceptance tests: backend file functions, security scan, regression suites, docs
(AC-17, AC-18 (backend), AC-19, AC-21, AC-22)."""

import ast
import glob
import os
import re
import sys

import numpy as np
import pytest

import r5common as c

ZTLEARN = os.path.join(c.ROOT, 'ztlearn')
DOCS    = os.path.join(c.ROOT, 'docs', 'source')


# ------------------------------------------------------------------ AC-17

def _sample():
    return {'f32'      : np.arange(6, dtype = np.float32).reshape(2, 3),
            'f64'      : np.linspace(0, 1, 5),
            'a/i64'    : np.array([1, -2, 3], dtype = np.int64),
            'flags/b'  : np.array([True, False, True]),
            'text/str' : np.array(['alpha', 'be'])}


def test_ac17_round_trip(B, tmp_path):
    """AC-17: float32, float64, int64, bool and string arrays with '/' in keys round-trip with dtype and values."""
    path = str(tmp_path / 'arrays.npz')
    data = _sample()
    B.save_arrays(path, data)
    out = B.load_arrays(path)
    assert set(out) == set(data)
    for k, v in data.items():
        assert out[k].dtype == v.dtype and out[k].shape == v.shape and np.array_equal(out[k], v), k


def test_ac17_writes_exactly_the_given_path(B, tmp_path):
    """Section 4.5: save_arrays writes one file at exactly `path` (no suffix added)."""
    path = str(tmp_path / 'exact.bin')
    B.save_arrays(path, {'x': np.ones(3)})
    assert os.listdir(str(tmp_path)) == ['exact.bin']
    assert np.array_equal(B.load_arrays(path)['x'], np.ones(3))
    assert c.read_npz(path).keys() == {'x'}


def test_ac17_load_arrays_errors(B, tmp_path):
    """AC-17: FileNotFoundError for a missing file; ValueError for an object-array file and for a non-archive."""
    with pytest.raises(FileNotFoundError):
        B.load_arrays(str(tmp_path / 'missing.npz'))
    obj = c.write_npz(tmp_path / 'obj.npz', {'o': np.array([{'a': 1}, [1, 2]], dtype = object)})
    with pytest.raises(ValueError):
        B.load_arrays(obj)
    txt = str(tmp_path / 'text.npz')
    with open(txt, 'w') as f:
        f.write('not an archive\n' * 10)
    with pytest.raises(ValueError):
        B.load_arrays(txt)


def test_ac17_names_in_all_and_in_docs():
    """AC-17: save_arrays and load_arrays are in the backend's __all__ and in docs/source/backend.rst."""
    from ztlearn.backend import numpy_backend
    with open(os.path.join(DOCS, 'backend.rst'), encoding = 'utf-8') as f:
        text = f.read()
    for name in ('save_arrays', 'load_arrays'):
        assert name in numpy_backend.__all__
        assert name in text


# ------------------------------------------------------------------ AC-18 (backend)

class _Evil(object):
    marker = None

    def __reduce__(self):
        return (open, (_Evil.marker, 'w'))


def test_ac18_load_arrays_rejects_pickled_code_without_running_it(B, tmp_path):
    """AC-18: an object array that would run code when unpickled is rejected by load_arrays with ValueError and
    the marker file is not created."""
    marker = str(tmp_path / 'marker.txt')
    _Evil.marker = marker
    path = c.write_npz(tmp_path / 'evil.npz', {'x': np.ones(2), 'evil': np.array([_Evil()], dtype = object)})
    assert not os.path.exists(marker)
    with pytest.raises(ValueError):
        B.load_arrays(path)
    assert not os.path.exists(marker)


# ------------------------------------------------------------------ AC-19

def _sources():
    for folder, _, files in os.walk(ZTLEARN):
        for f in files:
            if f.endswith('.py'):
                yield os.path.join(folder, f)


def _numpy_allowed(path):
    rel = os.path.relpath(path, ZTLEARN).replace(os.sep, '/')
    return rel.startswith('backend/') or rel.startswith('datasets/') or rel == 'utils/plot_utils.py'


def _in_datasets(path):
    return os.path.relpath(path, ZTLEARN).replace(os.sep, '/').startswith('datasets/')


def test_ac19_syntax_tree_scan():
    """AC-19: no pickle/marshal/shelve/dill import outside ztlearn/datasets/, no allow_pickle = True, no eval/exec call, and no numpy import
    outside ztlearn/backend/, ztlearn/datasets/ and ztlearn/utils/plot_utils.py."""
    banned_modules = {'pickle', 'marshal', 'shelve', 'dill', 'cPickle', '_pickle'}
    problems = []
    files = list(_sources())
    assert files
    for path in files:
        with open(path, encoding = 'utf-8') as f:
            tree = ast.parse(f.read(), path)
        for node in ast.walk(tree):
            mods = []
            if isinstance(node, ast.Import):
                mods = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                mods = [node.module]
            for m in mods:
                root = m.split('.')[0]
                if root in banned_modules and not _in_datasets(path):
                    problems.append('{}:{} imports {}'.format(path, node.lineno, m))
                if root == 'numpy' and not _numpy_allowed(path):
                    problems.append('{}:{} imports numpy'.format(path, node.lineno))
            if isinstance(node, ast.Call):
                if isinstance(node.func, ast.Name) and node.func.id in ('eval', 'exec'):
                    problems.append('{}:{} calls {}'.format(path, node.lineno, node.func.id))
                for kw in node.keywords:
                    if kw.arg == 'allow_pickle' and not (isinstance(kw.value, ast.Constant) and kw.value.value is False):
                        problems.append('{}:{} allow_pickle is not the literal False'.format(path, node.lineno))
    assert not problems, '\n'.join(problems)


# ------------------------------------------------------------------ AC-21

def _passed(proc):
    assert proc.returncode == 0, proc.stdout[-2500:] + proc.stderr[-1500:]
    assert re.search(r'\b\d+ passed\b', proc.stdout), proc.stdout[-500:]
    assert not re.search(r'\b\d+ failed\b', proc.stdout)


def test_ac21_version_is_unchanged():
    """AC-21: the version is well formed (the string is the dotted VERSION, VERSION is three ints) and at least 2.0.0; the exact release is checked by REL-001."""
    from ztlearn.__version__ import VERSION, __version__ as version_string
    assert len(VERSION) == 3 and all(type(part) is int for part in VERSION)
    assert version_string == '.'.join(map(str, VERSION))
    assert tuple(VERSION) >= (2, 0, 0)


@pytest.mark.slow
def test_ac21_refac004_acceptance_suite_passes():
    """AC-21: the REFAC-004 acceptance suite passes unchanged (subprocess)."""
    _passed(c.run([sys.executable, '-m', 'pytest', 'tests/acceptance/REFAC-004', '-q', '-p', 'no:cacheprovider']))


@pytest.mark.slow
def test_ac21_unit_suite_passes():
    """AC-21: the unit suite passes unchanged (subprocess)."""
    _passed(c.run([sys.executable, '-m', 'pytest', 'tests/unit', '-q', '-p', 'no:cacheprovider']))


@pytest.mark.slow
def test_ac21_conv_pool_suite_passes():
    """AC-21: tests/test_conv_pool.py passes unchanged (subprocess)."""
    _passed(c.run([sys.executable, '-m', 'pytest', 'tests/test_conv_pool.py', '-q', '-p', 'no:cacheprovider']))


# ------------------------------------------------------------------ AC-22

@pytest.mark.parametrize('word', ['save_weights', 'load_weights', 'state_dict', 'load_state_dict'])
def test_ac22_docs_mention(word):
    """AC-22: the Sphinx sources under docs/source/ mention save_weights, load_weights, state_dict, load_state_dict."""
    text = ''
    for path in glob.glob(os.path.join(DOCS, '**', '*.rst'), recursive = True):
        with open(path, encoding = 'utf-8') as f:
            text += f.read()
    assert re.search(r'\b' + word + r'\b', text), word
