# -*- coding: utf-8 -*-
"""FEAT-013 AC-12: the one changed locked test of spec section 7, tests/acceptance/FEAT-007/test_generate_greedy.py, against the per-line sha256
digests of the file at commit 60c0b41 (locked_file_60c0b41.json, made by gen_stored.py from `git show`).

The named test is test_ac05_section_5_rows_about_generate, the test that compares inspect.signature(model.generate). Checked: every line outside it
is unchanged (changed, inserted or deleted lines are allowed inside it only), the set and order of the top-level function names is unchanged, the
named test now compares the first four names (list(sig.parameters)[:4]) and keeps the defaults checks, its docstring says that later arguments are
tolerated (checked on stand-in generate functions with more, fewer, renamed, reordered and changed arguments), and it passes in its own pytest
process. No cap on the number of changed lines is written here, and nothing says that every inserted line names this task."""

import ast
import difflib
import hashlib
import importlib.util
import json
import os
import sys

import pytest

import f13common as common

ROOT  = common.ROOT
PATH  = 'tests/acceptance/FEAT-007/test_generate_greedy.py'
NAMED = 'test_ac05_section_5_rows_about_generate'


def stored():
    with open(os.path.join(common.HERE, 'locked_file_60c0b41.json')) as f:
        return json.load(f)


def load(relative, name):
    path   = os.path.join(ROOT, relative)
    folder = os.path.dirname(path)
    sys.path.insert(0, folder)
    try:
        spec = importlib.util.spec_from_file_location(name, path)
        mod  = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    finally:
        sys.path.remove(folder)
    return mod


def sha(text):
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def read(path):
    with open(os.path.join(ROOT, path), encoding = 'utf-8') as f:
        return f.read()


def outside(old_digests, new_text, first, last):
    """ the changes that are not inside the old lines first..last (1-based, inclusive); an insertion at the edge of the range does not count """
    new_digests = [sha(l) for l in new_text.split('\n')]
    ops = difflib.SequenceMatcher(None, old_digests, new_digests, autojunk = False).get_opcodes()
    bad = []
    for tag, i1, i2, j1, j2 in ops:
        if tag == 'equal':
            continue
        inside = first - 1 <= i1 and i2 <= last and (i1 < i2 or first <= i1 < last)
        if not inside:
            bad.append((tag, i1 + 1, i2))
    return bad


def functions(text):
    return [n.name for n in ast.parse(text).body if isinstance(n, ast.FunctionDef)]


def named_node(text):
    found = [n for n in ast.parse(text).body if isinstance(n, ast.FunctionDef) and n.name == NAMED]
    assert len(found) == 1
    return found[0]


OLD_SAMPLE = ['import x', '', 'def keep():', '    return 1', '', 'def named():', '    a = 1', '    return a', '', 'def other():', '    return 3', '']


def test_ac12_the_range_checker_accepts_changes_inside_and_rejects_the_rest():
    """AC-12 (control of the checker): changes inside the range pass; an altered line before or after it, a deleted line outside it and an
    inserted line outside it fail."""
    dig = [sha(l) for l in OLD_SAMPLE]
    assert outside(dig, '\n'.join(OLD_SAMPLE[:6] + ['    a = 2', '    b = 3'] + OLD_SAMPLE[7:]), 6, 8) == []
    s = OLD_SAMPLE
    for label, lines in {'before': ['import y'] + s[1:], 'after': s[:-2] + ['    return 4', ''], 'deleted': s[:3] + s[4:],
                         'inserted-outside': s[:10] + ['    y = 1'] + s[10:]}.items():
        assert outside(dig, '\n'.join(lines), 6, 8), label


def test_ac12_the_stored_digests_are_those_of_60c0b41():
    """AC-12 (data): the stored file names the path, has a whole-file sha256, one digest per line (more than 100 lines), the top-level function
    names, which include the named test, and its line range."""
    rec = stored()
    assert rec['path'] == PATH and len(rec['sha256']) == 64 and len(rec['lines']) > 100 and NAMED in rec['functions']
    assert rec['test']['name'] == NAMED and 0 < rec['test']['first_line'] < rec['test']['last_line'] < len(rec['lines'])


def test_ac12_the_file_changed_only_inside_the_named_test_and_keeps_its_functions():
    """AC-12: against the per-line digests of 60c0b41 the file differs from it (the change exists), every changed, inserted or deleted line
    lies inside the named test (its line range at 60c0b41), and the top-level function names, in order, are those of 60c0b41 (the set of
    test functions is unchanged)."""
    rec  = stored()
    text = read(PATH)
    assert sha(text) != rec['sha256'], 'the file is unchanged'
    assert outside(rec['lines'], text, rec['test']['first_line'], rec['test']['last_line']) == []
    assert functions(text) == rec['functions']


def test_ac12_the_named_test_compares_the_first_four_names_keeps_the_defaults_and_says_so_in_its_docstring():
    """AC-12 / section 7: the named test compares list(sig.parameters)[:4] with the four names, no longer compares the whole list, keeps
    the checks of the defaults of temperature, top_k, tokens and max_new_tokens, and its docstring says that arguments added after top_k
    are tolerated."""
    text = read(PATH)
    node = named_node(text)
    body = ast.get_source_segment(text, node)
    doc  = ast.get_docstring(node) or ''
    assert 'tolerated' in doc and 'top_k' in doc
    assert "list(sig.parameters)[:4] == ['tokens', 'max_new_tokens', 'temperature', 'top_k']" in body
    assert "list(sig.parameters) == [" not in body
    assert "sig.parameters['temperature'].default == 1.0 and sig.parameters['top_k'].default is None" in body
    assert "sig.parameters['tokens'].default is inspect.Parameter.empty and sig.parameters['max_new_tokens'].default is inspect.Parameter.empty" in body


def run_with(monkeypatch, generate):
    """ run the named test of the locked file with GPT.generate replaced by `generate` """
    mod = load(PATH, 'feat013_view_of_test_generate_greedy')
    from ztlearn.dl import models
    monkeypatch.setattr(models.GPT, 'generate', generate)
    getattr(mod, NAMED)()


def make_standin(first, second, third, fourth, extra = '', order = None):
    """ a stand-in generate with the given argument texts (in the given order) calling the real one with the right values """
    from ztlearn.dl.models import GPT
    scope = {'ORIG': GPT.generate}
    parts = {'tokens': first, 'max_new_tokens': second, 'temperature': third, 'top_k': fourth}
    names = {k: v.split('=')[0].strip() for k, v in parts.items()}
    args  = [parts[k] for k in (order or ['tokens', 'max_new_tokens', 'temperature', 'top_k'])]
    source = ('def generate(self, {args}{extra}):\n'
              '    return ORIG(self, {t}, {m}, {tm}, {k})\n').format(args = ', '.join(args), extra = extra, t = names['tokens'],
                                                                   m = names['max_new_tokens'], tm = names['temperature'], k = names['top_k'])
    exec(source, scope)
    return scope['generate']


GOOD = dict(first = 'tokens', second = 'max_new_tokens', third = 'temperature = 1.0', fourth = 'top_k = None')


@pytest.mark.parametrize('extra', ['', ', use_cache = False', ', use_cache = False, other = 1', ', *, use_cache = False'],
                         ids = ['none', 'use_cache', 'two-more', 'keyword-only'])
def test_ac12_the_named_test_tolerates_arguments_added_after_top_k(monkeypatch, extra):
    """AC-12: on a stand-in generate with the four arguments of before, and with one or two more after top_k (positional with a default, or
    keyword-only), the named test passes."""
    run_with(monkeypatch, make_standin(extra = extra, **GOOD))


@pytest.mark.parametrize('label, changes', [
    ('temperature-default', dict(third = 'temperature = 0.5')),
    ('top_k-default', dict(fourth = 'top_k = 5')),
    ('renamed-first', dict(first = 'prompt')),
    ('max_new_tokens-default', dict(second = 'max_new_tokens = 3')),
    ('first-default', dict(first = 'tokens = None', second = 'max_new_tokens = 3')),
    ('swapped-last-two', dict(order = ['tokens', 'max_new_tokens', 'top_k', 'temperature'])),
    ('new-before-top_k', dict(extra = '', order = ['tokens', 'max_new_tokens', 'temperature', 'top_k'], third = 'temperature = 1.0, use_cache = False')),
])
def test_ac12_the_named_test_still_rejects_a_changed_renamed_or_reordered_argument(monkeypatch, label, changes):
    """AC-12 (strength): the named test fails (AssertionError) on a stand-in whose temperature or top_k default differs, whose first
    argument is renamed, whose max_new_tokens or tokens has a default, whose temperature and top_k are swapped, or that has a new
    argument before top_k."""
    spec = dict(GOOD, **changes)
    with pytest.raises(AssertionError):
        run_with(monkeypatch, make_standin(**spec))


def test_ac12_the_named_test_still_rejects_a_missing_top_k(monkeypatch):
    """AC-12 (strength): the named test fails (AssertionError) on a stand-in generate(self, tokens, max_new_tokens, temperature = 1.0)
    that has no top_k."""
    from ztlearn.dl.models import GPT
    scope = {'ORIG': GPT.generate}
    exec('def generate(self, tokens, max_new_tokens, temperature = 1.0):\n    return ORIG(self, tokens, max_new_tokens, temperature, None)\n', scope)
    with pytest.raises(AssertionError):
        run_with(monkeypatch, scope['generate'])


def test_ac12_the_named_test_passes_against_the_real_generate_when_run_by_pytest():
    """AC-12: the named test passes in its own pytest process against the real GPT.generate: exactly one test run, nothing failed, errored
    or skipped."""
    proc = common.run(common.pytest_cmd([PATH], ['-k', NAMED]), timeout = 1800)
    last = proc.stdout.strip().splitlines()[-1] if proc.stdout.strip() else ''
    assert proc.returncode == 0, proc.stdout[-3000:] + proc.stderr[-1000:]
    assert '1 passed' in last and 'failed' not in last and 'error' not in last and 'skipped' not in last, last
