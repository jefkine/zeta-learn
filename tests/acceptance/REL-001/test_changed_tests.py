# -*- coding: utf-8 -*-
"""REL-001 AC-06 (FR-04, decision D1): the version test of each of the fourteen locked test files was made release-independent and nothing else
in those files changed.

Stored (gen_stored.py, from `git show 103e62e:<file>`; locked_files_103e62e.json): for each file the sha256, a digest per line, the name and
the line range of its version test, and (kind, name, sha256) of every top-level statement.

Checked per file:
 - the file differs from 103e62e, every changed, inserted or deleted line lies inside the old lines of the version test, and every other
   top-level statement (imports, helpers, the other tests, in order, by sha256 of its source) is identical; the version test keeps its name and
   its position among the statements ("compared function by function");
 - the version test passes at the real version (in its own pytest process: `pytest <file>::<test>`);
 - the version test's own source (taken from the file with ast and run as written) is run against a temporary copy of the version module, loaded
   from a temporary file and installed as `ztlearn.__version__` (in sys.modules, and as the attribute of the package) for the duration of the
   call only; the real ztlearn/__version__.py is never edited. It passes for VERSION (2, 0, 0) and (3, 4, 5) with the matching string, and it
   fails with AssertionError for (1, 9, 9), for a string that does not match the tuple, for a part that is not an integer and for a tuple that
   does not have three parts. For REFAC-004 test_misc.py (which also reads the top-level ztlearn.__version__) a top-level value that differs from
   the module's must fail too.
The test is run in the process of this suite (monkeypatch undoes the change), which is robust because every version test imports what it needs
inside its body."""

import ast
import importlib.util
import sys
import types

import pytest

import r1common as common

PATHS = sorted(common.LOCKED)
IDS   = [p.replace('tests/acceptance/', '') for p in PATHS]


def stored():
    return common.stored('locked_files_103e62e.json')


def statements(text):
    out   = []
    lines = text.split('\n')
    for node in ast.parse(text).body:
        first = min([node.lineno] + [d.lineno for d in getattr(node, 'decorator_list', [])])
        out.append([type(node).__name__, getattr(node, 'name', ''), common.sha('\n'.join(lines[first - 1:node.end_lineno]))])
    return out


def split_statements(text, name):
    """ (the statements other than the named function, the index of the named function among all statements) """
    stmts = statements(text)
    idx   = [i for i, s in enumerate(stmts) if s[1] == name]
    assert len(idx) == 1, '{} is not defined exactly once'.format(name)
    return [s for i, s in enumerate(stmts) if i != idx[0]], idx[0]


def problems(old, text):
    """ what differs from the stored record `old` beyond the version test """
    found = []
    if common.sha(text) == old['sha256']:
        found.append('the file is unchanged')
    bad = common.outside_changes(old['lines'], text, old['first_line'], old['last_line'])
    if bad:
        found.append('lines outside the version test changed: {}'.format(bad[:3]))
    try:
        rest, index = split_statements(text, old['test'])
    except AssertionError as e:
        return found + [str(e)]
    old_rest = [s[:2] + [s[2]] for i, s in enumerate(old['statements']) if s[1] != old['test']]
    old_idx  = [i for i, s in enumerate(old['statements']) if s[1] == old['test']][0]
    if rest != old_rest:
        found.append('another top-level statement differs')
    if index != old_idx:
        found.append('the version test moved')
    return found


def version_test(path):
    """ the function object of the version test, from the source of the file as it is (its own imports are inside its body) """
    name = common.LOCKED[path]
    text = common.read(path)
    node = [n for n in ast.parse(text).body if isinstance(n, ast.FunctionDef) and n.name == name]
    assert len(node) == 1, name
    namespace = {'__name__': 'rel001_version_test'}
    exec(compile(ast.Module(body = [node[0]], type_ignores = []), path, 'exec'), namespace)
    return namespace[name]


def fake_version_module(tmp_path, version, string, name = 'ztlearn.__version__'):
    """ a temporary copy of the version module with the given VERSION (any Python literal text) and __version__ """
    file = tmp_path / '{}_version_copy.py'.format(abs(hash((repr(version), string))))
    file.write_text('VERSION = {}\n__version__ = {!r}\n'.format(version, string), encoding = 'utf-8')
    spec = importlib.util.spec_from_file_location(name, str(file))
    mod  = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def install(monkeypatch, mod, top = None):
    import ztlearn
    monkeypatch.setitem(sys.modules, 'ztlearn.__version__', mod)
    monkeypatch.setattr(ztlearn, '__version__', top if top is not None else mod, raising = False)


PASSING = [('(2, 0, 0)', '2.0.0'), ('(3, 4, 5)', '3.4.5'), ('(2, 1, 0)', '2.1.0')]
FAILING = {
    'below-2.0.0'      : ('(1, 9, 9)', '1.9.9'),
    'below-2.0.0-minor': ('(1, 99, 99)', '1.99.99'),
    'string-mismatch'  : ('(2, 1, 0)', '2.0.0'),
    'string-mismatch-2': ('(2, 1, 0)', '2.1.1'),
    'string-vs-tuple'  : ('(3, 0, 0)', '2.0.0'),
    'non-integer-part' : ("(2, '1', 0)", '2.1.0'),
    'float-part'       : ('(2, 1.0, 0)', '2.1.0'),
    'two-parts'        : ('(2, 1)', '2.1'),
    'four-parts'       : ('(2, 1, 0, 0)', '2.1.0.0'),
}


def test_ac06_the_checker_of_changes_accepts_the_version_test_only_and_rejects_the_rest():
    """AC-06 (control of the checker): on a sample, changing the body of the named function passes; an altered line in another function, an inserted line between functions, another top-level statement changed, a removed function and a renamed version test are reported."""
    old_text = 'import x\n\n\ndef keep():\n    return 1\n\n\ndef version():\n    assert x == 1\n\n\ndef other():\n    return 3\n'
    old = {'sha256': common.sha(old_text), 'lines': [common.sha(l) for l in old_text.split('\n')], 'test': 'version', 'first_line': 8, 'last_line': 9,
           'statements': statements(old_text)}
    assert problems(old, old_text.replace('assert x == 1', 'assert x >= 1\n    assert True')) == []
    for label, text in {'unchanged': old_text, 'other-function': old_text.replace('return 1', 'return 2').replace('assert x == 1', 'assert x >= 1'),
                        'inserted-between': old_text.replace('def other', '# c\ndef other').replace('assert x == 1', 'assert x >= 1'),
                        'import': old_text.replace('import x', 'import y').replace('assert x == 1', 'assert x >= 1'),
                        'removed': old_text.replace('def keep():\n    return 1\n\n\n', '').replace('assert x == 1', 'assert x >= 1'),
                        'renamed': old_text.replace('def version', 'def version_2').replace('assert x == 1', 'assert x >= 1')}.items():
        assert problems(old, text), label


def test_ac06_the_stored_data_is_that_of_103e62e():
    """AC-06 (data): the stored file has the fourteen paths, each with a sha256, one digest per line (more than 20), the version test among its statements and a line range inside the file."""
    data = stored()
    assert sorted(data) == PATHS and len(PATHS) == 14
    for path, rec in data.items():
        assert len(rec['sha256']) == 64 and len(rec['lines']) > 20, path
        assert rec['test'] == common.LOCKED[path] and 0 < rec['first_line'] < rec['last_line'] <= len(rec['lines']), path
        assert [s for s in rec['statements'] if s[1] == rec['test']], path


@pytest.mark.parametrize('path', PATHS, ids = IDS)
def test_ac06_only_the_version_test_differs_from_103e62e(path):
    """AC-06: against the stored digests of 103e62e the file differs, every change lies inside the old version test, every other top-level statement is identical and the version test keeps its name and place."""
    assert problems(stored()[path], common.read(path)) == []


@pytest.mark.parametrize('path', PATHS, ids = IDS)
def test_ac06_the_version_test_no_longer_names_one_exact_version(path):
    """AC-06 / D1: the source of the version test contains neither the string '2.0.0' nor the tuple (2, 0, 0) as the value to equal (the bound (2, 0, 0) of a >= comparison is allowed), so a release does not break it."""
    source = ast.get_source_segment(common.read(path), [n for n in ast.parse(common.read(path)).body if getattr(n, 'name', '') == common.LOCKED[path]][0])
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.Compare):
            for op, right in zip(node.ops, node.comparators):
                if isinstance(op, (ast.Eq, ast.NotEq)):
                    for side in (node.left, right):
                        assert not (isinstance(side, ast.Constant) and side.value == '2.0.0'), 'compared with the string 2.0.0'
                        assert not (isinstance(side, ast.Tuple) and [getattr(e, 'value', None) for e in side.elts] == [2, 0, 0]), 'compared with the tuple (2, 0, 0)'


@pytest.mark.parametrize('path', PATHS, ids = IDS)
def test_ac06_the_version_test_passes_at_the_real_version_in_its_own_process(path):
    """AC-06: `pytest <file>::<version test>` in its own process passes (one test passed, nothing failed) with the real version module."""
    proc = common.run(common.pytest_cmd(['{}::{}'.format(path, common.LOCKED[path])]), timeout = 900)
    last = proc.stdout.strip().splitlines()[-1] if proc.stdout.strip() else ''
    assert proc.returncode == 0, proc.stdout[-2500:] + proc.stderr[-1000:]
    assert '1 passed' in last and 'failed' not in last and 'error' not in last, last


@pytest.mark.parametrize('path', PATHS, ids = IDS)
@pytest.mark.parametrize('version, string', PASSING)
def test_ac06_the_version_test_passes_for_a_well_formed_version_of_at_least_2_0_0(path, version, string, tmp_path, monkeypatch):
    """AC-06 / FR-04: against a temporary copy of the version module the version test passes for (2, 0, 0), (3, 4, 5) and (2, 1, 0) with the matching string."""
    test = version_test(path)
    install(monkeypatch, fake_version_module(tmp_path, version, string))
    test()


@pytest.mark.parametrize('path', PATHS, ids = IDS)
@pytest.mark.parametrize('label', list(FAILING))
def test_ac06_the_version_test_fails_for_a_malformed_or_lower_version(path, label, tmp_path, monkeypatch):
    """AC-06 / section 8: against a temporary copy of the version module the version test fails with AssertionError for (1, 9, 9), (1, 99, 99), a string that does not match the tuple, a part that is not an integer (a str, a float) and a tuple that does not have three parts."""
    version, string = FAILING[label]
    test = version_test(path)
    install(monkeypatch, fake_version_module(tmp_path, version, string))
    with pytest.raises(AssertionError):
        test()


def test_ac06_refac004_misc_also_checks_that_the_top_level_version_agrees(tmp_path, monkeypatch):
    """AC-06: tests/acceptance/REFAC-004/test_misc.py keeps checking that ztlearn.__version__ at the top level agrees with the module: with a module copy for 2.1.0 and a top-level copy for 2.0.0 the test fails; with the same string at the top level (a str instead of the module) it passes."""
    test   = version_test('tests/acceptance/REFAC-004/test_misc.py')
    module = fake_version_module(tmp_path, '(2, 1, 0)', '2.1.0')
    other  = fake_version_module(tmp_path, '(2, 0, 0)', '2.0.0', name = 'other_version_copy')
    install(monkeypatch, module, top = other)
    with pytest.raises(AssertionError):
        test()
    install(monkeypatch, module, top = '2.1.0')
    test()
