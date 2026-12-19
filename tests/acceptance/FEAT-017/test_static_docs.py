# -*- coding: utf-8 -*-
"""FEAT-017 AC-08: static and docs.

 * Only the files of spec section 7 differ from ca25cee under ztlearn/ and examples/: the sha256 of every other file tracked at ca25cee
   (files_ca25cee.json, made by gen_stored.py) is unchanged, none is missing, and no file was added (tolerated: __pycache__ and .pyc files, non-Python
   files under ztlearn/datasets/ (downloaded data, gitignored) and examples/test.py (gitignored)). No git is needed here.
 * The five files of section 7 exist (they are the ones the task changes: ztlearn/dl/models/trainer.py, ztlearn/utils/time_deco_utils.py,
   ztlearn/__init__.py and the two examples).
 * The docstrings of Trainer.fit and Trainer.evaluate describe `log`, and one .rst page under docs/source/ describes it.
 * D6 (b): CHANGELOG.md has a `### Unreleased` sub-heading inside the 2.1.0 entry (below the `## 2.1.0` heading line, before the next `## `
   heading) that names log, fit, evaluate and the top-level __version__ (the form that stops working is named)."""

import glob
import inspect
import os
import re

import pytest

import f17common as common

FILES = common.stored('files_ca25cee.json')


# Files that a later task changes on purpose, with the human's approval at that task's Gate A; an approved later task adds its names here.
# REFAC-011: gpt.py, choice.py. FEAT-016: multihead.py, cross.py, block.py, decoder.py, encoder_decoder.py, models/transformer.py, objectives.py, utils/tokenizer.py.
LATER_CHANGES = ['ztlearn/dl/models/gpt.py', 'ztlearn/dl/models/choice.py', 'ztlearn/dl/layers/attention/multihead.py', 'ztlearn/dl/layers/attention/cross.py', 'ztlearn/dl/layers/transformer/block.py', 'ztlearn/dl/layers/transformer/decoder.py', 'ztlearn/dl/layers/transformer/encoder_decoder.py', 'ztlearn/dl/models/transformer.py', 'ztlearn/objectives.py', 'ztlearn/utils/tokenizer.py']


def current_files():
    out = {}
    for top in ('ztlearn', 'examples'):
        for base, dirs, names in os.walk(os.path.join(common.ROOT, top)):
            dirs[:] = [d for d in dirs if d != '__pycache__']
            for n in names:
                if n.endswith('.pyc'):
                    continue
                full = os.path.join(base, n)
                out[os.path.relpath(full, common.ROOT).replace(os.sep, '/')] = full
    return out


def test_ac08_the_stored_digests_are_those_of_ca25cee():
    """AC-08 (data): 203 digests of 64 hex characters, covering the five files of section 7, the backend and the engines."""
    assert len(FILES) == 203 and all(re.match(r'^[0-9a-f]{64}$', v) for v in FILES.values())
    assert set(common.SECTION_7_FILES) <= set(FILES)
    assert 'ztlearn/backend/numpy_backend.py' in FILES and 'ztlearn/differentiation/__init__.py' in FILES


def test_ac08_every_file_outside_section_7_has_its_digest_of_ca25cee():
    """AC-08: every stored file other than the five of section 7 exists and has the stored sha256 (ztlearn/ and examples/)."""
    current = current_files()
    missing = [p for p in FILES if p not in current]
    assert missing == []
    changed = [p for p in FILES if p not in common.SECTION_7_FILES and p not in LATER_CHANGES and common.sha(open(current[p], 'rb').read()) != FILES[p]]
    assert changed == []


def test_ac08_the_five_files_of_section_7_exist():
    """AC-08: the five files that section 7 names still exist (the task changes them, it does not delete them)."""
    current = current_files()
    assert [p for p in common.SECTION_7_FILES if p not in current] == []


def test_ac08_no_file_was_added_under_ztlearn_or_examples():
    """AC-08: no file exists under ztlearn/ or examples/ that was not tracked at ca25cee, except non-Python files under ztlearn/datasets/ and examples/test.py."""
    extra = [p for p in current_files() if p not in FILES and not (p.startswith('ztlearn/datasets/') and not p.endswith('.py')) and p != 'examples/test.py']
    assert extra == []


def test_ac08_the_digest_comparison_distinguishes_a_changed_file():
    """AC-08 (control of the comparison): a changed byte gives another sha256."""
    assert common.sha(b'a = 1\n') != common.sha(b'a = 2\n')


@pytest.mark.parametrize('name', ['fit', 'evaluate'])
def test_ac08_the_docstring_describes_log(name):
    """AC-08: the docstring of Trainer.<name> exists, names `log` as a whole word and says what it does (prints nothing / quiet / output) and its default."""
    from ztlearn.dl.models.trainer import Trainer
    doc = inspect.getdoc(getattr(Trainer, name)) or ''
    assert re.search(r'(?<![A-Za-z0-9_])log(?![A-Za-z0-9_])', doc), 'no docstring naming log: {!r}'.format(doc)
    low = doc.lower()
    assert any(w in low for w in ('print', 'output', 'quiet', 'silent')), doc
    assert 'False' in doc, doc


def test_ac08_one_rst_page_describes_log():
    """AC-08: some .rst page under docs/source/ names fit, evaluate and `log` (whole words) and, within 600 characters of `log`, says False and prints/output (the page describes what log = False does)."""
    pages = [common.read(os.path.relpath(p, common.ROOT)) for p in sorted(glob.glob(os.path.join(common.ROOT, 'docs', 'source', '**', '*.rst'), recursive = True))]
    word = lambda name: re.compile(r'(?<![A-Za-z0-9_]){}(?![A-Za-z0-9_])'.format(name))
    found = False
    for text in pages:
        if not (word('fit').search(text) and word('evaluate').search(text)):
            continue
        for m in word('log').finditer(text):
            window = text[max(0, m.start() - 600):m.end() + 600]
            if 'False' in window and re.search(r'print|output|quiet|silent|nothing', window, re.I):
                found = True
    assert found, 'no .rst page under docs/source/ describes log = False next to fit and evaluate'


def test_ac08_the_library_modules_do_not_name_the_backend_or_the_mode_for_this_feature():
    """AC-08 / section 6: neither trainer.py nor time_deco_utils.py contains the word torch or asks which backend or mode is active (get_backend, get_differentiation)."""
    for path in ('ztlearn/dl/models/trainer.py', 'ztlearn/utils/time_deco_utils.py'):
        text = common.read(path)
        for word in ('torch', 'get_backend', 'get_differentiation', 'ZTLEARN_BACKEND'):
            assert word not in text, (path, word)


def test_ac08_d6_the_changelog_has_an_unreleased_subsection_inside_the_2_1_0_entry():
    """AC-08 / D6 (b): CHANGELOG.md has a `### Unreleased` heading below the `## 2.1.0 (date)` heading line and before the next `## ` heading, so the first `## ` heading still names the installed version; its text names log, fit, evaluate and __version__ and says that `import ztlearn.__version__ as m` is not supported any more."""
    text = common.read('CHANGELOG.md')
    heads = [(m.start(), m.group(0)) for m in re.finditer(r'^## .*$', text, re.M)]
    first = heads[0][1]
    assert re.match(r'^## 2\.1\.0 \(\d{4}-\d{2}-\d{2}\)\s*$', first) or re.match(r'^## \d+\.\d+\.\d+ \(', first), first
    start = [pos for pos, h in heads if h.startswith('## 2.1.0 (')][0]
    end   = [pos for pos, h in heads if pos > start]
    body  = text[start:(end[0] if end else len(text))]
    m = re.search(r'^### Unreleased\s*$', body, re.M)
    assert m, 'no "### Unreleased" sub-heading inside the 2.1.0 entry'
    section = body[m.end():]
    nxt = re.search(r'^### ', section, re.M)
    section = section[:nxt.start()] if nxt else section
    word = lambda name: re.search(r'(?<![A-Za-z0-9_]){}(?![A-Za-z0-9_])'.format(name), section)
    for name in ('log', 'fit', 'evaluate', '__version__'):
        assert word(name), name + ' is not named in the Unreleased section'
    assert 'import ztlearn.__version__ as' in section
