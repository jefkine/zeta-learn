# -*- coding: utf-8 -*-
"""REL-001 AC-04: README.rst and docs/index.rst state the Python requirement of setup.py, and the README has the 2.1 section.

Conventions the tests rely on (the implementation must follow them):
 - The Python requirement is the constant REQUIRES_PYTHON of setup.py (read with ast, e.g. '>=3.9'); its lower bound (3.9) must appear in the
   line that contains 'Python versions' of both files, and the text '3.5' must appear nowhere in either file.
 - A README section is a title line followed by an underline line of one repeated punctuation character at least as long as the title; it runs to
   the next title with the same underline character. The 2.1 section is the one whose title contains '2.1'; there must be exactly one.
 - A snippet is an RST directive line `.. code-block:: python` (this exact directive; `.. code:: python` does not count) followed by an
   indented block. The section must contain exactly two snippets: exactly one that calls GPT( and exactly one that calls Transformer(.
 - Each snippet is dedented, written to a temporary file and run as written with the repository on PYTHONPATH (`python file.py`, backend numpy,
   MPLBACKEND=Agg, a temporary working directory); it must exit 0 within 60 seconds. So the snippets are self-contained (own imports) and use tiny sizes."""

import ast
import os
import re
import subprocess
import sys
import textwrap

import pytest

import r1common as common

UNDERLINE = re.compile(r'^([-=~^"#*+`:.\'_])\1{2,}\s*$')
NAMES     = ['GPT', 'Transformer', 'MultiHeadAttention', 'TransformerBlock', 'generate', 'translate']
TIMEOUT   = 60


def requires_python():
    tree = ast.parse(common.read('setup.py'))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(getattr(t, 'id', '') == 'REQUIRES_PYTHON' for t in node.targets):
            return ast.literal_eval(node.value)
    raise AssertionError('setup.py has no REQUIRES_PYTHON')


def lower_bound():
    m = re.search(r'>=\s*(\d+\.\d+)', requires_python())
    assert m, requires_python()
    return m.group(1)


def sections(text):
    """ [(title, body)] of the README-style sections """
    lines = text.split('\n')
    heads = []
    for i in range(len(lines) - 1):
        m = UNDERLINE.match(lines[i + 1])
        if lines[i].strip() and not UNDERLINE.match(lines[i]) and m and len(lines[i + 1].strip()) >= len(lines[i].strip()):
            heads.append((i, lines[i].strip(), m.group(1)))
    out = []
    for k, (i, title, char) in enumerate(heads):
        end = len(lines)
        for (j, _, c) in heads[k + 1:]:
            if c == char:
                end = j
                break
        out.append((title, '\n'.join(lines[i + 2:end])))
    return out


def snippets(body):
    """ the dedented blocks that follow a '.. code-block:: python' line """
    lines = body.split('\n')
    out = []
    for i, line in enumerate(lines):
        if re.match(r'^\s*\.\. code-block:: python\s*$', line):
            base = len(line) - len(line.lstrip())
            block = []
            for nxt in lines[i + 1:]:
                if nxt.strip() == '':
                    block.append('')
                    continue
                if len(nxt) - len(nxt.lstrip()) <= base:
                    break
                block.append(nxt)
            while block and block[0] == '':
                block.pop(0)
            while block and block[-1] == '':
                block.pop()
            out.append(textwrap.dedent('\n'.join(block)) + '\n')
    return out


def section_21(text):
    found = [(t, b) for t, b in sections(text) if '2.1' in t]
    assert len(found) == 1, 'README.rst needs exactly one section whose title contains "2.1", found {}'.format([t for t, _ in found])
    return found[0]


def test_ac04_the_section_and_snippet_extractors_work_on_a_sample():
    """AC-04 (control of the extractors): on a sample, sections end at the next title, the 2.1 section is found and only .. code-block:: python blocks are snippets."""
    sample = ('Title\n-----\nintro\n\nAbout (version 2.0)\n-------------------\ntext\n\n.. code:: python\n\n  x = 0\n\n'
              'New (version 2.1)\n-----------------\n``GPT``\n\n.. code-block:: python\n\n    a = 1\n\n    b = 2\n\nmore\n\n.. code-block:: python\n\n  c = 3\n\n'
              'After\n-----\nnot here\n')
    title, body = section_21(sample)
    assert title == 'New (version 2.1)' and 'not here' not in body
    assert snippets(body) == ['a = 1\n\nb = 2\n', 'c = 3\n']
    assert snippets(dict(sections(sample))['About (version 2.0)']) == []


def test_ac04_setup_py_states_a_python_requirement():
    """AC-04 (data): setup.py has REQUIRES_PYTHON with a lower bound, and python_requires uses it."""
    assert re.match(r'^>=\d+\.\d+$', requires_python())
    assert 'python_requires' in common.read('setup.py')


@pytest.mark.parametrize('path', ['README.rst', 'docs/index.rst'])
def test_ac04_the_python_versions_line_states_the_requirement_of_setup_py(path):
    """AC-04: the line with 'Python versions' of the file contains the lower bound of setup.py's python_requires, and the file no longer contains '3.5'."""
    text = common.read(path)
    lines = [l for l in text.split('\n') if 'python versions' in l.lower()]
    assert len(lines) == 1, lines
    assert lower_bound() in lines[0], lines[0]
    assert '3.5' not in text


def test_ac04_the_readme_has_a_2_1_section_naming_the_classes_and_methods():
    """AC-04: README.rst has a section whose title contains '2.1', and its text names GPT, Transformer, MultiHeadAttention, TransformerBlock, generate and translate (whole words)."""
    _, body = section_21(common.read('README.rst'))
    missing = [n for n in NAMES if not re.search(r'(?<![A-Za-z0-9_]){}(?![A-Za-z0-9_])'.format(n), body)]
    assert missing == []


def readme_snippets():
    _, body = section_21(common.read('README.rst'))
    found = snippets(body)
    assert len(found) == 2, 'the 2.1 section needs exactly two ".. code-block:: python" snippets, found {}'.format(len(found))
    gpt = [s for s in found if re.search(r'\bGPT\s*\(', s)]
    trf = [s for s in found if re.search(r'\bTransformer\s*\(', s)]
    assert len(gpt) == 1 and len(trf) == 1 and gpt[0] is not trf[0], 'one snippet must call GPT( and the other Transformer('
    return {'GPT': gpt[0], 'Transformer': trf[0]}


def test_ac04_the_section_has_exactly_two_snippets_one_for_gpt_and_one_for_transformer():
    """AC-04: exactly two '.. code-block:: python' snippets in the 2.1 section: one calls GPT(, the other Transformer(; each parses as Python."""
    for name, source in readme_snippets().items():
        ast.parse(source)


@pytest.mark.parametrize('name', ['GPT', 'Transformer'])
def test_ac04_the_snippet_runs_as_written_within_60_seconds(name, tmp_path):
    """AC-04: the snippet is run as written in a subprocess (temporary working directory, repository on PYTHONPATH): exit 0 within 60 seconds."""
    source = readme_snippets()[name]
    script = tmp_path / 'snippet_{}.py'.format(name)
    script.write_text(source, encoding = 'utf-8')
    try:
        proc = common.run([sys.executable, str(script)], timeout = TIMEOUT, cwd = str(tmp_path))
    except subprocess.TimeoutExpired:
        pytest.fail('the {} snippet did not finish within {} seconds'.format(name, TIMEOUT))
    assert proc.returncode == 0, proc.stdout[-1500:] + proc.stderr[-2500:]
