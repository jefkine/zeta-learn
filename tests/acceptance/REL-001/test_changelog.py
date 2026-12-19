# -*- coding: utf-8 -*-
"""REL-001 AC-03: CHANGELOG.md at the repository root.

Format (spec section 4): version headings are second-level headings `## <version> (<ISO date>)`, newest first. The first one must equal
ztlearn.__version__ (so a later release, which adds a heading above, still passes if it also updates the version), and an entry for 2.1.0 must
exist. The 2.1.0 entry (the text up to the next `## ` heading) names every public name of spec section 4 (whole words; the two example file names
literally) and has a sentence saying that no existing public name or behaviour changed."""

import datetime
import os
import re

import pytest

import r1common as common

HEADING = re.compile(r'^## (\d+\.\d+\.\d+) \((\d{4}-\d{2}-\d{2})\)\s*$')


def changelog():
    assert os.path.isfile(os.path.join(common.ROOT, 'CHANGELOG.md')), 'CHANGELOG.md is missing at the repository root'
    return common.read('CHANGELOG.md')


def first_heading(text):
    """ (version, date) of the first line starting with '## ', which must be a version heading with an ISO date """
    for line in text.split('\n'):
        if line.startswith('## '):
            m = HEADING.match(line)
            assert m, 'the first "## " heading is not "## <version> (<ISO date>)": {!r}'.format(line)
            try:
                datetime.date.fromisoformat(m.group(2))
            except ValueError:
                raise AssertionError('not an ISO date: {!r}'.format(m.group(2)))
            return m.group(1), m.group(2)
    raise AssertionError('no "## " heading')


def entry(text, version):
    """ the body of the '## <version> (...)' entry, up to the next '## ' heading """
    m = re.search(r'^## {} \(\d{{4}}-\d{{2}}-\d{{2}}\)\s*$'.format(re.escape(version)), text, re.M)
    assert m, 'no entry for {}'.format(version)
    rest = text[m.end():]
    nxt  = re.search(r'^## ', rest, re.M)
    return rest[:nxt.start()] if nxt else rest


def names_missing(body):
    out = []
    for name in common.CHANGELOG_NAMES:
        if name.endswith('.py'):
            ok = name in body
        else:
            ok = re.search(r'(?<![A-Za-z0-9_]){}(?![A-Za-z0-9_])'.format(re.escape(name)), body) is not None
        if not ok:
            out.append(name)
    return out


def says_nothing_changed(body):
    for sentence in re.split(r'(?<=[.!?])\s+|\n\s*\n', body):
        s = ' '.join(sentence.lower().split())
        if 'no existing public name' in s and re.search(r'behaviou?r', s) and 'chang' in s:
            return True
    return False


def test_ac03_the_checkers_accept_a_good_changelog_and_reject_bad_ones():
    """AC-03 (control of the checkers): a good sample passes; no heading, no date, a non-ISO date and a non-version heading fail; a missing name and a missing sentence are reported."""
    good = '# Changelog\n\n## 2.1.0 (2026-12-18)\n\nAdded A and B. No existing public name or behaviour changed.\n\n## 2.0.0 (2020-01-01)\n\nOld.\n'
    assert first_heading(good) == ('2.1.0', '2026-12-18')
    assert 'A and B' in entry(good, '2.1.0') and 'Old' not in entry(good, '2.1.0')
    assert says_nothing_changed(entry(good, '2.1.0'))
    for bad in ('# Changelog\n\nnothing\n', '## 2.1.0\n', '## 2.1.0 (18-12-2026)\n', '## Unreleased\n', '## 2.1.0 (2026-13-45)\n'):
        with pytest.raises(AssertionError):
            first_heading(bad)
    assert names_missing('Stack Residual') and not says_nothing_changed('We added things.')
    assert not names_missing(' '.join(common.CHANGELOG_NAMES))
    assert names_missing(' '.join(n for n in common.CHANGELOG_NAMES if n != 'Transformer') + ' TransformerBlock') == ['Transformer']


def test_ac03_changelog_exists_and_its_first_heading_is_the_installed_version_with_an_iso_date():
    """AC-03: CHANGELOG.md exists; its first '## ' heading is '## <version> (<ISO date>)', the version equals ztlearn.__version__ and the date is a real date."""
    version, _ = first_heading(changelog())
    from ztlearn.__version__ import __version__
    assert version == __version__


def test_ac03_there_is_an_entry_for_2_1_0_with_an_iso_date():
    """AC-03: an entry '## 2.1.0 (<ISO date>)' exists (it is not the first one once a later release adds a heading above it)."""
    text = changelog()
    m = re.search(r'^## 2\.1\.0 \((\d{4}-\d{2}-\d{2})\)\s*$', text, re.M)
    assert m, 'no 2.1.0 entry'
    datetime.date.fromisoformat(m.group(1))
    assert entry(text, '2.1.0').strip()


def test_ac03_the_2_1_0_entry_names_every_added_public_name():
    """AC-03 / section 4: the 2.1.0 entry contains each of the 29 names listed in the spec (including the two example file names)."""
    assert len(common.CHANGELOG_NAMES) == 29
    assert names_missing(entry(changelog(), '2.1.0')) == []


def test_ac03_the_2_1_0_entry_says_no_existing_public_name_or_behaviour_changed():
    """AC-03 / FR-02: a sentence of the 2.1.0 entry says that no existing public name or behaviour changed."""
    assert says_nothing_changed(entry(changelog(), '2.1.0'))
