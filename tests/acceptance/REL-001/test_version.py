# -*- coding: utf-8 -*-
"""REL-001 AC-01 and AC-02: the version is 2.1.0 in the module, at the top level and in setup.py."""

import sys

import r1common as common


def test_ac01_the_version_string_is_2_1_0():
    """AC-01: ztlearn.__version__ (the string, or the submodule that holds it) and ztlearn.__version__.__version__ are '2.1.0'."""
    import ztlearn
    from ztlearn.__version__ import __version__ as module_string
    top = ztlearn.__version__
    if not isinstance(top, str):
        top = top.__version__
    assert top == '2.1.0'
    assert module_string == '2.1.0'
    assert top == module_string


def test_ac01_version_is_the_tuple_2_1_0_of_three_ints():
    """AC-01: VERSION == (2, 1, 0), a tuple of three int (not bool, not str)."""
    from ztlearn.__version__ import VERSION
    assert VERSION == (2, 1, 0)
    assert len(VERSION) == 3 and all(type(part) is int for part in VERSION)


def test_ac01_the_string_is_made_from_the_tuple():
    """AC-01: the string equals '.'.join(map(str, VERSION))."""
    from ztlearn.__version__ import VERSION, __version__
    assert __version__ == '.'.join(map(str, VERSION))


def test_ac01_the_version_is_defined_in_one_place():
    """Section 6: nothing but ztlearn/__version__.py repeats the number as code: setup.py has no version literal of its own (it reads the module)."""
    text = common.read('setup.py')
    assert '2.1.0' not in text
    assert "__version__.py" in text


def test_ac02_setup_py_reports_2_1_0():
    """AC-02: `python setup.py --version` in a subprocess exits 0 and prints 2.1.0 as its last line."""
    proc = common.run([sys.executable, 'setup.py', '--version'], timeout = 300)
    lines = [l.strip() for l in proc.stdout.splitlines() if l.strip()]
    assert proc.returncode == 0, proc.stdout[-1500:] + proc.stderr[-1500:]
    assert lines and lines[-1] == '2.1.0', proc.stdout[-1500:]
