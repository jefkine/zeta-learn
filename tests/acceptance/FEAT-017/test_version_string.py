# -*- coding: utf-8 -*-
"""FEAT-017 AC-11 (FR-05, D7): `import ztlearn; ztlearn.__version__` is a str (exactly str) equal to the string of the module file
ztlearn/__version__.py and to the dotted VERSION, in a fresh subprocess, whether the submodule ztlearn.__version__ was imported before the
attribute is read or after, with the default backend and with ZTLEARN_BACKEND=torch; `from ztlearn.__version__ import VERSION, __version__` still
works and gives the module's values; sys.modules['ztlearn.__version__'] is still the module; `python setup.py --version` prints the same string; on
numpy `import ztlearn` leaves torch out of sys.modules.

The expected string is read here from the text of ztlearn/__version__.py (the tuple on its VERSION line), so that a later release does not break
the test. `import ztlearn.__version__ as m` is not supported any more (spec section 4) and is not tested."""

import json
import re
import sys

import pytest

import f17common as common


def file_version():
    text = common.read('ztlearn/__version__.py')
    m = re.search(r'^VERSION\s*=\s*\((\d+),\s*(\d+),\s*(\d+)\)\s*$', text, re.M)
    assert m, text
    return '.'.join(m.groups())


def child(code, backend = 'numpy'):
    """ the JSON that `code` prints on its last line, from a fresh interpreter (-I is not used: PYTHONPATH must reach the repository) """
    extra = {} if backend == 'numpy' else {'ZTLEARN_BACKEND': backend}
    proc  = common.run([sys.executable, '-c', code], timeout = 300, extra_env = extra)
    code_, out, err = common.text_of(proc)
    assert code_ == 0, out[-1500:] + err[-2500:]
    return json.loads(out.strip().splitlines()[-1])


FACTS = ("import json, sys, types\n"
         "{body}\n"
         "import ztlearn\n"
         "top = ztlearn.__version__\n"
         "mod = sys.modules['ztlearn.__version__']\n"
         "print(json.dumps({{'type': type(top).__name__, 'exact_str': type(top) is str, 'top': top if isinstance(top, str) else None,\n"
         "                  'module_string': mod.__version__, 'dotted': '.'.join(map(str, mod.VERSION)), 'is_module': isinstance(mod, types.ModuleType),\n"
         "                  'torch': 'torch' in sys.modules}}))\n")

ORDERS = {
    'plain'              : 'pass',
    'submodule-before'   : 'import ztlearn.__version__',
    'from-import-before' : 'from ztlearn.__version__ import VERSION, __version__',
    'import_module-before': 'import importlib; importlib.import_module("ztlearn.__version__")',
}


@pytest.mark.parametrize('backend', ['numpy', 'torch'])
@pytest.mark.parametrize('order', list(ORDERS))
def test_ac11_the_top_level_version_is_the_string(backend, order):
    """AC-11: in a fresh interpreter, after `import ztlearn` (and, in three of the cases, after the submodule was imported first in another way), ztlearn.__version__ is exactly a str equal to the string of the module file, to the module's __version__ and to the dotted VERSION; sys.modules['ztlearn.__version__'] is still a module."""
    facts = child(FACTS.format(body = ORDERS[order]), backend)
    assert facts['exact_str'] is True, facts
    assert facts['top'] == facts['module_string'] == facts['dotted'] == file_version(), facts
    assert facts['is_module'] is True


def test_ac11_the_submodule_imported_after_the_attribute_was_read_leaves_the_string():
    """AC-11: reading ztlearn.__version__ first and importing the submodule afterwards (import statement, from-import, import_module) leaves the attribute a str, and the from-import gives VERSION as a tuple of three ints and the same string."""
    code = ("import json, sys, importlib\n"
            "import ztlearn\n"
            "first = ztlearn.__version__\n"
            "import ztlearn.__version__\n"
            "from ztlearn.__version__ import VERSION, __version__\n"
            "importlib.import_module('ztlearn.__version__')\n"
            "print(json.dumps({'first': first, 'after': ztlearn.__version__, 'from': __version__, 'VERSION': list(VERSION), 'ints': all(type(p) is int for p in VERSION),\n"
            "                  'str_after': type(ztlearn.__version__) is str}))\n")
    facts = child(code)
    assert facts['first'] == facts['after'] == facts['from'] == file_version(), facts
    assert facts['str_after'] is True and facts['ints'] is True and len(facts['VERSION']) == 3
    assert '.'.join(map(str, facts['VERSION'])) == file_version()


def test_ac11_from_import_of_the_tuple_and_the_string_works_in_a_fresh_interpreter():
    """AC-11: `from ztlearn.__version__ import VERSION, __version__` works as it does today: __version__ is '.'.join(map(str, VERSION))."""
    facts = child("import json\nfrom ztlearn.__version__ import VERSION, __version__\nprint(json.dumps([__version__, list(VERSION)]))\n")
    assert facts[0] == '.'.join(map(str, facts[1])) == file_version()


def test_ac11_on_numpy_importing_ztlearn_does_not_import_torch():
    """AC-11: with the default backend `import ztlearn` and reading the version leave 'torch' out of sys.modules."""
    facts = child(FACTS.format(body = 'pass'))
    assert facts['torch'] is False


def test_ac11_the_file_is_the_one_line_import_and_setup_py_still_reads_the_module_file():
    """AC-11 / section 4: ztlearn/__init__.py has the line `from .__version__ import __version__` and setup.py reads ztlearn/__version__.py (it does not import ztlearn)."""
    assert re.search(r'^from \.__version__ import __version__\s*$', common.read('ztlearn/__init__.py'), re.M)
    setup = common.read('setup.py')
    assert '__version__.py' in setup and not re.search(r'^\s*(import ztlearn|from ztlearn import)', setup, re.M)


def test_ac11_setup_py_prints_the_same_version():
    """AC-11: `python setup.py --version` exits 0 and its last line is the version string of the module file."""
    proc = common.run([sys.executable, 'setup.py', '--version'], timeout = 300)
    code, out, err = common.text_of(proc)
    lines = [l.strip() for l in out.splitlines() if l.strip()]
    assert code == 0 and lines and lines[-1] == file_version(), out[-800:] + err[-800:]
