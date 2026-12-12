# -*- coding: utf-8 -*-
"""REFAC-006 AC-01, AC-02: choosing the differentiation mode."""

import sys

import pytest

import a6common as common

GET = "from ztlearn import backend as B; print('MODE=' + B.get_differentiation())"


def mode_of(proc):
    assert proc.returncode == 0, proc.stdout[-800:] + proc.stderr[-1500:]
    lines = [l for l in proc.stdout.splitlines() if l.startswith('MODE=')]
    assert lines, proc.stdout + proc.stderr[-800:]
    return lines[-1][len('MODE='):]


def test_ac01_fresh_process_is_manual():
    """AC-01: with ZTLEARN_DIFF unset, B.get_differentiation() is 'manual'."""
    assert mode_of(common.run_code(GET)) == 'manual'


def test_ac01_empty_variable_is_manual():
    """AC-01: ZTLEARN_DIFF set to the empty string means 'manual'."""
    assert mode_of(common.run_code(GET, extra_env = {'ZTLEARN_DIFF': ''})) == 'manual'


def test_ac01_env_auto_is_auto():
    """AC-01: ZTLEARN_DIFF=auto gives 'auto'."""
    assert mode_of(common.run_code(GET, extra_env = {'ZTLEARN_DIFF': 'auto'})) == 'auto'


def test_ac01_env_manual_is_manual():
    """AC-01: ZTLEARN_DIFF=manual gives 'manual'."""
    assert mode_of(common.run_code(GET, extra_env = {'ZTLEARN_DIFF': 'manual'})) == 'manual'


def test_ac01_unknown_env_value_fails_import():
    """AC-01: ZTLEARN_DIFF=nope makes `import ztlearn` raise ValueError naming manual and auto."""
    proc = common.run_code('import ztlearn', extra_env = {'ZTLEARN_DIFF': 'nope'})
    assert proc.returncode != 0
    last = proc.stderr.strip().splitlines()[-1]
    assert last.startswith('ValueError'), proc.stderr[-1500:]
    assert 'manual' in last and 'auto' in last, last


def test_ac01_set_differentiation_rejects_unknown_value(B):
    """AC-01: set_differentiation('nope') raises ValueError naming both modes and leaves the mode."""
    B.set_differentiation('manual')
    with pytest.raises(ValueError) as info:
        B.set_differentiation('nope')
    assert 'manual' in str(info.value) and 'auto' in str(info.value)
    assert B.get_differentiation() == 'manual'

    B.set_differentiation('auto')
    with pytest.raises(ValueError):
        B.set_differentiation('nope')
    assert B.get_differentiation() == 'auto'


def test_ac01_set_and_get_round_trip(B):
    """4.1: set_differentiation('auto') then ('manual') are both reflected by get_differentiation."""
    B.set_differentiation('auto')
    assert B.get_differentiation() == 'auto'
    B.set_differentiation('manual')
    assert B.get_differentiation() == 'manual'


@pytest.mark.parametrize('bad', ['AUTO', '', None, 1, 'Manual'])
def test_ac01_set_differentiation_rejects_other_values(B, bad):
    """AC-01: anything that is not exactly 'manual' or 'auto' raises ValueError and leaves the mode."""
    B.set_differentiation('manual')
    with pytest.raises(ValueError):
        B.set_differentiation(bad)
    assert B.get_differentiation() == 'manual'


def test_ac02_manual_mode_has_no_wrappers(B):
    """AC-02: in manual mode getattr(B, name) is the numpy backend's own function object for every name in __all__."""
    from ztlearn.backend import numpy_backend
    B.set_differentiation('manual')
    assert len(numpy_backend.__all__) > 80
    wrapped = [n for n in numpy_backend.__all__ if getattr(B, n) is not getattr(numpy_backend, n)]
    assert not wrapped, wrapped


def test_ac02_manual_after_auto_has_no_wrappers(B):
    """AC-02: switching to auto and back to manual restores the unwrapped functions."""
    from ztlearn.backend import numpy_backend
    B.set_differentiation('auto')
    B.set_differentiation('manual')
    wrapped = [n for n in numpy_backend.__all__ if getattr(B, n) is not getattr(numpy_backend, n)]
    assert not wrapped, wrapped


def test_ac02_record_raises_in_manual_mode(B):
    """AC-02: autodiff.record() raises RuntimeError mentioning auto in manual mode."""
    from ztlearn import autodiff
    B.set_differentiation('manual')
    with pytest.raises(RuntimeError) as info:
        with autodiff.record():
            pass
    assert 'auto' in str(info.value)


def test_ac02_autodiff_all():
    """4.2: ztlearn.autodiff.__all__ is exactly ['Variable', 'record', 'backward', 'gradient']."""
    from ztlearn import autodiff
    assert list(autodiff.__all__) == ['Variable', 'record', 'backward', 'gradient']
    for name in autodiff.__all__:
        assert hasattr(autodiff, name)


def test_ac02_manual_mode_computes_without_variables(B):
    """FR-07: in manual mode a training batch runs and creates no Variable."""
    from ztlearn import autodiff
    B.set_differentiation('manual')
    with common.VariableCounter() as counter:
        model = common.make_model('mlp')
        common.train(model, 'mlp', 0, 2)
    assert counter.count == 0
    assert common.live_variables() == 0
