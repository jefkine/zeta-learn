# -*- coding: utf-8 -*-
"""REFAC-008 AC-01 (selection), AC-02 (torch stays optional), AC-03 (the surface)."""

import pytest

import t8common as common

SMALL_MODEL = """
import numpy as np
from ztlearn import backend as B
from ztlearn.dl.models import Sequential
from ztlearn.dl.layers import Dense
from ztlearn.optimizers import register_opt
B.seed(1)
model = Sequential(init_method = 'he_uniform')
model.add(Dense(4, activation = 'relu', input_shape = (3,)))
model.add(Dense(2, activation = 'softmax'))
model.compile(loss = 'categorical_crossentropy', optimizer = register_opt(optimizer_name = 'adam', lr = 0.01))
rng = np.random.RandomState(0)
x, y = rng.randn(8, 3), np.eye(2)[rng.randint(0, 2, 8)]
for i in range(3):
    loss, acc = model.train_on_batch(x, y, epoch_num = i + 1, batch_num = i, batch_size = 8)
assert isinstance(loss, float) and np.isfinite(loss)
"""

BLOCKER = """
import sys, importlib.abc
class Block(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path, target = None):
        if name == 'torch' or name.startswith('torch.'):
            raise ImportError("No module named 'torch' (blocked by the test)")
sys.meta_path.insert(0, Block())
"""


# ------------------------------------------------------------------ AC-01

def test_ac01_environment_variable_selects_torch():
    """AC-01: ZTLEARN_BACKEND=torch in a fresh process gives get_backend() == 'torch'; without it the default is numpy."""
    code = "from ztlearn import backend as B; print('BACKEND=' + B.get_backend())"
    proc = common.run_code(code, extra_env = {'ZTLEARN_BACKEND': 'torch'})
    assert proc.returncode == 0, proc.stderr[-2000:]
    assert 'BACKEND=torch' in proc.stdout
    proc = common.run_code(code)
    assert proc.returncode == 0 and 'BACKEND=numpy' in proc.stdout, proc.stderr[-2000:]


def test_ac01_set_backend_torch_and_back():
    """AC-01: set_backend('torch') and set_backend('numpy') switch, and results are tensors / arrays accordingly."""
    import numpy as np
    from ztlearn import backend as B
    assert B.get_backend() == 'numpy'
    B.set_backend('torch')
    assert B.get_backend() == 'torch'
    assert common.is_tensor(B.zeros((2,)))
    B.set_backend('numpy')
    assert B.get_backend() == 'numpy'
    assert type(B.zeros((2,))) is np.ndarray
    B.set_backend('torch')
    B.set_backend('torch')
    assert B.get_backend() == 'torch'


def test_ac01_unknown_name_raises_value_error_listing_both_names():
    """AC-01: an unknown backend name raises ValueError whose message lists numpy and torch; the backend is unchanged."""
    from ztlearn import backend as B
    with pytest.raises(ValueError) as info:
        B.set_backend('nope')
    assert 'numpy' in str(info.value) and 'torch' in str(info.value)
    assert B.get_backend() == 'numpy'
    B.set_backend('torch')
    with pytest.raises(ValueError):
        B.set_backend('jax')
    assert B.get_backend() == 'torch'


@pytest.mark.parametrize('mode', ['manual', 'auto'])
def test_ac01_the_mode_survives_a_switch(mode):
    """AC-01: the differentiation mode is independent of the backend and survives a switch in both directions."""
    from ztlearn import backend as B
    B.set_differentiation(mode)
    B.set_backend('torch')
    assert B.get_differentiation() == mode
    B.set_backend('numpy')
    assert B.get_differentiation() == mode


def test_ac01_each_backend_keeps_its_own_floatx():
    """AC-01: floatx is per backend: setting it on one does not change the other."""
    from ztlearn import backend as B
    B.set_floatx('float64')
    B.set_backend('torch')
    assert B.floatx() == 'float32'
    assert B.dtype(B.zeros((2,))) == 'float32'
    B.set_floatx('float64')
    assert B.dtype(B.zeros((2,))) == 'float64'
    B.set_backend('numpy')
    assert B.floatx() == 'float64'
    B.set_floatx('float32')
    B.set_backend('torch')
    assert B.floatx() == 'float64'


def test_ac01_each_backend_keeps_its_own_generator():
    """AC-01: seeding one backend does not change the other backend's sequence."""
    from ztlearn import backend as B
    B.seed(5)
    first = common.to_np(B.uniform(0., 1., (4,)))
    B.seed(5)
    B.set_backend('torch')
    B.seed(99)
    B.uniform(0., 1., (4,))
    B.set_backend('numpy')
    assert (common.to_np(B.uniform(0., 1., (4,))) == first).all()


# ------------------------------------------------------------------ AC-02

def test_ac02_numpy_backend_never_imports_torch():
    """AC-02: fresh process, numpy backend: after import ztlearn, building and training a model, 'torch' is not in
    sys.modules."""
    code = ("import sys\nimport ztlearn\nassert 'torch' not in sys.modules, 'torch imported by import ztlearn'\n"
            + SMALL_MODEL + "\nassert 'torch' not in sys.modules, 'torch imported by building and training'\n"
            "from ztlearn import autodiff\nB.set_differentiation('auto')\nmodel.train_on_batch(x, y)\n"
            "assert 'torch' not in sys.modules, 'torch imported in auto mode'\nprint('OK')")
    proc = common.run_code(code)
    assert proc.returncode == 0 and 'OK' in proc.stdout, proc.stderr[-2500:]


def test_ac02_with_torch_unimportable_numpy_works_and_selection_raises_import_error():
    """AC-02: with torch made unimportable, import ztlearn and numpy training work, set_backend('torch') raises
    ImportError naming torch and leaves get_backend() == 'numpy'; an unknown name is still a ValueError."""
    code = (BLOCKER + "import ztlearn\n" + SMALL_MODEL + "\n"
            "from ztlearn import backend as B\n"
            "try:\n    B.set_backend('torch')\n    raise SystemExit('no ImportError')\n"
            "except ImportError as error:\n    assert 'torch' in str(error), str(error)\n"
            "assert B.get_backend() == 'numpy'\n"
            "import numpy as np\nassert type(B.zeros((2,))) is np.ndarray\n"
            "try:\n    B.set_backend('nope')\n    raise SystemExit('no ValueError')\nexcept ValueError:\n    pass\n"
            "assert B.get_backend() == 'numpy'\nprint('OK')")
    proc = common.run_code(code)
    assert proc.returncode == 0 and 'OK' in proc.stdout, proc.stdout[-500:] + proc.stderr[-2500:]


def test_ac02_environment_variable_with_torch_unimportable_raises_import_error():
    """AC-02: ZTLEARN_BACKEND=torch with torch unimportable makes the import of the backend raise ImportError naming torch."""
    code = BLOCKER + "try:\n    import ztlearn.backend\nexcept ImportError as error:\n    assert 'torch' in str(error)\n    print('OK')\n"
    proc = common.run_code(code, extra_env = {'ZTLEARN_BACKEND': 'torch'})
    assert proc.returncode == 0 and 'OK' in proc.stdout, proc.stdout[-500:] + proc.stderr[-2500:]


# ------------------------------------------------------------------ AC-03

def test_ac03_torch_backend_all_equals_numpy_backend_all():
    """AC-03: set(torch_backend.__all__) == set(numpy_backend.__all__)."""
    from ztlearn import backend as B
    from ztlearn.backend import numpy_backend
    B.set_backend('torch')
    from ztlearn.backend import torch_backend
    assert set(torch_backend.__all__) == set(numpy_backend.__all__)
    assert len(torch_backend.__all__) == len(set(torch_backend.__all__))


@pytest.mark.parametrize('mode', ['manual', 'auto'])
def test_ac03_every_name_is_callable_on_the_package(mode):
    """AC-03: with torch active every name of __all__ is an attribute of the package and callable (both modes)."""
    from ztlearn import backend as B
    from ztlearn.backend import numpy_backend
    B.set_backend('torch')
    B.set_differentiation(mode)
    missing = [n for n in numpy_backend.__all__ if not callable(getattr(B, n, None))]
    assert not missing, missing


def test_ac03_torch_backend_defines_auto_engine():
    """FR-05: the torch backend module defines a callable auto_engine."""
    from ztlearn import backend as B
    B.set_backend('torch')
    from ztlearn.backend import torch_backend
    assert callable(getattr(torch_backend, 'auto_engine', None))
