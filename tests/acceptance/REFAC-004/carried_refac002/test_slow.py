# -*- coding: utf-8 -*-
"""REFAC-002 acceptance tests that run for a long time (AC-32, AC-33). Marked slow."""

import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

HERE     = Path(__file__).resolve().parent
ROOT     = HERE.parents[3]
EXAMPLES = ROOT / 'examples'

SCRIPTS = (['digits/digits_cnn.py', 'digits/digits_mlp.py', 'digits/digits_perceptron.py', 'digits/digits_pca.py'] +
           ['iris/iris_kmeans_clustering.py', 'iris/iris_logistic_regression.py', 'iris/iris_mlp.py',
            'iris/iris_pca.py', 'iris/iris_perceptron.py'] +
           ['boston/boston_elastic_regression.py', 'boston/boston_linear_regression.py',
            'boston/boston_polynomial_regression.py'] +
           ['pima_indians/pima_indians_kmeans_clustering.py', 'pima_indians/pima_indians_logistic_regression.py',
            'pima_indians/pima_indians_pca.py'] +
           ['optimizations/optimization.py', 'optimizations/opt_viz.py'])


def sequence_scripts():
    return sorted(str(p.relative_to(EXAMPLES)) for p in (EXAMPLES / 'sequences').glob('*.py'))


@pytest.mark.slow
@pytest.mark.parametrize('script', SCRIPTS + ['sequences/*'])
def test_ac32_example_script_runs(script):
    """AC-32: the script exits 0 within 600 s when run from its own directory with MPLBACKEND=Agg."""
    scripts = sequence_scripts() if script == 'sequences/*' else [script]
    if script == 'sequences/*':
        assert len(scripts) == 3, scripts
    for rel in scripts:
        path = EXAMPLES / rel
        assert path.exists(), rel
        env = dict(os.environ, MPLBACKEND = 'Agg')
        proc = subprocess.run([sys.executable, path.name], cwd = str(path.parent), env = env,
                              capture_output = True, text = True, timeout = 600)
        assert proc.returncode == 0, '{}\n{}'.format(rel, proc.stderr[-2500:])


@pytest.mark.slow
def test_ac33_digits_cnn_reaches_97_percent(monkeypatch):
    """AC-33: the digits CNN trained after np.random.seed(0) reaches >= 0.97 test accuracy."""
    import matplotlib
    matplotlib.use('Agg')
    monkeypatch.chdir(EXAMPLES / 'digits')
    from ztlearn.utils import train_test_split, one_hot, unhot
    from ztlearn.optimizers import Adam, register_opt            # names the example may use
    from ztlearn.dl.models import Sequential
    from ztlearn.datasets.digits import fetch_digits
    from ztlearn.dl.layers import BatchNormalization, Conv2D, Dropout, Dense, Flatten, MaxPooling2D

    # the optimizer exactly as the example script defines it after this task
    src = (EXAMPLES / 'digits' / 'digits_cnn.py').read_text()
    m   = re.search(r'^opt\s*=\s*(.+)$', src, re.M)
    assert m, 'no single-line "opt = ..." definition in examples/digits/digits_cnn.py'
    opt = eval(m.group(1), {'Adam': Adam, 'register_opt': register_opt})

    from ztlearn import backend as B
    B.seed(0)
    data = fetch_digits()
    train_data, test_data, train_label, test_label = train_test_split(data.data, data.target,
                                                                      test_size = 0.33, random_seed = 5)
    model = Sequential(init_method = 'he_uniform')
    model.add(Conv2D(filters = 32, kernel_size = (3, 3), activation = 'relu', input_shape = (1, 8, 8), padding = 'same'))
    model.add(Dropout(0.25))
    model.add(BatchNormalization())
    model.add(Conv2D(filters = 64, kernel_size = (3, 3), activation = 'relu', padding = 'same'))
    model.add(MaxPooling2D(pool_size = (2, 2)))
    model.add(Dropout(0.25))
    model.add(BatchNormalization())
    model.add(Flatten())
    model.add(Dense(256, activation = 'relu'))
    model.add(Dropout(0.5))
    model.add(BatchNormalization())
    model.add(Dense(10, activation = 'softmax'))
    model.compile(loss = 'categorical_crossentropy', optimizer = opt)

    model.fit(train_data.reshape(-1, 1, 8, 8), one_hot(train_label), batch_size = 128, epochs = 12,
              validation_data = (test_data.reshape(-1, 1, 8, 8), one_hot(test_label)), shuffle_data = True)
    predictions = unhot(model.predict(test_data.reshape(-1, 1, 8, 8), True))
    accuracy = float(np.mean(predictions == test_label))
    assert accuracy >= 0.97, accuracy
