# -*- coding: utf-8 -*-
"""FEAT-004 AC-11: Trainer's label conversion. The engine (and, in test_on_batch and evaluate, the objective) is wrapped so that what it
receives is recorded; the real method still runs. Data given to the engine is the float type; labels are int64 for this objective and
the float type for every other one."""

import numpy as np
import pytest

import f4common as common

N, FEATURES, CLASSES = 10, 4, 3


def batch(seed = 21):
    rng = np.random.RandomState(seed)
    y   = rng.randint(0, CLASSES, N).astype(np.int64)
    x   = rng.randn(N, FEATURES)
    x[:, 0] = y                                   # the first feature is the label: shuffling must keep the pairs
    return x, y


FORMS = ['int64', 'int32', 'uint8', 'float32', 'float64', 'list']


def as_form(y, form):
    return y.tolist() if form == 'list' else y.astype(form)


@pytest.mark.parametrize('name', common.NEW_NAMES)
@pytest.mark.parametrize('form', FORMS)
@pytest.mark.parametrize('floatx', common.DTYPES)
@pytest.mark.parametrize('backend_name, mode', common.CONFIGS, ids = common.CONFIG_IDS)
def test_ac11_train_on_batch_gives_the_engine_int64_labels_and_float_data(backend_name, mode, floatx, form, name, monkeypatch):
    """AC-11: with this objective train_on_batch gives the engine the labels as an int64 array for every label form (int64, int32, uint8, float32 and float64 whole numbers, a list) with the same values, and the data as floatx, in each configuration and under each floatx."""
    common.need(backend_name)
    common.setup(backend_name, mode, floatx)
    model = common.dense_model(classes = CLASSES, features = FEATURES, loss = name)
    rec   = common.record_calls(monkeypatch)
    x, y  = batch()
    model.train_on_batch(x.astype(np.float64), as_form(y, form), epoch_num = 1, batch_num = 0, batch_size = N)
    assert len(rec.engine_calls) == 1
    data_dtype, label_dtype, label_values, data_values = rec.engine_calls[0]
    assert label_dtype == 'int64', label_dtype
    assert data_dtype == floatx, data_dtype
    assert np.array_equal(label_values, y) and label_values.shape == (N,)
    assert np.allclose(data_values, x.astype(floatx), atol = 1e-6)


@pytest.mark.parametrize('form', ['int64', 'float64', 'list'])
@pytest.mark.parametrize('floatx', common.DTYPES)
@pytest.mark.parametrize('backend_name, mode', common.CONFIGS, ids = common.CONFIG_IDS)
def test_ac11_three_dimensional_labels_reach_the_engine_as_int64(backend_name, mode, floatx, form, monkeypatch):
    """AC-11: labels of shape (N, T) reach the engine as int64 of that shape (sequence model), the token ids of the data as floatx."""
    common.need(backend_name)
    common.setup(backend_name, mode, floatx)
    model = common.sequence_model(vocab = 4, length = 3)
    rec   = common.record_calls(monkeypatch)
    rng   = np.random.RandomState(22)
    x     = rng.randint(0, 4, (6, 3)).astype(np.float64)
    y     = rng.randint(0, 4, (6, 3)).astype(np.int64)
    model.train_on_batch(x, as_form(y, form), epoch_num = 1, batch_num = 0, batch_size = 6)
    data_dtype, label_dtype, label_values, _ = rec.engine_calls[0]
    assert (data_dtype, label_dtype) == (floatx, 'int64') and np.array_equal(label_values, y) and label_values.shape == (6, 3)


@pytest.mark.parametrize('loss, make_labels', [
    ('categorical_crossentropy', lambda y: np.eye(CLASSES)[y]),
    ('mse',                      lambda y: np.eye(CLASSES)[y]),
    ('bce',                      lambda y: np.eye(CLASSES)[y]),
    ('hinge',                    lambda y: np.eye(CLASSES)[y])], ids = ['cce', 'mse', 'bce', 'hinge'])
@pytest.mark.parametrize('form', ['float64', 'int64', 'list'])
@pytest.mark.parametrize('floatx', common.DTYPES)
@pytest.mark.parametrize('backend_name, mode', common.CONFIGS, ids = common.CONFIG_IDS)
def test_ac11_other_objectives_still_get_float_labels(backend_name, mode, floatx, form, loss, make_labels, monkeypatch):
    """AC-11: with categorical_crossentropy, mse, bce and hinge the engine receives the labels as floatx exactly as before (also when given as int64 or a list), and the data as floatx."""
    common.need(backend_name)
    common.setup(backend_name, mode, floatx)
    model = common.dense_model(classes = CLASSES, features = FEATURES, loss = loss, last_activation = 'softmax' if loss == 'categorical_crossentropy' else None)
    rec   = common.record_calls(monkeypatch)
    x, y  = batch()
    labels = make_labels(y)
    labels = labels.tolist() if form == 'list' else labels.astype(form)
    model.train_on_batch(x, labels, epoch_num = 1, batch_num = 0, batch_size = N)
    data_dtype, label_dtype, label_values, _ = rec.engine_calls[0]
    assert (data_dtype, label_dtype) == (floatx, floatx)
    assert np.array_equal(label_values, make_labels(y).astype(floatx))


@pytest.mark.parametrize('name', common.NEW_NAMES)
@pytest.mark.parametrize('form', FORMS)
@pytest.mark.parametrize('floatx', common.DTYPES)
@pytest.mark.parametrize('backend_name, mode', common.CONFIGS, ids = common.CONFIG_IDS)
def test_ac11_test_on_batch_gives_the_objective_int64_labels(backend_name, mode, floatx, form, name, monkeypatch):
    """AC-11: test_on_batch gives the objective's forward and accuracy the labels as int64 (every label form) and the predictions as floatx; loss and accuracy are Python floats equal to the reference of the model's own logits."""
    common.need(backend_name)
    common.setup(backend_name, mode, floatx)
    model = common.dense_model(classes = CLASSES, features = FEATURES, loss = name)
    x, y  = batch()
    logits = common.to_np(model.predict(x))
    rec    = common.record_calls(monkeypatch)
    loss, acc = model.test_on_batch(x, as_form(y, form))
    methods = sorted(c[0] for c in rec.objective_calls)
    assert methods == ['accuracy', 'forward'], methods
    for method, pred_dtype, label_dtype, label_values in rec.objective_calls:
        assert (pred_dtype, label_dtype) == (floatx, 'int64') and np.array_equal(label_values, y), method
    assert type(loss) is float and type(acc) is float
    tol = 1e-9 if floatx == 'float64' else 1e-5
    assert abs(loss - common.ref_loss(logits, y)) <= tol
    assert abs(acc - common.ref_accuracy(logits, y)) <= 1e-6


@pytest.mark.parametrize('loss', ['categorical_crossentropy', 'mse'])
@pytest.mark.parametrize('backend_name, mode', common.CONFIGS, ids = common.CONFIG_IDS)
def test_ac11_test_on_batch_with_other_objectives_gives_float_labels(backend_name, mode, loss, monkeypatch):
    """AC-11: test_on_batch with categorical_crossentropy or mse gives the objective labels as floatx, as before."""
    common.need(backend_name)
    common.setup(backend_name, mode, 'float32')
    model = common.dense_model(classes = CLASSES, features = FEATURES, loss = loss, last_activation = 'softmax' if loss != 'mse' else None)
    rec   = common.record_calls(monkeypatch)
    x, y  = batch()
    model.test_on_batch(x, np.eye(CLASSES)[y].astype(np.float64))
    assert rec.objective_calls and all(c[2] == 'float32' for c in rec.objective_calls)


@pytest.mark.parametrize('shuffle', [True, False])
@pytest.mark.parametrize('floatx', common.DTYPES)
@pytest.mark.parametrize('backend_name, mode', common.CONFIGS, ids = common.CONFIG_IDS)
def test_ac11_fit_and_evaluate_pass_int64_labels_with_shuffling_validation_data_and_a_smaller_last_batch(backend_name, mode, floatx, shuffle, monkeypatch):
    """AC-11: fit (10 samples, batch size 4: batches of 4, 4, 2; shuffling on or off; with validation data) gives the engine int64 labels in every batch, paired with their data (the first data column is the label), the validation call int64 labels, and evaluate does the same; the number of calls is as expected."""
    common.need(backend_name)
    common.setup(backend_name, mode, floatx)
    model = common.dense_model(classes = CLASSES, features = FEATURES)
    rec   = common.record_calls(monkeypatch)
    x, y  = batch()
    xv, yv = batch(23)
    stats = model.fit(x, y, batch_size = 4, epochs = 2, validation_data = (xv, yv), shuffle_data = shuffle)
    assert len(rec.engine_calls) == 6
    sizes = [c[2].shape[0] for c in rec.engine_calls]
    assert sizes == [4, 4, 2, 4, 4, 2]
    for data_dtype, label_dtype, label_values, data_values in rec.engine_calls:
        assert (data_dtype, label_dtype) == (floatx, 'int64')
        assert np.array_equal(data_values[:, 0].astype(np.int64), label_values)
    valid = [c for c in rec.objective_calls if c[0] == 'forward' and c[3].shape[0] == N]
    assert len(valid) == 2 and all(c[2] == 'int64' and np.array_equal(c[3], yv) for c in valid)
    assert sorted(stats) == ['train_acc', 'train_loss', 'valid_acc', 'valid_loss'] and all(len(v) == 2 for v in stats.values())
    assert all(np.isfinite(float(v)) for v in stats['train_loss'] + stats['valid_loss'])

    del rec.objective_calls[:]
    result = model.evaluate(x, y, batch_size = 4, shuffle_data = shuffle)
    assert sorted(result) == ['valid_acc', 'valid_batches', 'valid_loss'] and result['valid_batches'] == 3
    assert len(result['valid_loss']) == len(result['valid_acc']) == 3
    assert all(type(v) is float for v in result['valid_loss'] + result['valid_acc'])
    calls = [c for c in rec.objective_calls if c[0] == 'forward']
    assert sorted(c[3].shape[0] for c in calls) == [2, 4, 4]
    assert all(c[2] == 'int64' for c in rec.objective_calls)


@pytest.mark.parametrize('backend_name, mode', common.CONFIGS, ids = common.CONFIG_IDS)
def test_ac11_recompiling_the_same_model_follows_the_new_loss(backend_name, mode, monkeypatch):
    """AC-11 / section 8: the same model object compiled with categorical_crossentropy, then scce, then mse, then scce again gets float labels, int64 labels, float labels, int64 labels at the engine, following the loss of the last compile."""
    common.need(backend_name)
    common.setup(backend_name, mode, 'float32')
    model = common.dense_model(classes = CLASSES, features = FEATURES, loss = 'categorical_crossentropy')
    rec   = common.record_calls(monkeypatch)
    x, y  = batch()
    onehot = np.eye(CLASSES)[y]
    seen = []
    for loss, labels in [('categorical_crossentropy', onehot), ('scce', y), ('mse', onehot), ('sparse_categorical_crossentropy', y.astype(np.float64))]:
        model.compile(loss = loss, optimizer = common.optimizer(0.01))
        model.train_on_batch(x, labels, epoch_num = 1, batch_num = 0, batch_size = N)
        seen.append(rec.engine_calls[-1][1])
    assert seen == ['float32', 'int64', 'float32', 'int64']


class IntLabelObjective:
    """ a test objective that states the label dtype it needs: the loss is the mean squared logit and ignores the labels """
    label_dtype = 'int32'

    def loss(self, predictions, targets, np_type):
        from ztlearn import backend as B
        return B.mean(B.sum(B.square(predictions), axis = 1))

    def derivative(self, predictions, targets, np_type):
        return 2.0 * predictions / predictions.shape[0]

    def accuracy(self, predictions, targets):
        return 0.0

    @property
    def objective_name(self):
        return 'IntLabelObjective'


class FloatLabelObjective(IntLabelObjective):
    label_dtype = 'float64'


@pytest.mark.parametrize('cls, expected', [(IntLabelObjective, 'int32'), (FloatLabelObjective, 'float64')])
@pytest.mark.parametrize('backend_name, mode', common.CONFIGS, ids = common.CONFIG_IDS)
def test_ac11_the_trainer_reads_label_dtype_from_the_objective_and_names_no_objective(backend_name, mode, cls, expected, monkeypatch):
    """AC-11 / section 4: an objective class that states label_dtype (here a test class registered under a new name, with 'int32' and with 'float64') gets its labels in that dtype from train_on_batch and test_on_batch; the Trainer does not name the sparse objective."""
    from ztlearn.objectives import ObjectiveFunction
    common.need(backend_name)
    common.setup(backend_name, mode, 'float32')
    monkeypatch.setitem(ObjectiveFunction._functions, 'test_label_dtype', cls)
    assert common.objective('test_label_dtype').label_dtype == expected
    model = common.dense_model(classes = CLASSES, features = FEATURES, loss = 'test_label_dtype')
    rec   = common.record_calls(monkeypatch)
    x, y  = batch()
    model.train_on_batch(x, y.astype(np.float64), epoch_num = 1, batch_num = 0, batch_size = N)
    assert rec.engine_calls[-1][1] == expected
    model.test_on_batch(x, y.astype(np.float64))
    assert [c[2] for c in rec.objective_calls] and all(c[2] == expected for c in rec.objective_calls)


@pytest.mark.parametrize('backend_name, mode', common.CONFIGS, ids = common.CONFIG_IDS)
def test_ac11_the_data_batch_stays_the_float_type_for_token_ids(backend_name, mode, monkeypatch):
    """AC-11 / section 15: the data batch (token ids of a sequence model) reaches the engine as floatx, not as an integer, with this objective."""
    common.need(backend_name)
    common.setup(backend_name, mode, 'float32')
    model = common.sequence_model(vocab = 4, length = 3)
    rec   = common.record_calls(monkeypatch)
    rng   = np.random.RandomState(24)
    model.train_on_batch(rng.randint(0, 4, (5, 3)), rng.randint(0, 4, (5, 3)), epoch_num = 1, batch_num = 0, batch_size = 5)
    assert rec.engine_calls[0][0] == 'float32' and rec.engine_calls[0][1] == 'int64'
