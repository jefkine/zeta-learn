# -*- coding: utf-8 -*-
"""FEAT-004 AC-13: training with the objective. (A) a classifier of Dense layers with integer labels (N,), (B) a sequence model
Embedding(V, C) then LayerNormalization giving (N, T, C) logits with labels (N, T), each trained with fit in each of the four
configurations; manual and auto gradients of one batch agree. All weights come from seeded numpy generators."""

import numpy as np
import pytest

import f4common as common

CLASSES, FEATURES = 3, 4
VOCAB, LENGTH     = 5, 4


def task_a(n = 60, seed = 31):
    """ three well separated clusters in four features """
    rng     = np.random.RandomState(seed)
    centers = np.array([[3., 0., -3., 1.], [-3., 3., 0., -1.], [0., -3., 3., 2.]])
    y       = np.arange(n) % CLASSES
    x       = centers[y] + 0.4 * rng.randn(n, FEATURES)
    order   = rng.permutation(n)
    return x[order], y[order].astype(np.int64)


def task_b(n = 40, seed = 32):
    """ the next token is the token plus one, modulo the vocabulary """
    rng = np.random.RandomState(seed)
    x   = rng.randint(0, VOCAB, (n, LENGTH))
    return x.astype(np.float64), ((x + 1) % VOCAB).astype(np.int64)


def build(kind, lr = 0.05):
    if kind == 'a':
        model = common.dense_model(classes = CLASSES, features = FEATURES, hidden = 16, lr = lr)
    else:
        model = common.sequence_model(vocab = VOCAB, length = LENGTH, lr = lr)
    common.seed_params(model.parameters(), 41, 0.5)
    return model


def data(kind):
    return task_a() if kind == 'a' else task_b()


@pytest.mark.parametrize('kind', ['a', 'b'])
@pytest.mark.parametrize('backend_name, mode', common.CONFIGS, ids = common.CONFIG_IDS)
def test_ac13_fit_lowers_the_loss_and_the_classifier_reaches_90_percent(backend_name, mode, kind):
    """AC-13: fit with integer labels for a fixed number of epochs lowers the loss (last epoch below the first, and the loss of the whole set below its value before training) in each configuration, for model A (Dense classifier; final accuracy at least 0.9 on its separable task, measured with evaluate) and model B (Embedding then LayerNormalization, (N, T, C) logits)."""
    common.need(backend_name)
    common.setup(backend_name, mode, 'float64')
    model = build(kind, 0.05 if kind == 'a' else 0.1)
    x, y  = data(kind)
    loss_before, _ = model.test_on_batch(x, y)
    stats = model.fit(x, y, batch_size = 20, epochs = 30 if kind == 'a' else 25, validation_data = (x, y), shuffle_data = True)
    assert len(stats['train_loss']) == len(stats['train_acc']) == len(stats['valid_loss']) == len(stats['valid_acc'])
    assert np.all(np.isfinite([float(v) for v in stats['train_loss']]))
    assert float(stats['train_loss'][-1]) < float(stats['train_loss'][0])
    loss_after, acc_after = model.test_on_batch(x, y)
    assert loss_after < loss_before, (loss_before, loss_after)
    if kind == 'a':
        assert float(stats['train_loss'][-1]) < 0.5 * float(stats['train_loss'][0])
        assert acc_after >= 0.9, acc_after
        result = model.evaluate(x, y, batch_size = 20, shuffle_data = False)
        assert float(np.mean(result['valid_acc'])) >= 0.9, result['valid_acc']
        predicted = np.argmax(common.to_np(model.predict(x)), axis = 1)
        assert float(np.mean(predicted == y)) >= 0.9


@pytest.mark.parametrize('kind', ['a', 'b'])
@pytest.mark.parametrize('backend_name, mode', common.CONFIGS, ids = common.CONFIG_IDS)
def test_ac13_evaluate_returns_the_same_kind_of_statistics_and_python_floats(backend_name, mode, kind):
    """AC-13: evaluate returns the dict of the other objectives (valid_batches, valid_loss, valid_acc), one entry per batch; train_on_batch and test_on_batch return Python floats; predict returns logits (rows are not probabilities: they do not all sum to 1)."""
    common.need(backend_name)
    common.setup(backend_name, mode, 'float64')
    model = build(kind)
    x, y  = data(kind)
    result = model.evaluate(x, y, batch_size = 16, shuffle_data = False)
    expected = -(-len(x) // 16)
    assert sorted(result) == ['valid_acc', 'valid_batches', 'valid_loss'] and result['valid_batches'] == expected
    assert len(result['valid_loss']) == len(result['valid_acc']) == expected
    assert all(type(v) is float for v in result['valid_loss'] + result['valid_acc'])
    loss, acc = model.train_on_batch(x[:16], y[:16], epoch_num = 1, batch_num = 0, batch_size = 16)
    assert type(loss) is float and type(acc) is float
    loss, acc = model.test_on_batch(x[:16], y[:16])
    assert type(loss) is float and type(acc) is float
    if kind == 'a':
        out = common.to_np(model.predict(x))
        assert out.shape == (len(x), CLASSES) and not np.allclose(out.sum(axis = 1), 1.0)


def logits_of(model, x):
    return common.to_np(model.predict(x))


@pytest.mark.parametrize('kind', ['a', 'b'])
@pytest.mark.parametrize('backend_name, mode', common.CONFIGS, ids = common.CONFIG_IDS)
def test_ac13_manual_and_auto_gradients_of_one_batch_agree(backend_name, mode, kind):
    """AC-13: the loss and every parameter gradient of one batch from each configuration equal those of numpy / manual within 1e-8 (float64), and the loss equals the Python-loop reference of the model's own logits."""
    common.need(backend_name)
    x, y = data(kind)
    x, y = x[:12], y[:12]

    def grads(b, m):
        common.setup(b, m, 'float64')
        model = build(kind)
        logits = logits_of(model, x)
        loss, acc, g = common.engine_grads(model, x, y, 'int64')
        return loss, acc, g, logits

    loss_ref, acc_ref, ref, logits_ref = grads('numpy', 'manual')
    assert abs(loss_ref - common.ref_loss(logits_ref, y)) <= 1e-9
    assert abs(acc_ref - common.ref_accuracy(logits_ref, y)) <= 1e-9
    loss, acc, got, _ = grads(backend_name, mode)
    assert abs(loss - loss_ref) <= 1e-8 and abs(acc - acc_ref) <= 1e-9
    assert sorted(got) == sorted(ref) and len(ref) >= 2
    for name in ref:
        common.assert_close(got[name], ref[name], atol = 1e-8, label = name)
    assert all(np.any(g != 0.0) for g in got.values()), 'a gradient is all zero'


@pytest.mark.parametrize('kind', ['a', 'b'])
@pytest.mark.parametrize('backend_name', common.BACKENDS)
def test_ac13_auto_mode_trains_without_the_hand_written_derivative(backend_name, kind, monkeypatch):
    """AC-13 / FR-03: in auto mode (the tape on numpy, torch.autograd on torch) a batch trains with the derivative and backward of every objective and layer replaced by functions that raise; the parameters change."""
    common.need(backend_name)
    common.setup(backend_name, 'auto', 'float64')
    model = build(kind)
    x, y  = data(kind)
    before = common.param_values(model)
    for cls in {type(layer) for layer in model.all_layers()}:
        def raiser(*args, **kwargs):
            raise AssertionError('a hand-written backward pass was called in auto mode')
        monkeypatch.setattr(cls, 'backward', raiser)
    common.forbid_manual_backward(monkeypatch)
    loss, acc = model.train_on_batch(x[:20], y[:20], epoch_num = 1, batch_num = 0, batch_size = 20)
    assert np.isfinite(loss)
    after = common.param_values(model)
    assert any(not np.array_equal(after[n], before[n]) for n in before)


@pytest.mark.parametrize('backend_name, mode', common.CONFIGS, ids = common.CONFIG_IDS)
def test_ac13_a_model_with_no_trainable_parameter_gives_zero_gradients(backend_name, mode):
    """AC-13 / section 8: with every layer frozen the batch still runs: finite loss equal to the reference, parameters bit-for-bit unchanged, no gradient left, as for other objectives."""
    common.need(backend_name)
    common.setup(backend_name, mode, 'float64')
    model = build('a')
    model.trainable = False
    x, y  = data('a')
    logits = logits_of(model, x[:10])
    before = common.param_values(model)
    loss, acc = model.train_on_batch(x[:10], y[:10], epoch_num = 1, batch_num = 0, batch_size = 10)
    assert abs(loss - common.ref_loss(logits, y[:10])) <= 1e-9
    assert all(p.grad is None for p in model.parameters())
    for name, v in common.param_values(model).items():
        assert np.array_equal(v, before[name]), name


@pytest.mark.parametrize('backend_name, mode', common.CONFIGS, ids = common.CONFIG_IDS)
def test_ac13_the_same_class_everywhere_and_a_batch_of_one_train(backend_name, mode):
    """AC-13 / section 8: a batch whose labels are all the same class, and a batch of one sample, give a finite loss and a finite update."""
    common.need(backend_name)
    common.setup(backend_name, mode, 'float64')
    model = build('a')
    x, y  = data('a')
    for xs, ys in [(x[:8], np.full(8, 2, dtype = np.int64)), (x[:1], y[:1])]:
        loss, acc = model.train_on_batch(xs, ys, epoch_num = 1, batch_num = 0, batch_size = len(xs))
        assert np.isfinite(loss) and 0.0 <= acc <= 1.0
        assert all(np.all(np.isfinite(v)) for v in common.param_values(model).values())
