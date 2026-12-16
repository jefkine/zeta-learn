# -*- coding: utf-8 -*-
"""FEAT-007 AC-04 (training) and the parts of FR-03 that go through fit.

The task (f7common.count_data): cyclic counting from a random start, the next token is (token + 1) mod VOCAB. The model is GPT(VOCAB, SEQ,
EMB, BLOCKS, HEADS) compiled without a loss; every parameter from a seeded numpy generator keyed by its name; adam; float64. The
settings are the named constants at the top of f7common.py."""

import numpy as np
import pytest

import f7common as common


def test_ac04_compile_without_a_loss_uses_sparse_categorical_crossentropy():
    """AC-04 / FR-03: compile() with no argument sets model.loss to 'sparse_categorical_crossentropy' and an objective that wants integer labels (label_dtype 'int64'); the optimizer stays the default of Sequential.compile."""
    from ztlearn.objectives import ObjectiveFunction
    common.setup('numpy', 'manual', 'float64')
    model = common.make_gpt()
    model.compile()
    assert model.loss == 'sparse_categorical_crossentropy'
    assert model.objective.label_dtype == 'int64'
    assert type(model.objective) is type(ObjectiveFunction('sparse_categorical_crossentropy'))
    assert model.optimizer is not None


def test_ac04_an_explicit_loss_is_kept():
    """AC-04 / FR-03: only the default loss differs: compile(loss = 'categorical_crossentropy') and compile('scce') keep the loss given."""
    common.setup('numpy', 'manual', 'float64')
    model = common.make_gpt()
    model.compile(loss = 'categorical_crossentropy')
    assert model.loss == 'categorical_crossentropy'
    model.compile('scce', optimizer = common.optimizer())
    assert model.loss == 'scce'


def test_ac04_the_loss_of_one_batch_is_the_sparse_cross_entropy_of_the_logits():
    """AC-04: the loss that train_on_batch reports on a fresh model is the sum over positions of the mean over the batch of -log softmax(logits)[label] (objectives sum over the non-batch axes), computed here in plain Python from the logits."""
    import math
    common.setup('numpy', 'manual', 'float64')
    model = common.task_model()
    x, y = common.count_data(8, 3)
    logits = common.to_np(model.forward(x, training = False)).tolist()
    total = 0.0
    for n in range(8):
        for t in range(common.SEQ):
            row = logits[n][t]
            m = max(row)
            lse = m + math.log(math.fsum(math.exp(v - m) for v in row))
            total += lse - row[int(y[n, t])]
    want = total / 8
    got, _ = model.train_on_batch(x, y, epoch_num = 0, batch_num = 1, batch_size = 8)
    assert abs(float(got) - want) <= 1e-9 * max(1.0, abs(want)), (got, want)


@pytest.mark.parametrize('positional', common.POSITIONALS)
@pytest.mark.parametrize('backend_name, mode', common.CONFIGS, ids = common.CONFIG_IDS)
def test_ac04_training_lowers_the_loss_and_reaches_the_held_out_accuracy_and_generation_continues_the_sequence(backend_name, mode, positional):
    """AC-04: in each of the four configurations, with both positional layers, after EPOCHS epochs of next-token training the mean loss of the last epoch is below that of the first, the next-token accuracy on held-out sequences (another seed) is at least ACCURACY_MIN (0.9), and greedy generation from held-out prompts of PROMPT_LEN tokens continues the counting: at least ACCURACY_MIN of the NEW_TOKENS generated tokens per prompt are the right ones (the window slides, NEW_TOKENS > SEQ - PROMPT_LEN)."""
    common.setup(backend_name, mode, 'float64')
    model = common.task_model(positional)
    xe, ye = common.count_data(common.EVAL_N, common.EVAL_SEED)
    before = common.task_accuracy(model, xe, ye)
    losses = common.train_task(model)
    assert len(losses) == common.EPOCHS and np.all(np.isfinite(losses))
    assert losses[-1] < losses[0], (losses[0], losses[-1])
    acc = common.task_accuracy(model, xe, ye)
    assert acc >= common.ACCURACY_MIN, (acc, before, losses[0], losses[-1])

    prompts = xe[:16, :common.PROMPT_LEN]
    out = model.generate(prompts, common.NEW_TOKENS, temperature = 0)
    assert out.shape == (16, common.PROMPT_LEN + common.NEW_TOKENS) and out.dtype == np.int64
    assert np.array_equal(out[:, :common.PROMPT_LEN], prompts)
    want = (prompts[:, -1:] + 1 + np.arange(common.NEW_TOKENS)[None, :]) % common.VOCAB
    right = float(np.mean(out[:, common.PROMPT_LEN:] == want))
    assert right >= common.ACCURACY_MIN, right


def test_ac04_the_task_needs_the_model_to_learn_the_untrained_model_is_far_below_the_threshold():
    """AC-04 (control): before training, the held-out accuracy of the seeded model is below ACCURACY_MIN (the threshold is not met by chance)."""
    common.setup('numpy', 'manual', 'float64')
    model = common.task_model()
    xe, ye = common.count_data(common.EVAL_N, common.EVAL_SEED)
    assert common.task_accuracy(model, xe, ye) < common.ACCURACY_MIN


@pytest.mark.parametrize('backend_name', common.BACKENDS)
def test_ac04_fit_evaluate_and_predict_work_as_for_any_sequential(backend_name):
    """AC-04 / FR-03: fit on numpy arrays runs and returns finite statistics of the right length, with a validation set; evaluate returns losses, test_on_batch and predict work, and the training loss falls."""
    common.setup(backend_name, 'manual', 'float64')
    model = common.task_model()
    x, y = common.count_data(64, common.TRAIN_SEED)
    xe, ye = common.count_data(32, common.EVAL_SEED)
    stats = model.fit(x, y, batch_size = 16, epochs = 6, validation_data = (xe, ye), shuffle_data = False)
    assert len(stats['train_loss']) == 6 and np.all(np.isfinite(stats['train_loss'])) and len(stats['valid_loss']) == 6
    assert float(stats['train_loss'][-1]) < float(stats['train_loss'][0])
    ev = model.evaluate(xe, ye, batch_size = 16, shuffle_data = False)
    assert len(ev['valid_loss']) == 2 and np.all(np.isfinite(ev['valid_loss']))
    loss, acc = model.test_on_batch(xe, ye)
    assert np.isfinite(loss) and np.isfinite(acc)
    assert common.to_np(model.predict(xe)).shape == (32, common.SEQ, common.VOCAB)


@pytest.mark.parametrize('positional', common.POSITIONALS)
def test_ac04_manual_and_auto_gradients_of_one_batch_agree(positional):
    """AC-04: for one batch of the model (dropout = 0.0, float64, numpy) the tape engine's gradients equal the manual engine's within 1e-8, parameter by parameter, and so does the loss; the gradient names are exactly the parameter names."""
    x, y = common.count_data(16, common.TRAIN_SEED)
    got = {}
    for mode in ('manual', 'auto'):
        common.setup('numpy', mode, 'float64')
        model = common.task_model(positional)
        got[mode] = common.engine_grads(model, x, y, label_dtype = model.objective.label_dtype)
    assert abs(got['auto'][0] - got['manual'][0]) <= 1e-8
    assert sorted(got['auto'][1]) == sorted(got['manual'][1]) == common.expected_names(common.BLOCKS, positional)
    for n in got['manual'][1]:
        common.assert_close(got['auto'][1][n], got['manual'][1][n], 1e-8, n)
    assert any(np.any(g != 0) for g in got['manual'][1].values())


@pytest.mark.parametrize('mode', ['manual', 'auto'])
def test_ac04_torch_gradients_of_one_batch_equal_numpy_manual(mode):
    """AC-04: the gradients of torch (manual and auto) for one batch equal numpy manual's within 1e-8 (float64), and so does the loss."""
    common.need('torch')
    x, y = common.count_data(16, common.TRAIN_SEED)
    common.setup('numpy', 'manual', 'float64')
    model = common.task_model()
    want  = common.engine_grads(model, x, y, label_dtype = model.objective.label_dtype)
    common.setup('torch', mode, 'float64')
    model = common.task_model()
    got   = common.engine_grads(model, x, y, label_dtype = model.objective.label_dtype)
    assert abs(float(got[0]) - float(want[0])) <= 1e-8
    assert sorted(got[1]) == sorted(want[1])
    for n in want[1]:
        common.assert_close(got[1][n], want[1][n], 1e-8, n)


def test_ac04_a_model_with_dropout_trains_and_predict_is_deterministic():
    """AC-04 / section 8: a GPT with dropout = 0.2 trains (finite loss, every parameter changes in two batches) and predict (training = False) gives the same values twice."""
    common.setup('numpy', 'manual', 'float64')
    model = common.gpt_class()(common.VOCAB, common.SEQ, common.EMB, common.BLOCKS, common.HEADS, dropout = 0.2)
    model.compile(optimizer = common.optimizer())
    common.seed_task(model)
    before = common.param_values(model)
    x, y = common.count_data(32, common.TRAIN_SEED)
    for i in range(2):
        loss, _ = model.train_on_batch(x, y, epoch_num = i + 1, batch_num = i, batch_size = 32)
        assert np.isfinite(loss)
    after = common.param_values(model)
    assert all(not np.array_equal(before[n], after[n]) for n in before)
    xe, _ = common.count_data(8, common.EVAL_SEED)
    assert np.array_equal(common.to_np(model.predict(xe)), common.to_np(model.predict(xe)))
