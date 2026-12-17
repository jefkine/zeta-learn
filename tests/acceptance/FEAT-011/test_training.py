# -*- coding: utf-8 -*-
"""FEAT-011 AC-09: training and generation with tied weights, and the parts of FR-05 that go through fit, generate and the trainable setter.

The task (f11common.count_data): cyclic counting from a random start, the next token is (token + 1) mod VOCAB. The model is
GPT(VOCAB, SEQ, EMB, BLOCKS, HEADS, units = HIDDEN, tie_weights = True), compiled without a loss, weights from a seeded numpy generator keyed by
name (the token table with standard deviation EMBEDDING_SCALE), adam, float64. The bounds are the named constants at the top of f11common.py:
the loss of the last of EPOCHS epochs is at most LOSS_FACTOR times that of the first, accuracy at least ACCURACY_MIN."""

import numpy as np
import pytest

import f11common as common

V, ML = 7, 5


@pytest.mark.parametrize('backend_name, mode', common.CONFIGS, ids = common.CONFIG_IDS)
def test_ac09_training_lowers_the_loss_and_greedy_generation_continues_the_sequence(backend_name, mode):
    """AC-09: in each of the four configurations, after EPOCHS epochs on the counting task the mean loss of the last epoch is at most
    LOSS_FACTOR times that of the first, the held-out next-token accuracy is at least ACCURACY_MIN, and greedy generate from held-out prompts
    of 3 tokens continues the counting: at least ACCURACY_MIN of the 10 generated tokens per prompt are the right ones (the window slides:
    10 > 8 - 3); the output is int64 of shape (16, 13) and starts with the prompt."""
    common.setup(backend_name, mode, 'float64')
    model = common.task_model()
    assert model.tie_weights is True and type(model.layers[-1]).__name__ == 'TiedDense'
    xe, ye = common.count_data(common.EVAL_N, common.EVAL_SEED)
    before = common.task_accuracy(model, xe, ye)
    losses = common.train_task(model)
    assert len(losses) == common.EPOCHS and np.all(np.isfinite(losses))
    assert losses[-1] <= common.LOSS_FACTOR * losses[0], (losses[0], losses[-1])
    acc = common.task_accuracy(model, xe, ye)
    assert acc >= common.ACCURACY_MIN, (acc, before, losses)
    prompts = xe[:16, :common.PROMPT_LEN]
    out = model.generate(prompts, common.NEW_TOKENS, temperature = 0)
    assert out.shape == (16, common.PROMPT_LEN + common.NEW_TOKENS) and out.dtype == np.int64
    assert np.array_equal(out[:, :common.PROMPT_LEN], prompts)
    want  = (prompts[:, -1:] + 1 + np.arange(common.NEW_TOKENS)[None, :]) % common.VOCAB
    right = float(np.mean(out[:, common.PROMPT_LEN:] == want))
    assert right >= common.ACCURACY_MIN, right


def test_ac09_the_untrained_model_is_far_below_the_threshold():
    """AC-09 (control): before training, the held-out accuracy of the seeded tied model is below ACCURACY_MIN, so the bound is not met by
    chance."""
    common.setup('numpy', 'manual', 'float64')
    model = common.task_model()
    xe, ye = common.count_data(common.EVAL_N, common.EVAL_SEED)
    assert common.task_accuracy(model, xe, ye) < common.ACCURACY_MIN


def test_ac09_the_shared_matrix_is_trained_and_there_is_no_other_output_matrix():
    """AC-09: after training, the embedding weights differ from their start values, the model's parameter names are those of a tied GPT
    (no dense_1), and the attention and the final norm's gain changed as well (the gradient reaches the whole model)."""
    common.setup('numpy', 'manual', 'float64')
    model = common.task_model()
    before = common.param_values(model)
    common.train_task(model, epochs = 2)
    after = common.param_values(model)
    assert sorted(after) == common.expected_names(common.BLOCKS, None, tie = True)
    assert not np.array_equal(before['embedding_1/weights'], after['embedding_1/weights'])
    assert not np.array_equal(before['transformerblock_1/attention/query/weights'], after['transformerblock_1/attention/query/weights'])
    assert not np.array_equal(before['layernormalization_1/gamma'], after['layernormalization_1/gamma'])


@pytest.mark.parametrize('backend_name', common.BACKENDS)
def test_ac09_fit_evaluate_and_predict_work_as_for_any_sequential(backend_name):
    """AC-09 / FR-05: fit on numpy arrays returns finite statistics of the right length, with a validation set; the training loss falls;
    evaluate returns losses, test_on_batch and predict work, on both backends, for a tied model."""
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
    assert model.layers[0].tied_gradient is None


def test_ac09_compile_without_a_loss_uses_sparse_categorical_crossentropy():
    """AC-09 / FR-05: compile() of a tied model sets loss 'sparse_categorical_crossentropy' with an objective that wants int64 labels."""
    common.setup('numpy', 'manual', 'float64')
    model = common.make_gpt(common.EQ, tie_weights = True)
    model.compile()
    assert model.loss == 'sparse_categorical_crossentropy' and model.objective.label_dtype == 'int64'


@pytest.mark.parametrize('mode', ['manual', 'auto'])
def test_ac09_a_model_with_dropout_and_one_with_experts_train(mode):
    """AC-09 / section 8: a tied model with dropout = 0.2 trains (finite loss in two steps, the embedding changes; predict gives the same values
    twice) and so does a tied model with experts (num_experts = 3, expert_top_k = 2), in both modes; num_layers = 1 is covered by the task model."""
    common.setup('numpy', mode, 'float64')
    base = dict(vocab_size = common.VOCAB, max_length = common.SEQ, embedding_dim = common.EMB, num_layers = 2, num_heads = common.HEADS)
    x, y = common.count_data(32, common.TRAIN_SEED)
    for extra in (dict(dropout = 0.2), dict(num_experts = 3, expert_top_k = 2)):
        model = common.make_gpt(base, tie_weights = True, **extra)
        model.compile(optimizer = common.optimizer())
        common.seed_task(model)
        before = common.param_values(model)
        for i in range(2):
            loss, _ = model.train_on_batch(x, y, epoch_num = i + 1, batch_num = i, batch_size = 32)
            assert np.isfinite(loss)
        after = common.param_values(model)
        assert not np.array_equal(before['embedding_1/weights'], after['embedding_1/weights'])
        assert np.array_equal(common.to_np(model.predict(x[:4])), common.to_np(model.predict(x[:4])))


# ------------------------------------------------------------------ generate

def sample_model(**extra):
    model = common.make_gpt(dict(vocab_size = V, max_length = 6, embedding_dim = 8, num_layers = 2, num_heads = 2), tie_weights = True, **extra)
    common.seed_random(model, 7, 0.8)
    return model


@pytest.mark.parametrize('backend_name', common.BACKENDS)
@pytest.mark.parametrize('prompt_len', [1, 3, 6, 10], ids = ['one', 'short', 'max_length', 'longer-than-max_length'])
def test_ac09_sampling_returns_tokens_in_range_with_the_right_shape(backend_name, prompt_len):
    """AC-09 / section 8: generate with sampling (temperature 1.0, with top_k = 3 and without) on a tied model returns int64 tokens in
    [0, vocab_size) of shape (prompt_len + 7,) for a 1-D prompt and (N, prompt_len + 7) for a 2-D prompt, starting with the prompt, also for a
    prompt longer than max_length (6)."""
    common.setup(backend_name, 'manual', 'float64')
    model = sample_model()
    rows  = common.tokens_np(3, prompt_len, V, seed = 5)
    for kwargs in (dict(temperature = 1.0), dict(temperature = 0.7, top_k = 3)):
        out = model.generate(rows, 7, **kwargs)
        assert out.shape == (3, prompt_len + 7) and out.dtype == np.int64
        assert np.array_equal(out[:, :prompt_len], rows) and out.min() >= 0 and out.max() < V
        single = model.generate(rows[0], 7, **kwargs)
        assert single.shape == (prompt_len + 7,) and single.min() >= 0 and single.max() < V


def test_ac09_sampling_is_repeatable_with_the_seed_and_varies_with_it():
    """AC-09: the same B.seed gives the same sampled continuation, another seed gives another one (a tied model)."""
    common.setup('numpy', 'manual', 'float64')
    from ztlearn import backend as B
    model = sample_model()
    rows  = common.tokens_np(2, 3, V, seed = 5)
    B.seed(3)
    a = model.generate(rows, 12, temperature = 1.0)
    B.seed(3)
    b = model.generate(rows, 12, temperature = 1.0)
    B.seed(4)
    c = model.generate(rows, 12, temperature = 1.0)
    assert np.array_equal(a, b) and not np.array_equal(a, c)


def reference_greedy(model, rows, new_tokens, max_length):
    """ the loop of the FEAT-007 spec: crop to the last max_length tokens, forward, the last position, the first index of the largest logit """
    rows = [list(map(int, r)) for r in rows]
    for _ in range(new_tokens):
        ctx    = np.array([r[max(0, len(r) - max_length):] for r in rows], dtype = np.int64)
        logits = common.to_np(model.forward(ctx, training = False))[:, -1, :].tolist()
        for r, row in zip(rows, logits):
            best = 0
            for i, v in enumerate(row):
                if v > row[best]:
                    best = i
            r.append(best)
    return np.array(rows, dtype = np.int64)


@pytest.mark.parametrize('backend_name', common.BACKENDS)
def test_ac09_greedy_generate_equals_the_reference_loop_also_for_a_long_prompt(backend_name):
    """AC-09 / FR-05: greedy generate of a tied model equals the plain loop written from the model's own forward (window of the last
    max_length tokens, argmax of the last position), for a prompt shorter than, equal to and longer than max_length, and for 1-D prompts."""
    common.setup(backend_name, 'manual', 'float64')
    model = sample_model()
    for length in (2, 6, 9):
        rows = common.tokens_np(3, length, V, seed = 6)
        got  = model.generate(rows, 8, temperature = 0)
        assert np.array_equal(got, reference_greedy(model, rows, 8, 6)), length
        assert np.array_equal(model.generate(rows[0], 8, temperature = 0), got[0])


def test_ac09_generate_and_predict_change_no_parameter_and_leave_no_hand_over():
    """AC-09 / section 8: generate and predict change no parameter and no gradient, and leave the embedding's tied_gradient None."""
    common.setup('numpy', 'manual', 'float64')
    model = sample_model()
    before = common.param_values(model)
    model.generate(common.tokens_np(2, 3, V), 5, temperature = 0.8, top_k = 2)
    model.predict(common.tokens_np(2, 6, V))
    after = common.param_values(model)
    assert common.same_values(before, after)
    assert model.layers[0].tied_gradient is None and all(p.grad is None for p in model.parameters())


@pytest.mark.parametrize('backend_name', common.BACKENDS)
def test_ac09_the_logits_at_a_position_do_not_depend_on_later_tokens(backend_name):
    """AC-09 / section 8: for a tied model (float64), changing the tokens after position t leaves the logits at positions 0..t unchanged
    (within 1e-12), for every t; the logits after t do change."""
    common.setup(backend_name, 'manual', 'float64')
    model = sample_model()
    x = common.tokens_np(4, 6, V, seed = 8)
    base = common.to_np(model.forward(x, training = False))
    for t in range(5):
        other = x.copy()
        other[:, t + 1:] = (other[:, t + 1:] + 1 + t) % V
        assert not np.array_equal(other, x)
        moved = common.to_np(model.forward(other, training = False))
        common.assert_close(moved[:, :t + 1], base[:, :t + 1], 1e-12, 'logits up to {}'.format(t))
        assert not np.allclose(moved[:, t + 1:], base[:, t + 1:], atol = 1e-6)


# ------------------------------------------------------------------ freezing

def fit_steps(model, steps = 2):
    x, y = common.tokens_np(8, 6, V, seed = 4), common.tokens_np(8, 6, V, seed = 5)
    for i in range(steps):
        loss, _ = model.train_on_batch(x, y, epoch_num = i + 1, batch_num = i, batch_size = 8)
        assert np.isfinite(float(loss))


@pytest.mark.parametrize('backend_name, mode', common.CONFIGS, ids = common.CONFIG_IDS)
def test_ac09_a_frozen_tied_model_does_not_change_in_fit(backend_name, mode):
    """AC-09 / section 8: after model.trainable = False every parameter (the embedding's too) is not trainable and stays bit-identical over
    two training steps and over a call of fit (finite loss, no gradient left, no hand-over held); after trainable = True the same steps
    change the embedding weights, in each of the four configurations."""
    common.setup(backend_name, mode, 'float64')
    model = sample_model()
    model.compile(optimizer = common.optimizer())
    model.trainable = False
    assert all(not p.trainable for p in model.parameters())
    before = common.param_values(model)
    fit_steps(model)
    x, y = common.tokens_np(8, 6, V, seed = 4), common.tokens_np(8, 6, V, seed = 5)
    stats = model.fit(x, y, batch_size = 4, epochs = 2)
    assert np.all(np.isfinite(stats['train_loss']))
    assert common.same_values(before, common.param_values(model))
    assert all(p.grad is None for p in model.parameters()) and model.layers[0].tied_gradient is None
    model.trainable = True
    fit_steps(model, 1)
    assert not np.array_equal(before['embedding_1/weights'], common.param_values(model)['embedding_1/weights'])


@pytest.mark.parametrize('backend_name, mode', common.CONFIGS, ids = common.CONFIG_IDS)
def test_ac09_freezing_only_the_embedding_keeps_the_shared_matrix_while_the_rest_trains(backend_name, mode):
    """AC-09 / section 8: with the Embedding layer set to trainable = False (the TiedDense output uses the same frozen matrix) its weights stay
    bit-identical over two training steps while the other parameters (a block's attention weights, the final norm's gain) change, in each
    of the four configurations; nothing is left in tied_gradient."""
    common.setup(backend_name, mode, 'float64')
    model = sample_model()
    model.compile(optimizer = common.optimizer())
    model.layers[0].trainable = False
    before = common.param_values(model)
    fit_steps(model)
    after = common.param_values(model)
    assert np.array_equal(before['embedding_1/weights'], after['embedding_1/weights'])
    assert not np.array_equal(before['transformerblock_1/attention/query/weights'], after['transformerblock_1/attention/query/weights'])
    assert not np.array_equal(before['layernormalization_1/gamma'], after['layernormalization_1/gamma'])
    assert model.layers[0].tied_gradient is None
