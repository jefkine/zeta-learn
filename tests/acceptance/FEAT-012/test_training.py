# -*- coding: utf-8 -*-
"""FEAT-012 AC-08: training and generation with rotary positions.

The task (f12common.previous_token_data): random token rows over a vocabulary of 6, the target at position t is the PREVIOUS token (y[t] = x[t - 1],
and y[0] = x[0]). It needs position information: without it the output of a causal block at t depends on x[t] and on the bag of the earlier tokens
only, so the previous token cannot be told from the others (the control model below, a hand-assembled model without any positional
information and without the rotation, stays below CONTROL_ACCURACY_MAX); the rotated attention finds it by the relative offset 1. Model:
GPT(VOCAB, SEQ, EMB, BLOCKS, HEADS, units = HIDDEN, positional = 'rotary'), weights from a seeded numpy generator keyed by name, adam, float64.
The bounds are the named constants at the top of f12common.py: the mean loss of the last of EPOCHS epochs is at most LOSS_FACTOR times that of the first,
the held-out accuracy is at least ACCURACY_MIN. Greedy generate from a prompt (a, b, c, ...) continues with the previous token of the sequence built so
far: ..., b, c, b, c, ... (the last two tokens alternate), also when the window slides (more new tokens than max_length)."""

import numpy as np
import pytest

import f12common as common

V, ML = 7, 5


@pytest.mark.parametrize('backend_name, mode', common.CONFIGS, ids = common.CONFIG_IDS)
def test_ac08_training_lowers_the_loss_and_greedy_generation_continues_the_sequence(backend_name, mode):
    """AC-08: in each of the four configurations, after EPOCHS epochs on the previous-token task the mean loss of the last epoch is at most
    LOSS_FACTOR times that of the first, the held-out accuracy is at least ACCURACY_MIN, and greedy generate from held-out prompts of 3
    tokens continues them as the task says (the last two tokens alternate; 10 > 8 - 3, so the window slides): at least ACCURACY_MIN of the
    generated tokens are the right ones; the output is int64 of shape (16, 13) and starts with the prompt."""
    common.setup(backend_name, mode, 'float64')
    model = common.task_model()
    assert model.layers[1].__class__.__name__ == 'TransformerBlock' and all(a.rotary for a in model.all_layers() if type(a).__name__ == 'MultiHeadAttention')
    xe, ye = common.previous_token_data(common.EVAL_N, common.EVAL_SEED)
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
    want  = np.stack([prompts[:, 1 + (k % 2)] for k in range(common.NEW_TOKENS)], axis = 1)
    right = float(np.mean(out[:, common.PROMPT_LEN:] == want))
    assert right >= common.ACCURACY_MIN, right


def test_ac08_the_untrained_model_is_far_below_the_threshold():
    """AC-08 (control): before training the held-out accuracy of the seeded rotary model is below ACCURACY_MIN."""
    common.setup('numpy', 'manual', 'float64')
    xe, ye = common.previous_token_data(common.EVAL_N, common.EVAL_SEED)
    assert common.task_accuracy(common.task_model(), xe, ye) < common.ACCURACY_MIN


def test_ac08_the_model_without_any_positional_information_cannot_solve_the_task():
    """AC-08 (control, why the task needs positions): the model of the same sizes assembled by hand with neither a positional layer nor the
    rotation (blocks with rotary False), trained with the same data, optimizer and number of epochs, stays below CONTROL_ACCURACY_MAX on
    held-out data, while the rotary model above reaches ACCURACY_MIN."""
    common.setup('numpy', 'manual', 'float64')
    model = common.control_model()
    xe, ye = common.previous_token_data(common.EVAL_N, common.EVAL_SEED)
    common.train_task(model)
    assert common.task_accuracy(model, xe, ye) < common.CONTROL_ACCURACY_MAX


def test_ac08_attention_and_the_rest_of_the_model_are_trained():
    """AC-08: after training, the attention weights and the token table changed, the model has no positional parameter, and its parameter
    names are those of a rotary GPT."""
    common.setup('numpy', 'manual', 'float64')
    model = common.task_model()
    before = common.param_values(model)
    common.train_task(model, epochs = 2)
    after = common.param_values(model)
    assert sorted(after) == common.expected_names(common.BLOCKS, None, 'rotary')
    for name in ('embedding_1/weights', 'transformerblock_1/attention/query/weights', 'transformerblock_1/attention/key/weights'):
        assert not np.array_equal(before[name], after[name]), name


@pytest.mark.parametrize('backend_name', common.BACKENDS)
def test_ac08_fit_evaluate_and_predict_work_as_for_any_sequential(backend_name):
    """AC-08 / FR-05: fit on numpy arrays returns finite statistics of the right length with a validation set, the training loss falls,
    evaluate returns losses, test_on_batch and predict work, on both backends, for a rotary model."""
    common.setup(backend_name, 'manual', 'float64')
    model = common.task_model()
    x, y = common.previous_token_data(64, common.TRAIN_SEED)
    xe, ye = common.previous_token_data(32, common.EVAL_SEED)
    stats = model.fit(x, y, batch_size = 16, epochs = 6, validation_data = (xe, ye), shuffle_data = False)
    assert len(stats['train_loss']) == 6 and np.all(np.isfinite(stats['train_loss'])) and len(stats['valid_loss']) == 6
    assert float(stats['train_loss'][-1]) < float(stats['train_loss'][0])
    ev = model.evaluate(xe, ye, batch_size = 16, shuffle_data = False)
    assert len(ev['valid_loss']) == 2 and np.all(np.isfinite(ev['valid_loss']))
    loss, acc = model.test_on_batch(xe, ye)
    assert np.isfinite(loss) and np.isfinite(acc)
    assert common.to_np(model.predict(xe)).shape == (32, common.SEQ, common.VOCAB)


def test_ac08_compile_without_a_loss_uses_sparse_categorical_crossentropy():
    """AC-08 / FR-04: compile() of a rotary model sets loss 'sparse_categorical_crossentropy' with an objective that wants int64 labels."""
    common.setup('numpy', 'manual', 'float64')
    model = common.make_gpt(common.EQ, positional = 'rotary')
    model.compile()
    assert model.loss == 'sparse_categorical_crossentropy' and model.objective.label_dtype == 'int64'


@pytest.mark.parametrize('mode', ['manual', 'auto'])
def test_ac08_models_with_dropout_experts_and_tied_weights_train(mode):
    """AC-08 / section 8: a rotary model with dropout = 0.2, one with experts (num_experts = 3, expert_top_k = 2), one with tie_weights and
    one with rms normalization and one block train: finite loss in two steps and the embedding changes; predict is deterministic."""
    common.setup('numpy', mode, 'float64')
    base = dict(vocab_size = common.VOCAB, max_length = common.SEQ, embedding_dim = common.EMB, num_layers = 2, num_heads = common.HEADS)
    x, y = common.previous_token_data(32, common.TRAIN_SEED)
    for extra in (dict(dropout = 0.2), dict(num_experts = 3, expert_top_k = 2), dict(tie_weights = True),
                  dict(normalization = 'rms', num_layers = 1)):
        model = common.make_gpt(base, positional = 'rotary', **extra)
        model.compile(optimizer = common.optimizer())
        common.seed_task(model)
        before = common.param_values(model)
        for i in range(2):
            loss, _ = model.train_on_batch(x, y, epoch_num = i + 1, batch_num = i, batch_size = 32)
            assert np.isfinite(loss)
        assert not np.array_equal(before['embedding_1/weights'], common.param_values(model)['embedding_1/weights'])
        assert np.array_equal(common.to_np(model.predict(x[:4])), common.to_np(model.predict(x[:4])))


# ------------------------------------------------------------------ generate

def sample_model(**extra):
    model = common.make_gpt(dict(vocab_size = V, max_length = 6, embedding_dim = 8, num_layers = 2, num_heads = 2), positional = 'rotary', **extra)
    common.seed_random(model, 7, 0.8)
    return model


@pytest.mark.parametrize('backend_name', common.BACKENDS)
@pytest.mark.parametrize('prompt_len', [1, 3, 6, 10], ids = ['one', 'short', 'max_length', 'longer-than-max_length'])
def test_ac08_sampling_returns_tokens_in_range_with_the_right_shape(backend_name, prompt_len):
    """AC-08 / section 8: generate with sampling (temperature 1.0, with top_k = 3 and without) on a rotary model returns int64 tokens in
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


def test_ac08_sampling_is_repeatable_with_the_seed_and_varies_with_it():
    """AC-08: the same B.seed gives the same sampled continuation, another seed gives another one (a rotary model)."""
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
def test_ac08_greedy_generate_equals_the_reference_loop_also_for_a_long_prompt(backend_name):
    """AC-08 / FR-04: greedy generate of a rotary model equals the plain loop written from the model's own forward (window of the last
    max_length tokens, argmax of the last position; positions count from 0 at the start of the window), for a prompt shorter than, equal to
    and longer than max_length, and for 1-D prompts."""
    common.setup(backend_name, 'manual', 'float64')
    model = sample_model()
    for length in (2, 6, 9):
        rows = common.tokens_np(3, length, V, seed = 6)
        got  = model.generate(rows, 8, temperature = 0)
        assert np.array_equal(got, reference_greedy(model, rows, 8, 6)), length
        assert np.array_equal(model.generate(rows[0], 8, temperature = 0), got[0])


def test_ac08_generate_and_predict_change_no_parameter():
    """AC-08 / section 8: generate and predict change no parameter and leave no gradient."""
    common.setup('numpy', 'manual', 'float64')
    model = sample_model()
    before = common.param_values(model)
    model.generate(common.tokens_np(2, 3, V), 5, temperature = 0.8, top_k = 2)
    model.predict(common.tokens_np(2, 6, V))
    assert common.same_values(before, common.param_values(model)) and all(p.grad is None for p in model.parameters())


@pytest.mark.parametrize('backend_name', common.BACKENDS)
def test_ac08_the_logits_at_a_position_do_not_depend_on_later_tokens(backend_name):
    """AC-08 / section 8 (causality): for a rotary model (float64), changing the tokens after position t leaves the logits at positions
    0..t unchanged (within 1e-12), for every t; the logits after t do change."""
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


@pytest.mark.parametrize('backend_name', common.BACKENDS)
def test_ac08_the_logits_depend_on_the_order_of_the_earlier_tokens(backend_name):
    """AC-08 (control of what the rotation gives): swapping two earlier tokens of a causal rotary model changes the logits of a later
    position by more than 1e-4; the same swap of the tokens at positions 1 and 2 leaves the last logits of a one-block model assembled
    without any positional information unchanged within 1e-10 (a bag of tokens: the earlier tokens enter as a set)."""
    common.setup(backend_name, 'manual', 'float64')
    rot = sample_model()
    x = common.tokens_np(2, 5, V, seed = 8)
    x[:, 1], x[:, 2] = 1, 2
    y = x.copy()
    y[:, 1], y[:, 2] = 2, 1
    a, b = common.to_np(rot.forward(x))[:, -1], common.to_np(rot.forward(y))[:, -1]
    assert np.abs(a - b).max() > 1e-4
    plain = common.by_hand(V, 6, 8, 1, 2, positional = 'none')
    common.seed_random(plain, 7, 0.8)
    a, b = common.to_np(plain.forward(x))[:, -1], common.to_np(plain.forward(y))[:, -1]
    assert np.abs(a - b).max() < 1e-10


# ------------------------------------------------------------------ freezing

def fit_steps(model, steps = 2):
    x, y = common.tokens_np(8, 6, V, seed = 4), common.tokens_np(8, 6, V, seed = 5)
    for i in range(steps):
        loss, _ = model.train_on_batch(x, y, epoch_num = i + 1, batch_num = i, batch_size = 8)
        assert np.isfinite(float(loss))


@pytest.mark.parametrize('backend_name, mode', common.CONFIGS, ids = common.CONFIG_IDS)
def test_ac08_a_frozen_rotary_model_does_not_change_in_fit(backend_name, mode):
    """AC-08 / section 8: after model.trainable = False every parameter is not trainable and stays bit-identical over two training steps and
    a call of fit (finite loss, no gradient left); after trainable = True the same steps change the embedding weights, in each of the four
    configurations."""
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
    assert all(p.grad is None for p in model.parameters())
    model.trainable = True
    fit_steps(model, 1)
    assert not np.array_equal(before['embedding_1/weights'], common.param_values(model)['embedding_1/weights'])


@pytest.mark.parametrize('backend_name, mode', common.CONFIGS, ids = common.CONFIG_IDS)
def test_ac08_freezing_only_the_attention_of_a_block_keeps_it_while_the_rest_trains(backend_name, mode):
    """AC-08 / section 8: with the attention sublayer of the first block set to trainable = False its weights stay bit-identical over two
    training steps while the embedding and the final norm's gain change, in each of the four configurations."""
    common.setup(backend_name, mode, 'float64')
    model = sample_model()
    model.compile(optimizer = common.optimizer())
    common.attention_of(model.layers[1]).trainable = False
    before = common.param_values(model)
    fit_steps(model)
    after = common.param_values(model)
    for name in before:
        if name.startswith('transformerblock_1/attention/'):
            assert np.array_equal(before[name], after[name]), name
    assert not np.array_equal(before['embedding_1/weights'], after['embedding_1/weights'])
    assert not np.array_equal(before['layernormalization_1/gamma'], after['layernormalization_1/gamma'])
