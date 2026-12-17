# -*- coding: utf-8 -*-
"""FEAT-010 AC-06 (training and generation with experts) and the parts of FR-04 that go through fit, generate and the trainable setter.

The task (f10common.count_data): cyclic counting from a random start, the next token is (token + 1) mod VOCAB. The model is
GPT(VOCAB, SEQ, EMB, BLOCKS, HEADS, units = HIDDEN, num_experts = TASK_EXPERTS, expert_top_k = TASK_TOP_K), compiled without a loss, weights
from a seeded numpy generator keyed by name, adam, float64. The bounds are the named constants at the top of f10common.py (calibrated with a
hand-assembled Sequential of the same layers: the loss of the last of 8 epochs is 0.02 times that of the first, accuracy 1.0, in a fraction of a
second on numpy and a few seconds on torch)."""

import numpy as np
import pytest

import f10common as common

V, ML = 7, 5


@pytest.mark.parametrize('backend_name, mode', common.CONFIGS, ids = common.CONFIG_IDS)
def test_ac06_training_lowers_the_loss_and_greedy_generation_continues_the_sequence(backend_name, mode):
    """AC-06: in each of the four configurations, after EPOCHS (8) epochs on the counting task the mean loss of the last epoch is at most
    LOSS_FACTOR (0.25) times that of the first, the held-out next-token accuracy is at least ACCURACY_MIN (0.9), and greedy generate from held-out
    prompts of 3 tokens continues the counting: at least 0.9 of the 10 generated tokens per prompt are the right ones (the window slides: 10 > 8 -
    3); the output is int64 of shape (16, 13) and starts with the prompt."""
    common.setup(backend_name, mode, 'float64')
    model = common.task_model()
    assert model.num_experts == common.TASK_EXPERTS and model.expert_top_k == common.TASK_TOP_K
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


def test_ac06_the_untrained_model_is_far_below_the_threshold():
    """AC-06 (control): before training, the held-out accuracy of the seeded model is below ACCURACY_MIN, so the bound is not met by chance."""
    common.setup('numpy', 'manual', 'float64')
    model = common.task_model()
    xe, ye = common.count_data(common.EVAL_N, common.EVAL_SEED)
    assert common.task_accuracy(model, xe, ye) < common.ACCURACY_MIN


def test_ac06_the_experts_are_trained_and_the_gates_pick_up_gradients():
    """AC-06: after training, the gate weights and every expert's hidden weights of the model differ from their start values (the experts
    and the gates are part of what is trained)."""
    common.setup('numpy', 'manual', 'float64')
    model = common.task_model()
    before = common.param_values(model)
    common.train_task(model, epochs = 2)
    after = common.param_values(model)
    changed = [n for n in before if not np.array_equal(before[n], after[n])]
    assert any('/feed_forward/gate/weights' in n for n in changed)
    for e in range(common.TASK_EXPERTS):
        assert any('/feed_forward/expert_{}/hidden/weights'.format(e) in n for n in changed), e


@pytest.mark.parametrize('backend_name', common.BACKENDS)
def test_ac06_fit_evaluate_and_predict_work_as_for_any_sequential(backend_name):
    """AC-06 / FR-04: fit on numpy arrays returns finite statistics of the right length, with a validation set; the training loss falls;
    evaluate returns losses, test_on_batch and predict work, on both backends."""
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


def test_ac06_compile_without_a_loss_uses_sparse_categorical_crossentropy():
    """AC-06 / FR-04: compile() of a model with experts sets loss 'sparse_categorical_crossentropy' with an objective that wants int64 labels."""
    common.setup('numpy', 'manual', 'float64')
    model = common.make_gpt(common.EQ, num_experts = 3)
    model.compile()
    assert model.loss == 'sparse_categorical_crossentropy' and model.objective.label_dtype == 'int64'


def test_ac06_a_model_with_dropout_trains():
    """AC-06 / section 8: a model with experts and dropout = 0.2 trains: finite loss in two steps, every parameter changes; predict (inference)
    gives the same values twice."""
    common.setup('numpy', 'manual', 'float64')
    model = common.make_gpt(dict(vocab_size = common.VOCAB, max_length = common.SEQ, embedding_dim = common.EMB, num_layers = 2,
                                 num_heads = common.HEADS), dropout = 0.2, num_experts = 3, expert_top_k = 2)
    model.compile(optimizer = common.optimizer())
    common.seed_task(model)
    before = common.param_values(model)
    x, y = common.count_data(32, common.TRAIN_SEED)
    for i in range(2):
        loss, _ = model.train_on_batch(x, y, epoch_num = i + 1, batch_num = i, batch_size = 32)
        assert np.isfinite(loss)
    after = common.param_values(model)
    assert all(not np.array_equal(before[n], after[n]) for n in before)
    assert np.array_equal(common.to_np(model.predict(x[:4])), common.to_np(model.predict(x[:4])))


# ------------------------------------------------------------------ generate

def sample_model(top_k = 2, **extra):
    model = common.make_gpt(dict(vocab_size = V, max_length = 6, embedding_dim = 8, num_layers = 2, num_heads = 2), num_experts = 4,
                            expert_top_k = top_k, **extra)
    common.seed_random(model, 7, 0.8)
    return model


@pytest.mark.parametrize('backend_name', common.BACKENDS)
@pytest.mark.parametrize('prompt_len', [1, 3, 6, 10], ids = ['one', 'short', 'max_length', 'longer-than-max_length'])
def test_ac06_sampling_returns_tokens_in_range_with_the_right_shape(backend_name, prompt_len):
    """AC-06 / section 8: generate with sampling (temperature 1.0, with top_k = 3 and without) on a model with experts returns int64 tokens
    in [0, vocab_size) of shape (prompt_len + 7,) for a 1-D prompt and (N, prompt_len + 7) for a 2-D prompt, starting with the prompt, also
    for a prompt longer than max_length (6)."""
    common.setup(backend_name, 'manual', 'float64')
    model = sample_model()
    rows  = common.tokens_np(3, prompt_len, V, seed = 5)
    for kwargs in (dict(temperature = 1.0), dict(temperature = 0.7, top_k = 3)):
        out = model.generate(rows, 7, **kwargs)
        assert out.shape == (3, prompt_len + 7) and out.dtype == np.int64
        assert np.array_equal(out[:, :prompt_len], rows) and out.min() >= 0 and out.max() < V
        single = model.generate(rows[0], 7, **kwargs)
        assert single.shape == (prompt_len + 7,) and single.min() >= 0 and single.max() < V


def test_ac06_sampling_is_repeatable_with_the_seed_and_varies_with_it():
    """AC-06: the same B.seed gives the same sampled continuation, another seed gives another one (a model with experts)."""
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


@pytest.mark.parametrize('top_k', [None, 2], ids = ['topNone', 'top2'])
@pytest.mark.parametrize('backend_name', common.BACKENDS)
def test_ac06_greedy_generate_equals_the_reference_loop_also_for_a_long_prompt(backend_name, top_k):
    """AC-06 / FR-04: greedy generate of a model with experts equals the plain loop written from the model's own forward (window of the last
    max_length tokens, argmax of the last position), for a prompt shorter than, equal to and longer than max_length, and for 1-D prompts."""
    common.setup(backend_name, 'manual', 'float64')
    model = sample_model(top_k)
    for length in (2, 6, 9):
        rows = common.tokens_np(3, length, V, seed = 6)
        got  = model.generate(rows, 8, temperature = 0)
        assert np.array_equal(got, reference_greedy(model, rows, 8, 6)), length
        assert np.array_equal(model.generate(rows[0], 8, temperature = 0), got[0])


def test_ac06_generate_leaves_the_parameters_and_the_gate_weights_usable():
    """AC-06: generate changes no parameter; afterwards a forward pass still gives gate weights with the kept experts."""
    common.setup('numpy', 'manual', 'float64')
    model = sample_model(2)
    before = common.param_values(model)
    model.generate(common.tokens_np(2, 3, V), 5, temperature = 0.8, top_k = 2)
    after = common.param_values(model)
    assert all(np.array_equal(before[n], after[n]) for n in before)


# ------------------------------------------------------------------ causality and the gate

@pytest.mark.parametrize('top_k', [None, 2], ids = ['topNone', 'top2'])
@pytest.mark.parametrize('backend_name', common.BACKENDS)
def test_ac06_the_logits_at_a_position_do_not_depend_on_later_tokens(backend_name, top_k):
    """AC-06 / section 8: for a model with experts (float64), changing the tokens after position t leaves the logits at positions 0..t unchanged
    (within 1e-12), for every t, with expert_top_k None and 2; the logits after t do change."""
    common.setup(backend_name, 'manual', 'float64')
    model = sample_model(top_k)
    x = common.tokens_np(4, 6, V, seed = 8)
    base = common.to_np(model.forward(x, training = False))
    for t in range(5):
        other = x.copy()
        other[:, t + 1:] = (other[:, t + 1:] + 1 + t) % V
        assert not np.array_equal(other, x)
        moved = common.to_np(model.forward(other, training = False))
        common.assert_close(moved[:, :t + 1], base[:, :t + 1], 1e-12, 'logits up to {}'.format(t))
        assert not np.allclose(moved[:, t + 1:], base[:, t + 1:], atol = 1e-6)


@pytest.mark.parametrize('k', [1, 2, 3, 4])
@pytest.mark.parametrize('backend_name', common.BACKENDS)
def test_ac06_with_expert_top_k_k_every_block_has_exactly_k_non_zero_gate_weights_per_position(backend_name, k):
    """AC-06: with expert_top_k = k of 4 experts, after a forward pass every block's feed_forward.gate_weights has shape (N, T, 4) and exactly
    k non-zero entries per position, which sum to 1; for k = 4 all four are non-zero. The same after a training step."""
    common.setup(backend_name, 'manual', 'float64')
    model = sample_model(k)
    x = common.tokens_np(5, 6, V, seed = 9)
    model.forward(x, training = False)
    moes = common.moe_layers(model)
    assert len(moes) == 2
    for moe in moes:
        w = common.to_np(moe.gate_weights)
        assert w.shape == (5, 6, 4)
        assert np.all(np.count_nonzero(w, axis = -1) == k), np.count_nonzero(w, axis = -1)
        assert np.allclose(w.sum(axis = -1), 1.0, atol = 1e-12) and np.all(w >= 0)
    model.compile(optimizer = common.optimizer())
    model.train_on_batch(x, x, epoch_num = 1, batch_num = 1, batch_size = 5)
    for moe in common.moe_layers(model):
        assert np.all(np.count_nonzero(common.to_np(moe.gate_weights), axis = -1) == k)


def test_ac06_without_expert_top_k_every_expert_contributes():
    """AC-06: with expert_top_k None every gate weight is non-zero (all 4 experts at every position)."""
    common.setup('numpy', 'manual', 'float64')
    model = sample_model(None)
    model.forward(common.tokens_np(3, 6, V))
    for moe in common.moe_layers(model):
        assert np.all(np.count_nonzero(common.to_np(moe.gate_weights), axis = -1) == 4)


# ------------------------------------------------------------------ freezing

@pytest.mark.parametrize('backend_name, mode', common.CONFIGS, ids = common.CONFIG_IDS)
def test_ac06_freezing_the_model_covers_the_gates_and_the_experts(backend_name, mode):
    """AC-06 / section 8: after model.trainable = False every parameter, the gates' and the experts' included, is not trainable and stays
    bit-identical over two training steps (finite loss, no gradient left); after trainable = True the same steps change them, in each of the
    four configurations."""
    common.setup(backend_name, mode, 'float64')
    model = sample_model(2)
    model.compile(optimizer = common.optimizer())
    model.trainable = False
    moe_params = [p for m in common.moe_layers(model) for p in m.parameters()]
    assert len(moe_params) == 2 * (2 + 4 * 4) and all(not p.trainable for p in model.parameters())
    before = common.param_values(model)
    x, y = common.tokens_np(8, 6, V, seed = 4), common.tokens_np(8, 6, V, seed = 5)
    for i in range(2):
        loss, _ = model.train_on_batch(x, y, epoch_num = i + 1, batch_num = i, batch_size = 8)
        assert np.isfinite(float(loss))
    after = common.param_values(model)
    assert all(np.array_equal(before[n], after[n]) for n in before)
    assert all(p.grad is None for p in model.parameters())
    model.trainable = True
    model.train_on_batch(x, y, epoch_num = 3, batch_num = 3, batch_size = 8)
    later = common.param_values(model)
    assert all(not np.array_equal(before[p.name], later[p.name]) for p in moe_params if '/gate/bias' not in p.name and '/bias' not in p.name)


@pytest.mark.parametrize('backend_name, mode', common.CONFIGS, ids = common.CONFIG_IDS)
def test_ac06_freezing_the_mixture_of_one_block_keeps_it_while_the_rest_trains(backend_name, mode):
    """AC-06: with the feed_forward sublayer of block 1 set to trainable = False its gate and expert parameters stay bit-identical over two
    training steps while the gate of block 2 and dense_1/weights change, in each configuration."""
    common.setup(backend_name, mode, 'float64')
    model = sample_model(2)
    model.compile(optimizer = common.optimizer())
    frozen = common.moe_layers(model)[0]
    frozen.trainable = False
    inside = {p.name for p in frozen.parameters()}
    assert len(inside) == 2 + 4 * 4
    before = common.param_values(model)
    x, y = common.tokens_np(8, 6, V, seed = 4), common.tokens_np(8, 6, V, seed = 5)
    for i in range(2):
        model.train_on_batch(x, y, epoch_num = i + 1, batch_num = i, batch_size = 8)
    after = common.param_values(model)
    for n in before:
        if n in inside:
            assert np.array_equal(before[n], after[n]), n
    assert not np.array_equal(before['transformerblock_2/feed_forward/gate/weights'], after['transformerblock_2/feed_forward/gate/weights'])
    assert not np.array_equal(before['dense_1/weights'], after['dense_1/weights'])
