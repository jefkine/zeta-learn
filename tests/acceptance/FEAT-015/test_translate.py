# -*- coding: utf-8 -*-
"""FEAT-015 AC-06: translate. Shapes and dtype of section 4; greedy output equals a step-by-step loop written here with the model's forward;
encode is called once per call and decode once per step (observed by wrapping the two methods on the EncoderDecoder instance, so translate must
call them as instance methods of the model's first layer); max_new_tokens 0, 1 and None; sampling is repeatable with B.seed, draws once per step,
and with the same logits and seed chooses the tokens GPT chooses (GPT.greedy and GPT.sample on the same logits); parameters and gradients are
unchanged; works uncompiled, with dropout off, in both modes and on both backends.

Interpretation: with max_new_tokens = 0 the test accepts zero or one call of encode (section 4 says the source is encoded once, section 8 lists
0 as a value) and requires zero calls of decode. A list of integers, a numpy integer array and a backend integer array are accepted as source."""

import numpy as np
import pytest

import f15common as common

CASE = common.CASES['long_source_rms_sin']      # sv 9, tv 6, S 5, T 3, 2 layers, rms, sinusoidal
CASE2 = common.CASES['long_target_h1']          # sv 5, tv 8, S 3, T 6 (more steps)


def make(case = CASE, **kwargs):
    model = common.make_model(case, compile_it = False, **kwargs)
    return model


def source_for(case, n = None, seed = 5):
    return common.token_arrays(case, n, seed)[0]


@pytest.mark.parametrize('backend_name', common.BACKENDS)
@pytest.mark.parametrize('case_id', ['equal_learned_layer', 'long_source_rms_sin', 'long_target_h1', 'target_length_1'])
def test_ac06_shapes_dtype_and_value_range(backend_name, case_id):
    """AC-06 / section 5: translate(source (N, S), start) returns a numpy int64 array (N, T) with values in [0, target_vocab); a 1-D source (S,)
    gives (T,); max_new_tokens 2 gives (N, 2) / (2,) (when T >= 2); the start token is not part of the output; each backend."""
    case = common.CASES[case_id]
    common.setup(backend_name, 'manual', 'float32')
    model = make(case)
    src = source_for(case)
    out = model.translate(common.ints(src), case['tv'] - 1)
    assert type(out) is np.ndarray and out.dtype == np.int64 and out.shape == (case['n'], case['t'])
    assert out.min() >= 0 and out.max() < case['tv']
    one = model.translate(common.ints(src[0]), case['tv'] - 1)
    assert type(one) is np.ndarray and one.dtype == np.int64 and one.shape == (case['t'],)
    assert np.array_equal(one, out[0])
    if case['t'] >= 2:
        assert model.translate(common.ints(src), 0, max_new_tokens = 2).shape == (case['n'], 2)
        assert model.translate(common.ints(src[0]), 0, max_new_tokens = 2).shape == (2,)


def test_ac06_the_section_5_example():
    """AC-06 / section 5: Transformer(12, 12, 6, 6, 32, 2, 4): forward on tokens (4, 12) gives logits (4, 6, 12); translate(source (4, 6),
    start_token = 11) gives int64 (4, 6) with values in [0, 12); translate(source (6,), 11, max_new_tokens = 2) gives int64 (2,)."""
    from ztlearn.dl.models import Transformer
    common.setup('numpy', 'manual', 'float32')
    model = Transformer(12, 12, 6, 6, 32, 2, 4)
    tokens = np.random.RandomState(1).randint(0, 12, (4, 12))
    assert tuple(model.forward(common.ints(tokens), False).shape) == (4, 6, 12)
    out = model.translate(tokens[:, :6], start_token = 11)
    assert out.shape == (4, 6) and out.dtype == np.int64 and out.min() >= 0 and out.max() < 12
    two = model.translate(tokens[0, :6], 11, max_new_tokens = 2)
    assert two.shape == (2,) and two.dtype == np.int64


@pytest.mark.parametrize('kind', ['list', 'numpy', 'backend'])
@pytest.mark.parametrize('backend_name', common.BACKENDS)
def test_ac06_source_may_be_a_list_a_numpy_array_or_a_backend_array(backend_name, kind):
    """AC-06 / section 4: a source given as a list of integers, a numpy int64 array or a backend int64 array gives the same tokens (each
    backend); numpy int32 and a numpy integer start token are accepted too."""
    common.setup(backend_name, 'manual', 'float32')
    model = make()
    src   = source_for(CASE)
    want  = model.translate(src, 5)
    given = src.tolist() if kind == 'list' else src if kind == 'numpy' else common.ints(src)
    assert np.array_equal(model.translate(given, 5), want)
    assert np.array_equal(model.translate(src.astype(np.int32), np.int64(5)), want)


@pytest.mark.parametrize('case_id', ['equal_learned_layer', 'long_source_rms_sin', 'long_target_h1', 'target_length_1', 'dropout_batch_1'])
@pytest.mark.parametrize('backend_name', common.BACKENDS)
def test_ac06_greedy_equals_a_step_by_step_loop_with_the_models_forward(backend_name, case_id):
    """AC-06 / section 4: with temperature 0 (the default) the output equals the loop written here: feed [source, tokens so far (the start
    token first)] to the model's forward, take the logits of the last position, the first largest logit, append it; for 1-D and 2-D
    sources, and for max_new_tokens 1 and None; float64, each backend; with dropout 0.3 in the model the result is the one of evaluation mode."""
    case = common.CASES[case_id]
    common.setup(backend_name, 'manual', 'float64')
    model = make(case)
    src   = source_for(case)
    start = case['tv'] - 1
    want  = common.ref_translate_greedy(model, src, start, case['t'])
    assert np.array_equal(model.translate(common.ints(src), start), want)
    assert np.array_equal(model.translate(common.ints(src), start, max_new_tokens = case['t']), want)
    assert np.array_equal(model.translate(common.ints(src[0]), start), want[0])
    assert np.array_equal(model.translate(common.ints(src), start, max_new_tokens = 1), want[:, :1])
    assert np.array_equal(model.translate(common.ints(src), start, temperature = 0), want)


def test_ac06_the_start_token_is_the_first_decoder_input_and_matters():
    """AC-06 / section 4: the first decoder input is start_token: different start tokens give different step-1 logits and (for this seeded
    model) different outputs; the loop of the test with each start token matches translate."""
    common.setup('numpy', 'manual', 'float64')
    model = make(CASE2)
    src   = source_for(CASE2)
    firsts = []
    for start in (0, 3, 7):
        want = common.ref_translate_greedy(model, src, start, CASE2['t'])
        assert np.array_equal(model.translate(src, start), want), start
        firsts.append(common.last_logits(model, src, np.full((src.shape[0], 1), start, dtype = np.int64)))
    assert any(not np.allclose(firsts[0], f) for f in firsts[1:]), 'the start token has no effect on the first-step logits'


def test_ac06_max_new_tokens_zero_one_and_none():
    """AC-06 / section 8: max_new_tokens = 0 gives an empty int64 array of shape (N, 0) / (0,); 1 gives the first token of the full output;
    None means target_length."""
    common.setup('numpy', 'manual', 'float64')
    model = make(CASE2)
    src   = source_for(CASE2)
    full  = model.translate(src, 2)
    zero  = model.translate(src, 2, max_new_tokens = 0)
    assert zero.shape == (CASE2['n'], 0) and zero.dtype == np.int64 and type(zero) is np.ndarray
    assert model.translate(src[0], 2, max_new_tokens = 0).shape == (0,)
    assert np.array_equal(model.translate(src, 2, max_new_tokens = 1), full[:, :1])
    assert np.array_equal(model.translate(src, 2, max_new_tokens = None), full) and full.shape[1] == CASE2['t']
    assert np.array_equal(model.translate(src, 2, max_new_tokens = CASE2['t']), full)


@pytest.mark.parametrize('new_tokens', [0, 1, 3, None])
@pytest.mark.parametrize('backend_name', common.BACKENDS)
def test_ac06_encode_is_called_once_per_call_and_decode_once_per_step(backend_name, new_tokens):
    """AC-06 / section 4 (D3): wrapping encode and decode on the EncoderDecoder instance (the model's first layer): one call of translate on a
    batch of 3 sources calls encode once (not once per row or per step) and decode once per step, each time on the tokens so far (1, 2, .. tokens, the
    first being the start token) and with the memory that encode returned; with max_new_tokens = 0 decode is not called (encode: 0 or 1
    calls). The result equals the unwrapped one. This constrains translate to call encode and decode as methods of the first layer."""
    common.setup(backend_name, 'manual', 'float64')
    model = make(CASE2)
    src   = source_for(CASE2, n = 3)
    want  = model.translate(src, 4, max_new_tokens = new_tokens)
    first = model.layers[0]
    enc_log, dec_log = [], []
    undo = [common.spy_instance(first, 'encode', enc_log), common.spy_instance(first, 'decode', dec_log)]
    try:
        got = model.translate(src, 4, max_new_tokens = new_tokens)
    finally:
        for restore in undo:
            restore()
    steps = CASE2['t'] if new_tokens is None else new_tokens
    assert np.array_equal(got, want)
    assert len(dec_log) == steps, len(dec_log)
    if steps == 0:
        assert len(enc_log) in (0, 1)
        return
    assert len(enc_log) == 1, len(enc_log)
    memory = common.to_np(enc_log[0][2])
    assert memory.shape == (3, CASE2['s'], CASE2['d'])
    for i, (args, kwargs, _) in enumerate(dec_log):
        target = common.to_np(args[0] if args else kwargs['target'])
        given  = args[1] if len(args) > 1 else kwargs['memory']
        assert target.shape == (3, i + 1) and np.all(target[:, 0] == 4)
        assert np.array_equal(target[:, 1:], got[:, :i])
        common.assert_close(given, memory, 0.0, 'the memory given to decode at step {}'.format(i))


# ------------------------------------------------------------------ sampling

@pytest.mark.parametrize('backend_name', common.BACKENDS)
def test_ac06_sampling_is_repeatable_with_the_seed_and_the_seed_matters(backend_name):
    """AC-06 / section 4: after B.seed(n) two sampled translations are identical (1-D and 2-D sources, with and without top_k); another seed
    gives other tokens (a model whose logits are all equal, 4 rows x 6 steps, differs between seeds)."""
    B = common.setup(backend_name, 'manual', 'float64')
    model = make(CASE2)
    src   = source_for(CASE2, n = 4)
    for top_k in (None, 3):
        B.seed(77)
        a = model.translate(src, 1, temperature = 1.0, top_k = top_k)
        B.seed(77)
        assert np.array_equal(a, model.translate(src, 1, temperature = 1.0, top_k = top_k))
    B.seed(78)
    one = model.translate(src[0], 1, temperature = 0.8)
    B.seed(78)
    assert np.array_equal(one, model.translate(src[0], 1, temperature = 0.8))
    flat = make(CASE2)
    common.put(flat, 'dense_1/weights', np.zeros((CASE2['d'], CASE2['tv'])))
    common.put(flat, 'dense_1/bias', np.zeros((1, CASE2['tv'])))
    B.seed(1)
    x = flat.translate(src, 1, temperature = 1.0)
    B.seed(2)
    y = flat.translate(src, 1, temperature = 1.0)
    assert not np.array_equal(x, y)


@pytest.mark.parametrize('top_k', [None, 1, 3, 8, 50])
@pytest.mark.parametrize('temperature', [0.7, 1.0, 2.0])
@pytest.mark.parametrize('backend_name', common.BACKENDS)
def test_ac06_sampling_chooses_the_tokens_gpt_chooses_and_draws_once_per_step(backend_name, temperature, top_k):
    """AC-06 / section 4: after B.seed(n), translate with temperature > 0 returns the tokens that GPT.sample (a GPT with vocab_size =
    target_vocab, after the same B.seed) chooses at each step from the logits of the loop of the test (the model's forward on [source,
    tokens so far], last position); after translate the backend generator is in the same state as after those draws: one draw of
    shape (N, 1) per step (the next B.uniform draw is equal), with top_k None, 1, 3, vocab_size (8) and above it (50); each backend."""
    B = common.setup(backend_name, 'manual', 'float64')
    model = make(CASE2)
    gpt   = common.make_gpt(CASE2['tv'])
    src   = source_for(CASE2, n = 3)
    B.seed(31)
    out   = model.translate(src, 2, temperature = temperature, top_k = top_k)
    after = common.to_np(B.uniform(0.0, 1.0, (4,)))
    B.seed(31)
    want  = common.ref_translate_with(model, src, 2, CASE2['t'], lambda logits: gpt.sample(logits, temperature, top_k))
    after_ref = common.to_np(B.uniform(0.0, 1.0, (4,)))
    assert np.array_equal(out, want), (out, want)
    assert np.array_equal(after, after_ref), 'the generator is not in the state of one draw per step'
    assert out.shape == (3, CASE2['t']) and out.min() >= 0 and out.max() < CASE2['tv']


@pytest.mark.parametrize('backend_name', common.BACKENDS)
def test_ac06_greedy_chooses_what_gpt_chooses_and_draws_nothing(backend_name):
    """AC-06 / section 4: with temperature 0 the tokens equal those chosen by GPT.greedy on the logits of the loop of the test, and the backend
    generator is not advanced (greedy draws no random number)."""
    B = common.setup(backend_name, 'manual', 'float64')
    model = make(CASE2)
    gpt   = common.make_gpt(CASE2['tv'])
    src   = source_for(CASE2, n = 3)
    B.seed(9)
    first = common.to_np(B.uniform(0.0, 1.0, (4,)))
    B.seed(9)
    out = model.translate(src, 2)
    assert np.array_equal(common.to_np(B.uniform(0.0, 1.0, (4,))), first)
    assert np.array_equal(out, common.ref_translate_with(model, src, 2, CASE2['t'], gpt.greedy))


@pytest.mark.parametrize('backend_name', common.BACKENDS)
def test_ac06_top_k_one_equals_greedy_and_a_small_temperature_is_close_to_it(backend_name):
    """AC-06: with top_k = 1 and any temperature > 0 the tokens equal the greedy tokens (random weights, no tied largest logits); the
    candidates of top_k = k are the k largest: every sampled token's logit (loop of the test over the sampled prefix) is at least the k-th
    largest of its step (k = 3)."""
    B = common.setup(backend_name, 'manual', 'float64')
    model  = make(CASE2)
    src    = source_for(CASE2, n = 3)
    greedy = model.translate(src, 2)
    for temperature in (0.5, 1.0, 2.0):
        B.seed(9)
        assert np.array_equal(model.translate(src, 2, temperature = temperature, top_k = 1), greedy)
    B.seed(4)
    out = model.translate(src, 2, temperature = 1.0, top_k = 3)
    tokens = np.full((3, 1), 2, dtype = np.int64)
    for j in range(CASE2['t']):
        logits = common.last_logits(model, src, tokens)
        for i in range(3):
            kth = sorted(logits[i].tolist(), reverse = True)[2]
            assert logits[i][out[i, j]] >= kth, (i, j)
        tokens = np.concatenate([tokens, out[:, j:j + 1]], axis = 1)


# ------------------------------------------------------------------ effects

@pytest.mark.parametrize('backend_name, mode', common.CONFIGS, ids = common.CONFIG_IDS)
def test_ac06_translate_changes_no_parameter_and_sets_no_gradient(backend_name, mode):
    """AC-06 / section 4: after greedy and sampled translations (1-D and 2-D, several lengths) every parameter value is bit-identical and
    no parameter has a gradient, in each of the four configurations; the tokens equal those of manual mode (auto mode gives the same
    greedy result); an auto-mode model leaves no traced value."""
    common.setup('numpy', 'manual', 'float64')
    want = common.ref_translate_greedy(make(CASE2), source_for(CASE2), 2, CASE2['t'])
    common.setup(backend_name, mode, 'float64')
    model = make(CASE2)
    for p in model.parameters():
        p.grad = None
    before = common.param_values(model)
    src = source_for(CASE2)
    assert np.array_equal(model.translate(src, 2), want)
    model.translate(src[0], 2, max_new_tokens = 2)
    model.translate(src, 2, temperature = 0.8, top_k = 3)
    assert common.same_values(before, common.param_values(model))
    assert all(p.grad is None for p in model.parameters())
    assert common.traced_values(model) == []


@pytest.mark.parametrize('backend_name', common.BACKENDS)
def test_ac06_translate_works_before_compile_and_leaves_the_model_uncompiled(backend_name):
    """AC-06 / section 4: a model that was never compiled translates (greedy and sampled); afterwards it is still not compiled (no objective,
    no optimizer)."""
    common.setup(backend_name, 'manual', 'float32')
    model = make(CASE)
    assert model.objective is None and model.optimizer is None
    assert model.translate(source_for(CASE), CASE['tv'] - 1).shape == (CASE['n'], CASE['t'])
    assert model.translate(source_for(CASE)[0], CASE['tv'] - 1, temperature = 1.0, top_k = 4).shape == (CASE['t'],)
    assert model.objective is None and model.optimizer is None


@pytest.mark.parametrize('backend_name', common.BACKENDS)
def test_ac06_dropout_is_off_in_translate(backend_name):
    """AC-06 / section 4: every call that translate makes to a Dropout layer has training false (greedy and sampled); a model with dropout
    0.3 translates greedily to what the same weights give with dropout 0, and draws no random number for dropout (greedy: the generator
    is not advanced)."""
    from ztlearn.dl.layers import Dropout
    B = common.setup(backend_name, 'manual', 'float64')
    case = common.CASES['dropout_batch_1']
    noisy = make(case)
    plain = make(dict(case, dropout = 0.0))
    drops = [l for l in noisy.all_layers() if isinstance(l, Dropout)]
    assert len(drops) >= 2 * case['layers'] * 2
    seen = []
    for drop in drops:
        original = drop.forward
        drop.forward = lambda inputs, training = False, original = original: (seen.append(bool(training)), original(inputs, training))[1]
    src = source_for(case)
    B.seed(5)
    ref = common.to_np(B.uniform(0.0, 1.0, (4,)))
    B.seed(5)
    got = noisy.translate(src, 1)
    assert common.to_np(B.uniform(0.0, 1.0, (4,))).tolist() == ref.tolist()
    noisy.translate(src, 1, temperature = 1.0, top_k = 3)
    assert seen and not any(seen)
    assert np.array_equal(got, plain.translate(src, 1))


@pytest.mark.parametrize('backend_name, mode', common.CONFIGS, ids = common.CONFIG_IDS)
def test_ac06_a_frozen_model_translates_and_a_training_step_after_translate_still_works(backend_name, mode):
    """AC-06 / section 4: after translate calls a compiled model still trains (train_on_batch gives a finite loss, parameters change, no gradient
    left behind), and translate works on a model with trainable = False and gives the tokens of the unfrozen model."""
    common.setup(backend_name, mode, 'float64')
    case  = CASE2
    model = common.make_model(case)
    src   = source_for(case)
    want  = model.translate(src, 2)
    model.translate(src, 2, temperature = 1.0)
    before = common.param_values(model)
    x, y = common.joined(case), common.labels_for(case)
    loss, _ = model.train_on_batch(x, y, epoch_num = 0, batch_num = 1, batch_size = len(x))
    assert np.isfinite(float(loss))
    after = common.param_values(model)
    assert sum(1 for n in before if not np.array_equal(before[n], after[n])) >= len(before) - 2
    assert all(p.grad is None for p in model.parameters())
    other = common.make_model(case)
    other.trainable = False
    assert np.array_equal(other.translate(src, 2), want)
    assert all(p.grad is None for p in other.parameters())
