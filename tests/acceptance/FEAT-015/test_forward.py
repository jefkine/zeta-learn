# -*- coding: utf-8 -*-
"""FEAT-015 AC-02 and AC-03: forward. encode, decode and forward of EncoderDecoder equal the compositions of section 4 computed here from the
layer's own sublayers (verified by earlier tasks); the model's logits equal that followed by its two last layers (1e-10 in float64 on both
backends, float32 within 1e-4 of the float64 values from the same weights); a pass with fewer target tokens equals the leading positions of the
full pass; the decoder is causal; every position depends on every source token."""

import numpy as np
import pytest

import f15common as common

ATOL = 1e-10


@pytest.mark.parametrize('case_id', common.CASE_IDS)
@pytest.mark.parametrize('backend_name', common.BACKENDS)
def test_ac02_encode_decode_and_forward_equal_the_compositions_of_section_4(backend_name, case_id):
    """AC-02: for the cases of section 8 (S = T, S > T, S < T, T = 1, rms and layer norm, both positional layers, units given and default,
    dropout above 0 in evaluation mode, batch 1) on each backend (float64): encode(source) equals encoder_norm(encoder_n(... encoder_1(
    source_positions(source_embedding(source))))), decode(target, memory) equals the decoder loop, and forward(inputs) equals
    decode(inputs[:, S:], encode(inputs[:, :S])), each within 1e-10; the shapes are (N, S, D) and (N, t, D)."""
    case = common.CASES[case_id]
    common.setup(backend_name, 'manual', 'float64')
    layer = common.make_layer(case)
    tokens = common.joined(case)
    src, tgt = tokens[:, :case['s']], tokens[:, case['s']:]
    memory = layer.encode(common.ints(src), False)
    assert tuple(memory.shape) == (case['n'], case['s'], case['d'])
    common.assert_close(memory, common.ref_encode(layer, common.ints(src)), ATOL, 'encode')
    for t in case['ts']:
        out = layer.decode(common.ints(tgt[:, :t]), memory, False)
        assert tuple(out.shape) == (case['n'], t, case['d'])
        common.assert_close(out, common.ref_decode(layer, common.ints(tgt[:, :t]), memory), ATOL, 'decode t={}'.format(t))
    full = layer.forward(common.ints(tokens), False)
    assert tuple(full.shape) == (case['n'], case['t'], case['d'])
    common.assert_close(full, common.ref_decode(layer, common.ints(tgt), common.ref_encode(layer, common.ints(src))), ATOL, 'forward')


@pytest.mark.parametrize('case_id', common.CASE_IDS)
def test_ac02_forward_accepts_floats_of_whole_numbers_as_trainer_passes_them(case_id):
    """AC-02 / section 4: a float array of whole numbers (what Trainer passes) gives the same output as the integer array."""
    case = common.CASES[case_id]
    common.setup('numpy', 'manual', 'float64')
    layer = common.make_layer(case)
    tokens = common.joined(case)
    common.assert_close(layer.forward(common.floats(tokens), False), layer.forward(common.ints(tokens), False), 0.0, 'float versus int input')


@pytest.mark.parametrize('case_id', common.CASE_IDS)
@pytest.mark.parametrize('backend_name', common.BACKENDS)
def test_ac02_model_logits_are_the_composition_followed_by_the_last_two_layers(backend_name, case_id):
    """AC-02: the model's logits (N, T, target_vocab) equal the composition of the first layer followed by the final normalisation and the
    Dense layer, within 1e-10 (float64), on each backend; the logits are finite and the model's forward has no dependence on the training
    flag when dropout is 0."""
    case = common.CASES[case_id]
    common.setup(backend_name, 'manual', 'float64')
    model  = common.make_model(case)
    tokens = common.joined(case)
    logits = model.forward(common.ints(tokens), False)
    assert tuple(logits.shape) == (case['n'], case['t'], case['tv'])
    common.assert_close(logits, common.ref_logits(model, common.ints(tokens), case['s']), ATOL, 'logits')
    if case['dropout'] == 0.0:
        common.assert_close(model.forward(common.ints(tokens), True), logits, ATOL, 'training flag')


@pytest.mark.parametrize('case_id', common.CASE_IDS)
@pytest.mark.parametrize('backend_name', common.BACKENDS)
def test_ac02_a_pass_with_fewer_target_tokens_equals_the_leading_positions_of_the_full_pass(backend_name, case_id):
    """AC-02 / section 4: inputs of S + t tokens (1 <= t <= T) give the leading t positions of the full pass, for the layer and for the model
    (1e-10, float64, evaluation mode, each backend)."""
    case = common.CASES[case_id]
    common.setup(backend_name, 'manual', 'float64')
    model  = common.make_model(case)
    tokens = common.joined(case)
    full   = common.to_np(model.forward(common.ints(tokens), False))
    for t in case['ts']:
        part = model.forward(common.ints(tokens[:, :case['s'] + t]), False)
        assert tuple(part.shape) == (case['n'], t, case['tv'])
        common.assert_close(part, full[:, :t, :], ATOL, 'model, t = {}'.format(t))
        common.assert_close(model.layers[0].forward(common.ints(tokens[:, :case['s'] + t]), False), common.to_np(model.layers[0].forward(common.ints(tokens), False))[:, :t, :], ATOL,
                            'layer, t = {}'.format(t))


@pytest.mark.parametrize('case_id', ['equal_learned_layer', 'long_source_rms_sin'])
@pytest.mark.parametrize('backend_name', common.BACKENDS)
def test_ac02_float32_stays_within_1e_4_of_the_float64_values(backend_name, case_id):
    """AC-02: under float32 the parameters and the logits are float32 and the logits are within 1e-4 of the float64 values of a model with the
    same weights (set by name); the layer's encode and forward are float32 too."""
    case = common.CASES[case_id]
    tokens = common.joined(case)
    common.setup(backend_name, 'manual', 'float64')
    model64 = common.make_model(case)
    want = common.to_np(model64.forward(common.ints(tokens), False))
    common.setup(backend_name, 'manual', 'float32')
    model32 = common.make_model(case)
    assert all(common.to_np(p.value).dtype == np.float32 for p in model32.parameters())
    got = model32.forward(common.ints(tokens), False)
    assert common.to_np(got).dtype == np.float32
    common.assert_close(got, want, 1e-4, 'float32 logits')
    layer = model32.layers[0]
    assert common.to_np(layer.encode(common.ints(tokens[:, :case['s']]), False)).dtype == np.float32


# ------------------------------------------------------------------ AC-03

@pytest.mark.parametrize('case_id', common.CASE_IDS)
@pytest.mark.parametrize('backend_name', common.BACKENDS)
def test_ac03_logits_at_a_position_do_not_depend_on_later_decoder_inputs(backend_name, case_id):
    """AC-03: changing the decoder input tokens after position t leaves the logits at positions 0 .. t unchanged (1e-10), for every t
    (the cases of section 8, both backends, float64); the positions after t do change for the test's own control of the change."""
    case = common.CASES[case_id]
    common.setup(backend_name, 'manual', 'float64')
    model  = common.make_model(case)
    tokens = common.joined(case)
    base   = common.to_np(model.forward(common.ints(tokens), False))
    s, t_len = case['s'], case['t']
    for t in range(t_len - 1):
        changed = tokens.copy()
        changed[:, s + t + 1:] = (changed[:, s + t + 1:] + 1) % case['tv']
        got = common.to_np(model.forward(common.ints(changed), False))
        common.assert_close(got[:, :t + 1, :], base[:, :t + 1, :], 1e-10, 'positions 0..{} after changing the inputs from {}'.format(t, t + 1))
        assert np.max(np.abs(got[:, t + 1:, :] - base[:, t + 1:, :])) > 1e-6, 'control: the later positions did not change'


@pytest.mark.parametrize('case_id', common.CASE_IDS)
@pytest.mark.parametrize('backend_name', common.BACKENDS)
def test_ac03_every_target_position_depends_on_every_source_token(backend_name, case_id):
    """AC-03: changing any single source token changes the logits at every target position (by more than 1e-9, each backend, float64): the
    encoder is not causal and every decoder position sees the whole memory."""
    case = common.CASES[case_id]
    common.setup(backend_name, 'manual', 'float64')
    model  = common.make_model(case)
    tokens = common.joined(case)
    base   = common.to_np(model.forward(common.ints(tokens), False))
    for j in range(case['s']):
        changed = tokens.copy()
        changed[:, j] = (changed[:, j] + 1) % case['sv']
        got = common.to_np(model.forward(common.ints(changed), False))
        for t in range(case['t']):
            assert np.max(np.abs(got[:, t, :] - base[:, t, :])) > 1e-9, 'target position {} does not depend on source token {}'.format(t, j)
