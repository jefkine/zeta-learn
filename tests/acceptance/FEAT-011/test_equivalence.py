# -*- coding: utf-8 -*-
"""FEAT-011 AC-08: a tied GPT equals a Sequential assembled by the test from the same layers (the layers of spec section 4, the last one
TiedDense on the first layer's Embedding); manual and auto mode agree (1e-8), torch agrees with numpy (1e-8, float64), and gradients of chosen
entries of the embedding weights agree with central finite differences (relative error below 1e-5).

The weights are seeded numpy values keyed by the parameter name (f11common.seed_random), so every configuration has the same values. Finite
differences are taken without experts or with every expert kept (expert_top_k None): no kept set can change under the step. The agreement
tests also use expert_top_k = 2 of 4 experts with the seeded weights of FEAT-010 (no tie in a kept set there, and tying does not touch the
gates)."""

import numpy as np
import pytest

import f11common as common

MODEL_SEED, MODEL_SCALE = 7, 0.8
EXPERTS = 4
# (normalization, positional, num_experts, expert_top_k)
VARIANTS = [('layer', 'learned', None, None), ('rms', 'sinusoidal', None, None), ('layer', 'learned', EXPERTS, None),
            ('rms', 'sinusoidal', EXPERTS, 2), ('layer', 'sinusoidal', EXPERTS, 2)]
VARIANT_IDS = ['layer-learned', 'rms-sinusoidal', 'layer-learned-experts', 'rms-sinusoidal-experts-top2', 'layer-sinusoidal-experts-top2']


def gpt(backend_name, mode, norm, pos, experts, top_k, tie = True):
    common.setup(backend_name, mode, 'float64')
    model = common.gpt_class()(normalization = norm, positional = pos, num_experts = experts, expert_top_k = top_k, tie_weights = tie,
                               **common.EQ)
    model.compile(optimizer = common.optimizer())
    common.seed_random(model, MODEL_SEED, MODEL_SCALE)
    return model


def hand(backend_name, mode, norm, pos, experts, top_k, tie = True):
    common.setup(backend_name, mode, 'float64')
    model = common.by_hand(normalization = norm, positional = pos, num_experts = experts, expert_top_k = top_k, tie = tie, **common.EQ)
    model.compile(loss = 'sparse_categorical_crossentropy', optimizer = common.optimizer())
    common.seed_random(model, MODEL_SEED, MODEL_SCALE)
    return model


def batch(vocab_x = 7):
    return common.tokens_np(4, 5, vocab_x, seed = 4), common.tokens_np(4, 5, 7, seed = 5)


def grads_of(maker, backend_name, mode, variant):
    model = maker(backend_name, mode, *variant)
    x, y  = batch()
    return common.int_grads(model, x, y)


@pytest.mark.parametrize('variant', VARIANTS, ids = VARIANT_IDS)
@pytest.mark.parametrize('backend_name', common.BACKENDS)
def test_ac08_a_tied_gpt_equals_the_hand_assembled_sequential_in_logits_and_gradients(backend_name, variant):
    """AC-08 / section 3: from the same weights a GPT with tie_weights = True and the Sequential assembled here from Embedding, the positional
    layer, the blocks, the final norm and TiedDense(embedding) give the same logits and the same loss and parameter gradients within 1e-10
    (float64), for both normalizations, both positional layers and with experts, on both backends; the layers of the two have the same
    classes and the parameter names are the same."""
    a, b = gpt(backend_name, 'manual', *variant), hand(backend_name, 'manual', *variant)
    assert [type(l) for l in a.layers] == [type(l) for l in b.layers]
    assert [p.name for p in a.parameters()] == [p.name for p in b.parameters()]
    assert type(a.layers[-1]).__name__ == 'TiedDense'
    x, y = batch()
    common.assert_close(a.forward(x), common.to_np(b.forward(x)), 1e-10, 'logits')
    la, ga = common.int_grads(a, x, y)
    lb, gb = common.int_grads(b, x, y)
    assert abs(la - lb) <= 1e-10
    assert sorted(ga) == sorted(gb) and 'embedding_1/weights' in ga
    for name in ga:
        common.assert_close(ga[name], gb[name], 1e-10, name)


@pytest.mark.parametrize('variant', VARIANTS[:2], ids = VARIANT_IDS[:2])
@pytest.mark.parametrize('backend_name', common.BACKENDS)
def test_ac08_the_untied_model_is_a_different_function(backend_name, variant):
    """AC-08 (control): the tied model's logits are not those of the untied model with the same other weights (tying changes the output
    matrix): the logits differ by more than 1e-3 somewhere, and the untied model has the two extra dense parameters."""
    tied, plain = gpt(backend_name, 'manual', *variant), gpt(backend_name, 'manual', *variant, tie = False)
    x, _ = batch()
    assert np.abs(common.to_np(tied.forward(x)) - common.to_np(plain.forward(x))).max() > 1e-3
    assert len(plain.parameters()) == len(tied.parameters()) + 2


@pytest.mark.parametrize('variant', VARIANTS, ids = VARIANT_IDS)
@pytest.mark.parametrize('backend_name', common.BACKENDS)
def test_ac08_manual_and_auto_gradients_agree(backend_name, variant):
    """AC-08 / FR-02: for a tied GPT the parameter gradients in manual and auto mode agree within 1e-8 on numpy and on torch (float64), and
    so do the losses; the embedding's gradient is among them and no gradient is named after the TiedDense or the dense layer."""
    manual = grads_of(gpt, backend_name, 'manual', variant)
    auto   = grads_of(gpt, backend_name, 'auto', variant)
    assert abs(manual[0] - auto[0]) <= 1e-8
    assert sorted(manual[1]) == sorted(auto[1]) and 'embedding_1/weights' in manual[1]
    assert not any('tieddense' in n for n in manual[1]) and not any(n.startswith('dense_1') for n in manual[1])
    for name in manual[1]:
        common.assert_close(auto[1][name], manual[1][name], 1e-8, name)
    assert any(np.any(g != 0) for g in manual[1].values())


@pytest.mark.parametrize('variant', VARIANTS, ids = VARIANT_IDS)
@pytest.mark.parametrize('mode', ['manual', 'auto'])
def test_ac08_torch_gradients_agree_with_numpy(mode, variant):
    """AC-08: the gradients and the loss of a tied GPT on torch (manual and auto) equal those on numpy (manual) within 1e-8 (float64), also
    with experts and expert_top_k = 2."""
    common.need('torch')
    want = grads_of(gpt, 'numpy', 'manual', variant)
    got  = grads_of(gpt, 'torch', mode, variant)
    assert abs(got[0] - want[0]) <= 1e-8
    assert sorted(got[1]) == sorted(want[1])
    for name in want[1]:
        common.assert_close(got[1][name], want[1][name], 1e-8, name)


@pytest.mark.parametrize('variant', VARIANTS, ids = VARIANT_IDS)
@pytest.mark.parametrize('backend_name, mode', common.CONFIGS, ids = common.CONFIG_IDS)
def test_ac08_the_logits_agree_across_backends_and_modes(backend_name, mode, variant):
    """AC-08: the logits (float64) of every configuration equal those of numpy / manual within 1e-8."""
    x, _ = batch()
    want = common.to_np(gpt('numpy', 'manual', *variant).forward(x))
    common.assert_close(gpt(backend_name, mode, *variant).forward(x), want, 1e-8, 'logits')


FD_VARIANTS = [VARIANTS[0], VARIANTS[1], VARIANTS[2]]


@pytest.mark.parametrize('variant', FD_VARIANTS, ids = [VARIANT_IDS[i] for i in range(3)])
@pytest.mark.parametrize('backend_name, mode', common.CONFIGS, ids = common.CONFIG_IDS)
def test_ac08_chosen_entries_of_the_embedding_gradient_agree_with_central_finite_differences(backend_name, mode, variant):
    """AC-08: for three entries of the embedding weights of a tied GPT (the entry with the largest gradient, an entry of the row of the most
    frequent token, an entry of the row of the token 6 that does not occur in the batch, whose gradient comes from the output side only) the
    gradient agrees with the central difference of the loss (step 1e-6, float64) to a relative error below 1e-5, in every configuration."""
    from ztlearn import backend as B
    model = gpt(backend_name, mode, *variant)
    x, y  = batch(vocab_x = 6)
    assert 6 not in x
    loss, grads = common.int_grads(model, x, y)
    g     = grads['embedding_1/weights']
    count = np.bincount(x.reshape(-1), minlength = 7)
    entries = [tuple(int(i) for i in np.unravel_index(int(np.argmax(np.abs(g))), g.shape)), (int(np.argmax(count)), 3), (6, 1)]
    param = [p for p in model.parameters() if p.name == 'embedding_1/weights'][0]
    base  = common.to_np(param.value)
    for idx in entries:
        assert abs(g[idx]) > 1e-6, (idx, g[idx])

        def loss_at(delta):
            moved = base.copy()
            moved[idx] += delta
            param.value[...] = B.asarray(moved, dtype = B.dtype(param.value))
            return common.int_grads(model, x, y)[0]

        fd = (loss_at(common.FD_STEP) - loss_at(-common.FD_STEP)) / (2 * common.FD_STEP)
        loss_at(0.0)
        rel = abs(fd - g[idx]) / max(abs(fd), abs(g[idx]))
        assert rel < 1e-5, 'entry {}: finite difference {:.8g}, gradient {:.8g}, relative error {:.3g}'.format(idx, fd, g[idx], rel)


def test_ac08_the_row_of_a_token_that_does_not_occur_has_a_gradient_only_through_the_output():
    """AC-08 (control of the FD points): with tokens in 0..5 only, the embedding row of token 6 has a non-zero gradient in a tied model
    (the output-side part), and an untied model gives it a zero gradient."""
    tied  = gpt('numpy', 'manual', 'layer', 'learned', None, None)
    plain = gpt('numpy', 'manual', 'layer', 'learned', None, None, tie = False)
    x, y  = batch(vocab_x = 6)
    gt = common.int_grads(tied, x, y)[1]['embedding_1/weights']
    gp = common.int_grads(plain, x, y)[1]['embedding_1/weights']
    assert np.abs(gt[6]).sum() > 1e-6 and np.all(gp[6] == 0.0)


@pytest.mark.parametrize('variant', [VARIANTS[0], VARIANTS[3]], ids = [VARIANT_IDS[0], VARIANT_IDS[3]])
@pytest.mark.parametrize('backend_name', common.BACKENDS)
def test_ac08_auto_mode_trains_a_tied_gpt_without_any_hand_written_backward(monkeypatch, backend_name, variant):
    """AC-08 / FR-02 ('in auto mode nothing special is needed'): in auto mode on either backend a training batch of a tied GPT runs with the
    backward of every layer class of the model (TiedDense and Embedding included), of the activations and of the objectives replaced by
    functions that raise; the gradients equal the manual ones within 1e-8, nothing is left in tied_gradient, and the embedding weights
    changed."""
    want = grads_of(gpt, backend_name, 'manual', variant)
    model = gpt(backend_name, 'auto', *variant)
    x, y  = batch()
    common.forbid_manual_backward(monkeypatch, model)
    loss, grads = common.int_grads(model, x, y)
    assert abs(loss - want[0]) <= 1e-8
    for name in want[1]:
        common.assert_close(grads[name], want[1][name], 1e-8, name)
    before = common.to_np(model.layers[0].weights.value)
    model.train_on_batch(x, y, epoch_num = 1, batch_num = 1, batch_size = 4)
    assert not np.array_equal(before, common.to_np(model.layers[0].weights.value))
    assert model.layers[0].tied_gradient is None
