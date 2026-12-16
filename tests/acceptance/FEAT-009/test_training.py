# -*- coding: utf-8 -*-
"""FEAT-009 AC-06: a small Sequential (Embedding, PositionalEmbedding, TransformerBlock with MixtureOfExperts, Dense) trained with scce on the toy
task of f9common (reverse a sequence of VOCAB tokens) lowers its loss by a stated factor in a stated number of epochs, on both backends and in both
modes; a frozen MoE layer's parameters do not change while the rest trains. The constants are in f9common (EPOCHS, LOSS_FACTOR, ...)."""

import numpy as np
import pytest

import f9common as common

EARLY_EPOCH, EARLY_FACTOR = 6, 0.5      # the mean loss of epoch number EARLY_EPOCH (1-based) is at most EARLY_FACTOR times that of epoch 1


@pytest.mark.parametrize('backend_name, mode', common.CONFIGS, ids = common.CONFIG_IDS)
def test_ac06_training_lowers_the_loss_by_the_stated_factor(backend_name, mode):
    """AC-06 / FR-04: in each of the four configurations the mean loss of the last of EPOCHS = 10 epochs is at most LOSS_FACTOR = 0.1 times the mean loss of the first, and the loss of epoch 6 is at most 0.5 times that of epoch 1 (task: reverse a sequence of 5 tokens over 5 symbols; 256 training sequences, batch 32, adam 0.01, float64; one block with MixtureOfExperts(4, top_k = 2, units = 16)); the gate and the experts have moved."""
    common.setup(backend_name, mode, 'float64')
    model  = common.lm_model()
    before = common.param_values(model)
    losses = common.train_lm(model)
    assert len(losses) == common.EPOCHS and all(np.isfinite(losses))
    assert losses[-1] <= common.LOSS_FACTOR * losses[0], losses
    assert losses[EARLY_EPOCH - 1] <= EARLY_FACTOR * losses[0], losses
    after = common.param_values(model)
    assert any('/gate/weights' in n and not np.array_equal(before[n], after[n]) for n in before)
    assert any('/expert_0/hidden/weights' in n and not np.array_equal(before[n], after[n]) for n in before)


@pytest.mark.parametrize('backend_name, mode', common.CONFIGS, ids = common.CONFIG_IDS)
def test_ac06_a_frozen_mixture_layer_does_not_change_while_the_rest_trains(backend_name, mode):
    """AC-06 / section 8: with the MixtureOfExperts of the block frozen (trainable = False), FROZEN_EPOCHS epochs of training leave every parameter of the gate and of every expert bit-identical, while the parameters of the embedding, the attention, the norms and the output layer change."""
    common.setup(backend_name, mode, 'float64')
    model = common.lm_model()
    moe   = common.find_all(model, 'MixtureOfExperts')
    assert len(moe) == 1
    moe[0].trainable = False
    before = common.param_values(model)
    losses = common.train_lm(model, common.FROZEN_EPOCHS)
    assert all(np.isfinite(losses))
    after = common.param_values(model)
    frozen = [n for n in before if '/feed_forward/' in n]
    assert len(frozen) == 2 + 4 * common.EXPERTS and all(np.array_equal(before[n], after[n]) for n in frozen)
    others = [n for n in before if '/feed_forward/' not in n]
    changed = [n for n in others if not np.array_equal(before[n], after[n])]
    for part in ('embedding_1/weights', '/attention/query/weights', '/norm_1/gamma', 'dense_1/weights'):
        assert any(part in n for n in changed), (part, changed)


@pytest.mark.parametrize('backend_name', common.BACKENDS)
def test_ac06_a_frozen_layer_passes_the_gradient_on_to_the_layers_before_it(backend_name):
    """AC-06 / section 8: in Dense, MixtureOfExperts, Dense with the mixture frozen the first Dense still gets exactly the gradient it gets when the mixture is trainable (within 1e-12), the mixture's parameters get none, in manual and auto mode."""
    from ztlearn.dl.layers import Dense
    from ztlearn.dl.models import Sequential

    def grads(frozen, mode):
        common.setup(backend_name, mode, 'float64')
        model = Sequential(init_method = 'he_uniform')
        model.add(Dense(4, input_shape = (3, 5)))
        model.add(common.moe_class()(3, top_k = 2, units = 6))
        model.add(Dense(2))
        model.compile(loss = 'mse', optimizer = common.optimizer(0.05))
        common.seed_model(model, 3)
        common.find_all(model, 'MixtureOfExperts')[0].trainable = not frozen
        return common.engine_grads(model, common.gaussian((4, 3, 5), 1), common.gaussian((4, 3, 2), 2))[1]

    for mode in ('manual', 'auto'):
        free, frozen = grads(False, mode), grads(True, mode)
        assert not any('mixtureofexperts' in n for n in frozen)
        assert any('mixtureofexperts' in n for n in free)
        for n in frozen:
            common.assert_close(frozen[n], free[n], 1e-12, n)
        assert 'dense_1/weights' in frozen and np.any(frozen['dense_1/weights'] != 0)
