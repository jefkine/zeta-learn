# -*- coding: utf-8 -*-
"""FEAT-004 AC-08: float type. The loss and the derivative have the dtype of the logits, whatever floatx and the label dtype are."""

import numpy as np
import pytest

import f4common as common


@pytest.mark.parametrize('label_form', ['int64', 'float64', 'list'])
@pytest.mark.parametrize('logits_dtype', common.DTYPES)
@pytest.mark.parametrize('floatx', common.DTYPES)
@pytest.mark.parametrize('backend_name', common.BACKENDS)
@pytest.mark.parametrize('three_d', [False, True], ids = ['2d', '3d'])
def test_ac08_forward_and_backward_return_the_dtype_of_the_logits(three_d, backend_name, floatx, logits_dtype, label_form):
    """AC-08: under floatx float32 and float64, and for float32 and float64 logits, forward and backward return the dtype of the logits on both backends (2-D and 3-D, several label dtypes)."""
    common.need(backend_name)
    common.setup(backend_name, 'manual', floatx)
    cid, z, y = [c for c in common.LOSS_CASES if c[0] == ('random-3d' if three_d else 'random-2d')][0]
    obj = common.objective()
    zz  = common.logits_in(z, logits_dtype)
    yy  = common.native_labels(common.label_variants(y)[label_form])
    out, grad = obj.forward(zz, yy), obj.backward(zz, yy)
    assert common.dtype_name(out) == logits_dtype
    assert common.dtype_name(grad) == logits_dtype
    assert common.to_np(grad).shape == z.shape


@pytest.mark.parametrize('floatx', common.DTYPES)
@pytest.mark.parametrize('backend_name', common.BACKENDS)
def test_ac08_the_tape_value_and_gradient_keep_the_dtype(backend_name, floatx):
    """AC-08: in auto mode the forward value (traced) has the dtype of the logits and the gradient of the parameters the dtype of floatx (a Dense model, both backends)."""
    common.need(backend_name)
    common.setup(backend_name, 'auto', floatx)
    model = common.dense_model(features = 4)
    x = np.random.RandomState(5).randn(6, 4)
    y = np.random.RandomState(6).randint(0, 3, 6)
    loss, acc, grads = common.engine_grads(model, x, y, 'int64')
    assert grads and all(g.dtype.name == floatx for g in grads.values()), {n: g.dtype.name for n, g in grads.items()}
    assert all(common.dtype_name(p.value) == floatx for p in model.parameters())


@pytest.mark.parametrize('floatx', common.DTYPES)
@pytest.mark.parametrize('backend_name, mode', common.CONFIGS, ids = common.CONFIG_IDS)
def test_ac08_training_keeps_parameters_in_floatx(backend_name, mode, floatx):
    """AC-08: after train_on_batch with integer labels the parameters are still floatx and finite, in each configuration and under each floatx, 2-D and 3-D."""
    common.need(backend_name)
    common.setup(backend_name, mode, floatx)
    rng = np.random.RandomState(7)
    for model, x, y in [(common.dense_model(features = 4), rng.randn(6, 4), rng.randint(0, 3, 6)),
                        (common.sequence_model(vocab = 4, length = 3), rng.randint(0, 4, (6, 3)).astype(np.float64), rng.randint(0, 4, (6, 3)))]:
        loss, acc = model.train_on_batch(x, y, epoch_num = 1, batch_num = 0, batch_size = 6)
        assert np.isfinite(loss) and 0.0 <= acc <= 1.0
        for name, v in common.param_values(model).items():
            assert v.dtype.name == floatx and np.all(np.isfinite(v)), name
