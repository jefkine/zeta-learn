# -*- coding: utf-8 -*-
"""FEAT-016 AC-05: gradients with masks. Central finite differences (float64, relative error below 1e-6 on the scale of the array) agree with the hand-written
backward of MultiHeadAttention, TransformerBlock (also causal), CrossAttention and DecoderBlock with their masks, for the inputs and a sample of every
parameter; the whole Transformer with pad_token and the masked loss agrees with finite differences in manual mode and in auto mode (the layers' auto mode is
exercised through the model, which contains all four layers; the tape differentiates their forward code); the gradients of torch manual and auto agree with
numpy from the same weights (a fresh interpreter with ZTLEARN_BACKEND = torch)."""

import json
import subprocess
import sys

import numpy as np
import pytest

import f16common as common

LENGTHS = [5, 3, 1]
CLENGTHS = [6, 4, 2]


def layer_case(kind, **kw):
    common.setup('numpy', 'manual', 'float64')
    layer  = common.make_layer(kind, **kw)
    x      = common.layer_inputs(kind)
    inputs = x if kind in ('mha', 'block') else x
    mask   = common.ints(common.mask_for(LENGTHS if kind in ('mha', 'block') else CLENGTHS, 5 if kind in ('mha', 'block') else 6))
    key    = 'mask' if kind in ('mha', 'block') else 'context_mask'
    return layer, inputs, {key: mask}


def forward(layer, inputs, kwargs):
    given = common.arr(inputs) if isinstance(inputs, np.ndarray) else [common.arr(i) for i in inputs]
    return layer.forward(given, False, **kwargs)


@pytest.mark.parametrize('kind, kw', [('mha', {}), ('mha', dict(causal = True)), ('mha', dict(causal = True, rotary = True)), ('block', {}), ('block', dict(causal = True)),
                                       ('cross', {}), ('decoder', {})])
def test_ac05_manual_layer_gradients_equal_finite_differences_with_masks(kind, kw):
    """AC-05: for a random upstream gradient R, d sum(forward * R) / d input (every input) and / d parameter (sampled entries of every parameter) from backward
    equal central differences (h = 1e-6) with the masks given, relative error below 1e-6."""
    layer, inputs, kwargs = layer_case(kind, **kw)
    out = forward(layer, inputs, kwargs)
    R   = np.random.RandomState(9).normal(0, 1, tuple(out.shape))
    forward(layer, inputs, kwargs)
    for p in layer.parameters():
        p.grad = None
    grad = layer.backward(common.arr(R))
    grads = [common.to_np(g) for g in (grad if isinstance(grad, (list, tuple)) else [grad])]
    arrays = [inputs] if isinstance(inputs, np.ndarray) else list(inputs)
    analytic = {p.name: common.to_np(p.grad) for p in layer.parameters()}

    def scalar():
        return float(np.sum(common.to_np(forward(layer, arrays if len(arrays) > 1 else arrays[0], kwargs)) * R))

    for which, array in enumerate(arrays):
        for i in common.sample_indices(array.size, 'input{}'.format(which)):
            moved = [a.copy() for a in arrays]
            vals  = []
            for sign in (1.0, -1.0):
                moved[which].reshape(-1)[i] += sign * 1e-6
                vals.append(float(np.sum(common.to_np(forward(layer, moved if len(moved) > 1 else moved[0], kwargs)) * R)))
                moved[which].reshape(-1)[i] -= sign * 1e-6
            assert abs((vals[0] - vals[1]) / 2e-6 - grads[which].reshape(-1)[i]) <= 1e-6 * max(1.0, abs(grads[which]).max()), (which, i)
    for p in layer.parameters():
        idx = common.sample_indices(int(np.prod(p.value.shape)), p.name)
        fd  = common.fd_entries(scalar, p, idx)
        common.assert_rel(analytic[p.name].reshape(-1)[idx], fd, 1e-6, p.name)


@pytest.mark.parametrize('mode', ['manual', 'auto'])
def test_ac05_the_model_with_pad_token_and_masked_loss_equals_finite_differences(mode):
    """AC-05: the gradient of every parameter of Transformer(pad_token = 0) (padded sources and targets, the masked loss) equals central differences of the loss
    (sampled entries, relative error below 1e-6), in manual and in auto mode."""
    common.setup('numpy', mode, 'float64')
    model = common.make_model(pad_token = common.PAD, num_layers = 1)
    x, y  = common.joined(common.SOURCES, common.TARGETS)
    loss, grads = common.int_grads(model, x, y)

    def scalar():
        logits = common.to_np(model.forward(common.arr(x), False))
        return common.masked_loss_np(logits, y)[0]

    assert abs(loss - scalar()) <= 1e-9
    for p in model.parameters():
        idx = common.sample_indices(int(np.prod(p.value.shape)), p.name, limit = 12, count = 4)
        common.assert_rel(grads[p.name].reshape(-1)[idx], common.fd_entries(scalar, p, idx), 1e-6, p.name)


def test_ac05_auto_equals_manual_on_the_model():
    """AC-05: auto and manual mode give the same loss and parameter gradients (within 1e-9) on the padded model with the masked loss."""
    out = {}
    for mode in ('manual', 'auto'):
        common.setup('numpy', mode, 'float64')
        model = common.make_model(pad_token = common.PAD)
        out[mode] = common.int_grads(model, *common.joined(common.SOURCES, common.TARGETS))
    assert abs(out['manual'][0] - out['auto'][0]) <= 1e-9 and sorted(out['manual'][1]) == sorted(out['auto'][1])
    for k, v in out['manual'][1].items():
        common.assert_rel(out['auto'][1][k], v, 1e-9, k)


SCRIPT = ('import sys, json; sys.path.insert(0, {here!r}); import f16common as c; '
          'c.setup("torch", sys.argv[1], "float64"); m = c.make_model(pad_token = c.PAD); '
          'l, g = c.int_grads(m, *c.joined(c.SOURCES, c.TARGETS)); print(json.dumps({{"loss": l, "grads": {{k: v.tolist() for k, v in g.items()}}}}))')


@pytest.mark.parametrize('mode', ['manual', 'auto'])
def test_ac05_torch_gradients_agree_with_numpy_from_the_same_weights(mode):
    """AC-05: in a fresh interpreter on the torch backend (float64), the loss and every parameter gradient of the padded model with the masked loss equal those
    of numpy manual within 1e-9 (relative), in manual and auto mode."""
    pytest.importorskip('torch')
    proc = common.run([sys.executable, '-c', SCRIPT.format(here = common.HERE), mode], extra_env = {'ZTLEARN_BACKEND': 'torch'}, timeout = 900)
    assert proc.returncode == 0, proc.stderr[-2000:]
    got = json.loads(proc.stdout.strip().splitlines()[-1])
    common.setup('numpy', 'manual', 'float64')
    loss, grads = common.int_grads(common.make_model(pad_token = common.PAD), *common.joined(common.SOURCES, common.TARGETS))
    assert abs(got['loss'] - loss) <= 1e-9 and sorted(got['grads']) == sorted(grads)
    for k, v in grads.items():
        common.assert_rel(np.array(got['grads'][k]), v, 1e-9, k)
