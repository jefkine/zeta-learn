# -*- coding: utf-8 -*-
"""FEAT-009 AC-08: a TransformerBlock built without feed_forward is unchanged. The stored values (block_5acfb2a.json, made by gen_stored.py
from the tree of commit 5acfb2a) are: the sublayers and parameters, the output and the gradients of one pass with every parameter set from a
closed formula (so that they do not depend on the initializer), and the values the initializers draw after B.seed(123).

How the weights are set: f9common.formula_values gives every parameter 0.5 * sin(0.37 k + phase(name)), k the flat index from 1, phase from the
crc32 of the parameter's full name; gains are 1 + 0.4 times that. Inputs: x = 0.8 cos(0.21 k + 0.5), R = 0.6 sin(0.53 k + 1.1)."""

import json
import os

import numpy as np
import pytest

import f9common as common


def stored():
    with open(os.path.join(common.HERE, 'block_5acfb2a.json')) as f:
        return json.load(f)


CASES = list(common.BLOCK_CASES)


def test_ac08_the_stored_file_is_what_the_generator_describes():
    """AC-08 (data): the stored file has the two block cases and the seeded initial values, each case with sublayers, parameters, output, dx and a gradient per parameter."""
    data = stored()
    assert sorted(data) == sorted(CASES + ['seeded_init'])
    for name in CASES:
        rec = data[name]
        assert sorted(p[0] for p in rec['parameters']) == sorted(rec['grads'])
        assert np.array(rec['output']).shape == (common.BLOCK_BATCH,) + common.BLOCK_SHAPE
    assert [s[1] for s in data['default']['sublayers']][:2] == ['TransformerBlock', 'LayerNormalization']
    assert any(s[0] == 'lyr/feed_forward' and s[1] == 'FeedForward' for s in data['default']['sublayers'])
    assert len(data['seeded_init']) == len(data['default']['parameters']) == 16


@pytest.mark.parametrize('case', CASES)
def test_ac08_sublayer_names_and_classes_and_parameter_names_and_shapes_are_as_before(case):
    """AC-08 / section 3: for a block built without feed_forward (named lyr, built for (3, 4)) the layer and all its descendants, in order, have the names and classes of the tree of 5acfb2a, and the parameters have the names and shapes of 5acfb2a (default FeedForward as sublayer feed_forward)."""
    common.setup('numpy', 'manual', 'float64')
    block = common.block_case(case)
    want  = stored()[case]
    assert [[s.name, type(s).__name__] for s in block.iter_layers()] == want['sublayers']
    assert [[p.name, list(p.value.shape)] for p in block.parameters()] == want['parameters']
    assert [type(s).__name__ for s in block.sublayers()][-1] == 'FeedForward'


@pytest.mark.parametrize('case', CASES)
def test_ac08_output_and_gradients_equal_the_values_stored_from_5acfb2a(case):
    """AC-08 / section 5: with every parameter set from the formula, the output, the input gradient and every parameter gradient of one training forward and backward pass (numpy, float64, manual) equal the values stored from commit 5acfb2a within 1e-12."""
    common.setup('numpy', 'manual', 'float64')
    block = common.block_case(case)
    want  = stored()[case]
    shape = (common.BLOCK_BATCH,) + common.BLOCK_SHAPE
    out, dx, _ = common.manual_pass(block, common.formula_input(shape, 'x'), common.formula_input(shape, 'r'))
    common.assert_close(out, np.array(want['output']), 1e-12, 'output')
    common.assert_close(dx, np.array(want['dx']), 1e-12, 'dx')
    assert sorted(p.name for p in block.parameters()) == sorted(want['grads'])
    for p in block.parameters():
        common.assert_close(p.grad, np.array(want['grads'][p.name]), 1e-12, p.name)


@pytest.mark.parametrize('case', CASES)
def test_ac08_the_auto_mode_gives_the_stored_gradients_too(case):
    """AC-08: the tape gives the stored output and gradients within 1e-9 (numpy, float64, auto): the default network is differentiable as before."""
    common.setup('numpy', 'auto', 'float64')
    block = common.block_case(case)
    want  = stored()[case]
    shape = (common.BLOCK_BATCH,) + common.BLOCK_SHAPE
    out, dx, pg = common.auto_pass(block, common.formula_input(shape, 'x'), common.formula_input(shape, 'r'), 'numpy')
    common.assert_close(out, np.array(want['output']), 1e-9, 'output')
    common.assert_close(dx, np.array(want['dx']), 1e-9, 'dx')
    for p in block.parameters():
        common.assert_close(pg[common.short(block, p)], np.array(want['grads'][p.name]), 1e-9, p.name)


def test_ac08_the_initial_values_from_the_same_seed_are_those_of_5acfb2a():
    """AC-08 / section 5: TransformerBlock(2) added to a Sequential(init_method = 'glorot_uniform') after B.seed(123) (numpy, float64) has the parameter names of 5acfb2a in the same order and, from the same seed, the same initial values (within 1e-12): building the default block draws the same numbers in the same order as before."""
    common.setup('numpy', 'manual', 'float64')
    got  = common.seeded_init_record()
    want = stored()['seeded_init']
    assert sorted(got) == sorted(want)
    for n in want:
        common.assert_close(np.array(got[n]), np.array(want[n]), 1e-12, n)


def test_ac08_a_block_with_feed_forward_none_is_the_default_block():
    """AC-08 / section 4: feed_forward = None (given explicitly) gives the same sublayers, parameter names, shapes and output as leaving it out, from the same formula weights."""
    from ztlearn.dl.layers import TransformerBlock
    common.setup('numpy', 'manual', 'float64')
    default = common.block_case('default')
    explicit = TransformerBlock(2, feed_forward = None)
    explicit.name = 'lyr'
    explicit.build(common.BLOCK_SHAPE)
    common.set_formula(explicit)
    assert [[s.name, type(s).__name__] for s in explicit.iter_layers()] == [[s.name, type(s).__name__] for s in default.iter_layers()]
    x = common.formula_input((common.BLOCK_BATCH,) + common.BLOCK_SHAPE, 'x')
    assert np.array_equal(common.forward_np(explicit, x), common.forward_np(default, x))
