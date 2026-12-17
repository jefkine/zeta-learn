# -*- coding: utf-8 -*-
"""FEAT-012 AC-03: property P (the score between a query at position i and a key at position j is a function of the two unrotated vectors and of
i - j only; shifting a whole sequence leaves the scores unchanged) and the effect of permuting positions.

The construction (exact, no approximation) used to compare the LAYER with the property:

  * Let x be a sequence of T vectors and x_long the sequence of T + s vectors whose LAST T vectors are x (the first s are a prefix of other
    vectors). The query and key sublayers are Dense layers, so the unrotated query/key of a vector is the same wherever it sits; with the
    rotation, the score between the vectors at positions s + i and s + j of x_long is a function of the vectors and of i - j only, hence
    equals the score between the vectors at i and j of x.
  * The attention weights of a row are exp(score) divided by the row sum, so the weights of x_long restricted to the last T rows and the
    last T columns, divided again by their own row sum (the prefix columns take away part of the mass, the division gives it back), must be
    exactly the weights of x. This holds for a non-causal layer and for a causal one (row s + i has the columns 0 .. s + i, the restriction
    keeps s .. s + i and the division gives the causal row i of x). The check compares the layer with itself at two placements, so it
    needs no reference; AC-02 pins the layer to the formula, and the formula's own invariance is checked here too (f12common.attention_ref
    with an offset equals the unshifted scores).
  * Control: the same restriction-and-division with rotary = False passes too (nothing depends on position), so the check alone does not
    show that the rotation is there; it is the pair (AC-02: equal to the formula, here: invariant under the shift, and: the weights DO
    change with the distance, below) that does. The numpy formula with the query rotated only is shown to break the invariance, so the
    check can fail.
  * Distance only: with the same vector at every position the scores form a Toeplitz matrix; seen through the weights of a non-causal
    layer, log W[i + 1, j + 1] - log W[i, j] does not depend on j, and the rows of W differ from one another (they depend on i - j).
  * Permutation: for a non-causal layer without rotation the output of the permuted input is the permuted output; with rotation it is not."""

import numpy as np
import pytest

import f12common as common

N, T, DIM = 2, 4, 8
SHIFTS    = [1, 3, 7]


def seq(t, phase = 0.3, n = N, dim = DIM):
    return common.formula_input((n, t, dim), phase, 1.5)


def restricted(w_long, s, causal):
    """ the last rows and columns of the weights of the long sequence, divided by their own row sums """
    block = w_long[..., s:, s:]
    return block / np.sum(block, axis = -1, keepdims = True), block


@pytest.mark.parametrize('backend_name', common.BACKENDS)
@pytest.mark.parametrize('causal', [False, True], ids = ['full', 'causal'])
@pytest.mark.parametrize('heads, dim', [(2, 8), (1, 6), (4, 16)], ids = ['h2-d4', 'h1-d6', 'h4-d4'])
@pytest.mark.parametrize('shift', SHIFTS)
def test_ac03_the_layer_weights_are_unchanged_when_the_same_vectors_sit_later_in_a_longer_sequence(backend_name, causal, heads, dim, shift):
    """AC-03: with rotary = True the attention_weights of x (T = 4) equal, within 1e-10 (float64), the weights of x_long (the prefix of
    `shift` other vectors followed by x) taken on the last T rows and columns and divided by their row sums (construction in the module
    docstring), on both backends, causal and not, for shifts 1, 3 and 7; the prefix does take mass from the block (row sums below 1) in the
    full layer."""
    common.setup(backend_name, 'manual', 'float64')
    layer = common.make_mha(heads, dim, T, causal = causal, rotary = True)
    x      = seq(T, 0.3, dim = dim)
    prefix = seq(shift, 2.1, dim = dim)
    layer.forward(common.arr(x), False)
    base = common.to_np(layer.attention_weights)
    layer.forward(common.arr(np.concatenate([prefix, x], axis = 1)), False)
    long = common.to_np(layer.attention_weights)
    assert long.shape == (N, heads, T + shift, T + shift)
    again, block = restricted(long, shift, causal)
    common.assert_close(again, base, 1e-10, 'weights of the shifted placement')
    if not causal:
        assert np.any(block.sum(axis = -1) < 1.0 - 1e-6)


@pytest.mark.parametrize('causal', [False, True], ids = ['full', 'causal'])
@pytest.mark.parametrize('shift', SHIFTS + [20])
def test_ac03_the_formula_scores_do_not_change_when_every_position_is_shifted(causal, shift):
    """AC-03 (the test's own formula): the scores of f12common.attention_ref for the same vectors at positions shifted by a constant
    (offset = shift) equal the unshifted scores within 1e-9, and so do the weights, for the layer's weights from the closed formula."""
    common.setup('numpy', 'manual', 'float64')
    p = common.param_arrays(common.make_mha(2, 8, T, causal = causal, rotary = True))
    x = seq(T)
    _, w0, s0 = common.attention_ref(x, p, 2, causal, True, 0)
    _, w1, s1 = common.attention_ref(x, p, 2, causal, True, shift)
    mask = np.tril(np.ones((T, T), dtype = bool)) if causal else np.ones((T, T), dtype = bool)
    assert np.abs((s0 - s1)[..., mask]).max() < 1e-9
    assert np.abs(w0 - w1).max() < 1e-9


def test_ac03_control_the_invariance_check_can_fail():
    """AC-03 (control of the construction): the numpy formula that rotates the query only (a wrong scheme: the score then depends on the
    absolute position) changes its scores by more than 1e-3 under a shift of 5 positions; so the invariance checks above are able to reject a wrong
    rotation."""
    common.setup('numpy', 'manual', 'float64')
    p = common.param_arrays(common.make_mha(2, 8, T, rotary = True))
    x = seq(T)
    a = common.attention_ref(x, p, 2, False, True, 0, False)[2]
    b = common.attention_ref(x, p, 2, False, True, 5, False)[2]
    assert np.abs(a - b).max() > 1e-3


@pytest.mark.parametrize('backend_name', common.BACKENDS)
@pytest.mark.parametrize('heads, dim', [(2, 8), (1, 6)], ids = ['h2-d4', 'h1-d6'])
def test_ac03_with_the_same_vector_everywhere_the_weights_depend_on_the_distance_only(backend_name, heads, dim):
    """AC-03: x with the same vector at every one of 6 positions, non-causal rotary layer: log W[i + 1, j + 1] - log W[i, j] is the same
    for every j (within 1e-9) for each i, i.e. the scores form a Toeplitz matrix (they depend on i - j only), while the rows of W are not
    equal to each other (differences above 1e-3): the weights do depend on the distance."""
    common.setup(backend_name, 'manual', 'float64')
    layer = common.make_mha(heads, dim, 6, causal = False, rotary = True)
    vector = seq(1, 0.9, 1, dim)
    x = np.repeat(vector, 6, axis = 1)
    layer.forward(common.arr(x), False)
    w = common.to_np(layer.attention_weights)[0]
    logw = np.log(w)
    for head in range(heads):
        for i in range(5):
            diff = logw[head, i + 1, 1:] - logw[head, i, :-1]
            assert np.ptp(diff) < 1e-9, (head, i, diff)
        assert np.abs(w[head, 0] - w[head, 3]).max() > 1e-3


@pytest.mark.parametrize('backend_name', common.BACKENDS)
def test_ac03_without_rotation_the_weights_of_the_same_vector_everywhere_are_uniform(backend_name):
    """AC-03 (control): with rotary = False the same input gives equal weights 1/6 everywhere, so the dependence on the distance above is
    due to the rotation."""
    common.setup(backend_name, 'manual', 'float64')
    layer = common.make_mha(2, 8, 6, causal = False, rotary = False)
    layer.forward(common.arr(np.repeat(seq(1, 0.9, 1, 8), 6, axis = 1)), False)
    common.assert_close(layer.attention_weights, np.full((1, 2, 6, 6), 1.0 / 6.0), 1e-12, 'uniform weights')


@pytest.mark.parametrize('backend_name', common.BACKENDS)
@pytest.mark.parametrize('perm', [[3, 2, 1, 0], [1, 0, 2, 3], [2, 3, 0, 1]], ids = ['reverse', 'swap-first-two', 'rotate-halves'])
def test_ac03_permuting_the_positions_changes_the_rotary_output_other_than_by_the_permutation(backend_name, perm):
    """AC-03: for a non-causal layer without rotation the output of the input with its positions permuted is the permuted output (within
    1e-10), with rotary = True it is not: the difference from the permuted output exceeds 1e-3."""
    common.setup(backend_name, 'manual', 'float64')
    x = seq(T)
    plain, rot = common.make_mha(2, 8, T, rotary = False), common.make_mha(2, 8, T, rotary = True)
    for layer, equivariant in ((plain, True), (rot, False)):
        out  = common.to_np(layer.forward(common.arr(x), False))
        pout = common.to_np(layer.forward(common.arr(x[:, perm]), False))
        gap  = np.abs(pout - out[:, perm]).max()
        if equivariant:
            assert gap < 1e-10, gap
        else:
            assert gap > 1e-3, gap
