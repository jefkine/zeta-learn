# -*- coding: utf-8 -*-
"""REFAC-011 AC-01 (numpy) and AC-02 (numpy), and AC-03 (torch, in test_torch.py): GPT.generate and Transformer.translate return the tokens stored from
6b19be5 and leave the backend generator in the same state (the next B.uniform draw equals the stored one). Models: learned, sinusoidal and rotary
positions, experts, tied weights; use_cache on and off; top_k in None, 1, 3, the vocabulary size (7) and above it (50); temperatures 0, 0.5, 1, 2;
batches of 1 and 3 (translate: learned and sinusoidal). The weights are set by name from a numpy generator."""

import pytest

import r11common as common

STORED = common.stored('tokens_numpy_6b19be5.json')


def test_ac01_the_stored_data_is_that_of_6b19be5():
    """AC-01 (data): five GPT models of 30 calls and two Transformer models of 24 calls, each with tokens and a draw of four numbers."""
    assert sorted(STORED['gpt']) == sorted(common.GPT_MODELS) and sorted(STORED['translate']) == sorted(common.TRANSLATE_MODELS)
    for name, calls in STORED['gpt'].items():
        assert len(calls) == len(common.gpt_calls(name)) == 30, name
        assert all(len(v['draw']) == 4 for v in calls.values())
    for name, calls in STORED['translate'].items():
        assert len(calls) == len(common.translate_calls()) == 24, name


@pytest.mark.parametrize('name', sorted(common.GPT_MODELS))
def test_ac01_generate_returns_the_stored_tokens_and_the_next_draw(name):
    """AC-01: every call of the grid gives the stored tokens and leaves the generator where it was at 6b19be5."""
    got = common.run_gpt(name, 'numpy')
    assert sorted(got) == sorted(STORED['gpt'][name])
    bad = [k for k in got if got[k] != STORED['gpt'][name][k]]
    assert bad == [], bad[:5]


@pytest.mark.parametrize('name', sorted(common.TRANSLATE_MODELS))
def test_ac02_translate_returns_the_stored_tokens_and_the_next_draw(name):
    """AC-02: greedy and sampled calls (batch 1 and 3, top_k and temperature grid) give the stored tokens and the stored next draw."""
    got = common.run_translate(name, 'numpy')
    assert sorted(got) == sorted(STORED['translate'][name])
    bad = [k for k in got if got[k] != STORED['translate'][name][k]]
    assert bad == [], bad[:5]
