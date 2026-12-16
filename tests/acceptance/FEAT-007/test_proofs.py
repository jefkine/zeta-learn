"""Formal acceptance tests for FEAT-007 (AC-08 and AC-09): the two decisions of generate, proved for every input.

Written from the spec (sections 4 and 10), before the code. The wrong implementations are in mutants/<function>__<idea>.py. A proof
covers the two functions of ztlearn/dl/models/decisions.py and nothing around them; AC-10 (test_decisions.py) tests that generate
uses them.
"""
import pytest
from proofgen import Lemma, Spec, cases  # noqa: F401

MODULE = "ztlearn/dl/models/decisions.py"
SPEC = "docs/specifications/FEAT-007.md"

CONTRACTS = {
    "context_start": Spec(
        requires=["length >= 1", "max_length >= 1"],
        ensures={
            "AC-08 a context that fits the window starts at 0": "implies(length <= max_length, result == 0)",
            "AC-08 a longer context starts length - max_length from the end": "implies(length > max_length, result == length - max_length)",
            "AC-08 the start is inside the tokens": "0 <= result < length",
            "AC-08 the context never exceeds the window": "length - result <= max_length",
        }),
    "top_k_count": Spec(
        requires=["vocab_size >= 1", "implies(has_top_k, top_k >= 1)"],
        ensures={
            "AC-09 without top-k every candidate is kept": "implies(not has_top_k, result == vocab_size)",
            "AC-09 top-k within the vocabulary keeps top_k": "implies(has_top_k and top_k <= vocab_size, result == top_k)",
            "AC-09 top-k beyond the vocabulary keeps the vocabulary": "implies(has_top_k and top_k > vocab_size, result == vocab_size)",
            "AC-09 at least one and at most the vocabulary": "1 <= result <= vocab_size",
        }),
}

LEMMAS = {}


@pytest.mark.parametrize("case", cases(MODULE, CONTRACTS, here=__file__, lemmas=LEMMAS, spec=SPEC), ids=str)
def test_formal(case):
    case.check()
