"""Formal acceptance tests for <TASK>. Copy to tests/acceptance/<TASK>/test_proofs.py.

Written from the spec, before the code. Adversarial implementations go in
mutants/<function>__<idea>.py beside this file (at least one per function).
"""
import pytest
from proofgen import Lemma, Spec, cases  # noqa: F401

MODULE = "src/decisions.py"                       # the module the implementer will write
SPEC = "docs/specifications/<TASK>.md"

CONTRACTS = {
    # "function_name": Spec(
    #     requires=["<what callers must guarantee>"],
    #     ensures={
    #         "AC-01 <what this clause says>": "<expression over the parameters and result>",
    #         "AC-01 <the opposite case>": "implies(<condition>, result == <value>)",
    #     }),
}

LEMMAS = {
    # "AC-02 <a fact spanning several functions>": Lemma(
    #     params=["x"], requires=["x >= 0"], claim="undo(do(x)) == x"),
}


@pytest.mark.parametrize("case", cases(MODULE, CONTRACTS, here=__file__, lemmas=LEMMAS, spec=SPEC), ids=str)
def test_formal(case):
    case.check()
