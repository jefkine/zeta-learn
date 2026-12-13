"""Eval definitions for <TASK>. Copy to tests/acceptance/<TASK>/evals/evals.py.

Written from the spec, before the code or prompt exists, and locked at Gate A together
with the case files beside it:

    <cases>.dev.jsonl       cases the implementer may read and run
    <cases>.holdout.jsonl   cases the implementer may not read; these decide the verdict

One case per line:  {"id": "q-01", "input": ..., "expected": ..., "category": "optional"}

This file is not named test_*.py on purpose: evals call a model, so they are run by
scripts/test-evals.sh, never collected by pytest.
"""
from evalkit import Eval, fields_equal  # also: exact, set_equal, numeric_close, contains, matches

EVALS = {
    # The name starts with the criterion ID, as in the spec's acceptance-criteria table.
    # "AC-07 intent is parsed correctly": Eval(
    #     task="src.parsing:parse_intent",     # called as parse_intent(case["input"]) -> output
    #     grader=fields_equal("type", "year_from", "year_to", sets=["genres"]),
    #     cases="intents",                     # intents.dev.jsonl / intents.holdout.jsonl
    #     threshold=0.90,
    #     rule="point",                        # or "lower_bound" (95% Wilson lower bound)
    #     min_cases=40,                        # fewer held-out cases gives NOT_EXECUTED
    #     floors={"unsupported": 0.80},        # optional per-category minimum
    #     model="ollama llama3.2, temperature 0",
    # ),
}
