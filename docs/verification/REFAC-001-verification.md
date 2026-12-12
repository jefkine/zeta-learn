# Verification report: REFAC-001

Verdict: CONDITIONAL PASS

Evidence (EVIDENCE_TAG=verifier), under .work/REFAC-001/evidence/: 20261212T081428Z-verifier-acceptance.log (PASSED), ...-verification.log (PASSED), ...-unit.log (41 passed, 46 xfailed), ...-regression.log (PASSED). The integration suite is NOT_EXECUTED (none exists for this task). Acceptance lock: OK (7 files).

| Criterion | Result |
|---|---|
| AC-01 to AC-18 | Verified: the locked acceptance suite passes. Sabotage plugins (AC-09 to AC-12) make the target tests FAIL. |
| AC-19, AC-20 | OPTIONAL. Unit suite ran in about 0.5 s. A manual 28x28 benchmark exited 0. |
| V-01 | Verified. All 8 literals have derivations. The verifier test tests/verification/REFAC-001/test_gaps.py recomputes them from the published rules and they match. |
| V-02 | Verified. Parameter IDs cover every array the layers train, including GRU and LSTM W_final, b_final, W_states and b_states, and RNN W_recur. |
| V-03 | Verified. `pytest --runxfail` makes all 46 xfail tests fail (46 failed, 41 passed). Sampled reasons (RMSprop cache formula, KLDivergence derivative, Embedding gradient, Adamax) match the library code. |

Own checks: no change under ztlearn/ or tests/test_conv_pool.py (git status is clean). The unit suite gives the same result on two runs. The benchmark run from outside the repo leaves only the JSON file. The 8x8 run was 78.6 ms median and the 28x28 run was 1796 ms median (1089 ms min); these are recorded, not asserted.

Findings:
- F-01 (LOW): the 28x28 benchmark median varies a lot (1796 ms median against 1089 ms min over 2 repeats). Use more repeats when recording the baseline.
- F-02 (MEDIUM, informational, needs human acceptance): 46 xfails, including many UNLISTED library defects (linear/identity/softmax/softplus derivatives, recurrent layers, ConvLoop2D, Embedding, 4 objectives, adamax, rmsprop). These must be reported in the completion report. Phase 2 must decide whether to fix them.
- Limitation: integration suite NOT_EXECUTED (none exists).
