# Verification report: REFAC-006

Verdict: CONDITIONAL PASS (V-04 speed measurement is orchestrator-owned and was not seen by the verifier)

| Item | Result | Evidence |
|---|---|---|
| Acceptance lock | OK (10 files) | scripts/check-acceptance-lock.sh |
| Acceptance AC-01..AC-27 (incl. slow) | 569 passed | .work/REFAC-006/evidence/20261212T153512Z-verifier-acceptance.log |
| Unit | 345 passed | .work/REFAC-006/evidence/20261212T154116Z-verifier-unit.log |
| Regression | 359 passed | .work/REFAC-006/evidence/20261212T154117Z-verifier-regression.log |
| Integration | NOT_EXECUTED (no tests) | verifier-integration.log |
| Verifier gap tests | 8 passed | .work/REFAC-006/evidence/20261212T155041Z-verifier-verification.log |
| V-03 REFAC-004 under ZTLEARN_DIFF=auto | 1284 passed, 0 failures | run directly (not through scripts/, so no evidence log) |
| V-01 | Met: one RULES/INFO/INPLACE registry in ztlearn/autodiff/rules.py; none in layers/activations/objectives | read |
| V-02 | Met: no tracked test under tests/unit or acceptance/REFAC-004/005 modified (git status). Forward changes: BatchNormalization (B.detach on running stats), objectives (axis over all non-batch axes, 2-D unchanged), Layer.backward no longer abstract | git diff |
| V-05 | Met: no batch-norm function in backend or rules; layer traces ops | grep |
| V-04 | NOT VERIFIED by me | orchestrator |

Gap tests (tests/verification/REFAC-006/test_gaps.py): max tie subgradient, where with plain condition, broadcast and reuse sums, float32 gradient dtype, NotImplementedError for round, nested record, no-history backward, manual-mode identity.

Findings
- LOW-1: `numpy_backend.__all__` gained `index_add` and `detach`. This is additive, but it is a public-surface change. The spec did not list it, though "no public name changes" still holds.
- LOW-2: Layers (BatchNormalization) call `B.detach`. It is mode-agnostic and does not break the "layers do not know the mode" rule, but it does show layers are aware of tracing.
- LOW-3: The integration suite is empty, so the aggregate verify-feature result is INCOMPLETE. There are no integration tests to run.
- Note: manual-mode loss values for 3-D predictions changed (spec-approved amendment).
