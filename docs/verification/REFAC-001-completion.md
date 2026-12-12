# Completion report: REFAC-001

Backend refactor phase 1: safety net. Every number below comes from an evidence log under
`.work/REFAC-001/evidence/` or from `docs/verification/REFAC-001-verification.md`.

## Implementation summary

Phase 1 of `../notes/backend-refactor-spec.md` only. It adds a test suite and a benchmark and
changes no library code.

- FR-01: finite-difference gradient checker, `tests/unit/gradcheck.py`.
- FR-02: input-gradient tests for 15 layers and 36 parameter-gradient cases, reached through
  `tests/unit/layer_adapter.py`.
- FR-03: derivative tests for the 11 registered activations and the 7 objective classes.
- FR-04: three-step tests against hand-derived values for the 8 registered optimizers.
- FR-05, FR-06: one named test per known bug; every failing test is a strict expected failure
  listed in `tests/unit/KNOWN_FAILURES.md`.
- FR-07: `benchmarks/cnn_batch.py`.
- FR-08: `setup.py` requires Python 3.9 or later.
- FR-09: nothing under `ztlearn/` changed.

Phases 2 to 6 (REFAC-002 to REFAC-006) are not started. See
`docs/architecture/backend-refactor-roadmap.md`.

## Changes made

| File / component | Change |
|---|---|
| `tests/unit/gradcheck.py`, `layer_adapter.py`, `conftest.py` | New: checker, layer adapter, helper import path |
| `tests/unit/test_layer_gradients.py`, `test_activation_gradients.py`, `test_objective_gradients.py`, `test_optimizer_steps.py`, `test_known_bugs.py` | New: 87 tests |
| `tests/unit/KNOWN_FAILURES.md` | New: the 46 expected failures with cause and location |
| `benchmarks/cnn_batch.py` | New |
| `setup.py` | `REQUIRES_PYTHON = '>=3.9'`; classifier 3.6 replaced by 3.9 |
| `ztlearn/**` | None |

New dependencies: none.

Nothing is committed. The changes are in the working tree on `master`.

## Test results

Final run, by the third independent verifier, after the remediation.

| Layer | Passed | Failed | Skipped | Not executed | Evidence |
|---|---|---|---|---|---|
| Acceptance | 86 | 0 | 0 | 0 | `20261212T081428Z-verifier-acceptance.log` |
| Unit | 41 (plus 46 xfailed) | 0 | 0 | 0 | `20261212T081439Z-verifier-unit.log` |
| Integration | | | | all: the task has no integration tests (spec section 11) | `20261212T081439Z-verifier-integration.log` |
| End-to-end | | | | not applicable; not run | none |
| Regression | 41 (plus 46 xfailed) | 0 | 0 | 0 | `20261212T081439Z-verifier-regression.log` |
| Verifier gap tests | 8 | 0 | 0 | 0 | `20261212T081438Z-verifier-verification.log` |

The regression command runs `tests/regression tests/unit tests/integration`; only `tests/unit`
holds tests, so it repeats the unit result. `scripts/verify-feature.sh REFAC-001` prints
`RESULT: INCOMPLETE` because the integration suite is not executed.

## Acceptance criteria

| ID | Method | Expected | Observed | Evidence | Status |
|---|---|---|---|---|---|
| AC-01 to AC-18 (MANDATORY) | tested | Spec section 10 | Locked acceptance suite: 86 passed | `20261212T081428Z-verifier-acceptance.log` | Met |
| AC-19 (OPTIONAL) | tested | 28×28 benchmark exits 0 | Covered by the same acceptance run (test is in the suite, marked `slow`) | same | Met |
| AC-20 (OPTIONAL) | tested | Unit suite under 120 s | 0.55 s | `20261212T081439Z-verifier-unit.log` | Met |
| V-01 (MANDATORY) | verifier reading plus own test | Hand-derived optimizer literals | Recomputed independently for all 8; they match (8 passed) | verification report | Met |
| V-02 (MANDATORY) | verifier reading | A case per parameter array | All arrays covered | verification report | Met |
| V-03 (MANDATORY) | verifier reading plus `--runxfail` | Each xfail is a real library defect | All 46 fail when the marker is ignored; sampled reasons match the code. Not every reason was read against the code. | verification report | Met, with that limit |

## Independent verification

- Did independent verification occur? Yes, three fresh-context passes. Only the first and
  third count.
- Verdict: **CONDITIONAL PASS** (third pass, `docs/verification/REFAC-001-verification.md`).
  The condition is human acceptance of the unlisted defects below.
- Pass 1: CONDITIONAL PASS. Finding: the benchmark printed divide-by-zero warnings.
  Root cause (orchestrator): the benchmark called `train_on_batch` with the default
  `batch_num = 0`, so Adam's bias correction divided by zero and the weights became NaN.
  Remediated in `benchmarks/cnn_batch.py`: batch numbers count from 1, as `Trainer.fit` does.
  No warning is suppressed. Confirmed by a run with `-W error::RuntimeWarning`.
- Pass 2: **discarded.** It re-ran the suites, but copied its findings from the pass 1 report
  that was in its writable folder, including the already-fixed benchmark warning. It also
  overwrote the saved copy of the pass 1 report, whose original text is lost. Both files are
  kept in `.work/REFAC-001/history/`.
- Pass 3: run with the earlier reports out of view. It ran the benchmark itself and found no
  warning issue.
- Passes 1 and 2 stated "39 UNLISTED" expected failures. The unit log shows 32 `UNLISTED` and
  14 `KNOWN-BUG`.
- Remediation cycles used: 1 / 3.
- Security review: not required (medium risk).

## Benchmark

Recorded, not asserted. The machine was not idle during these runs (load average 6.75 at
08:15 UTC, while agents were running), so none of these is a clean measurement.

| Run | Model | Median | Minimum | Baseline in source spec | Evidence |
|---|---|---|---|---|---|
| 5 repeats | CNN 8×8 | 78.7 ms | 67.6 ms | 60 ms | `benchmark-cnn-batch.json` |
| 5 repeats | CNN 28×28 | 1,109.1 ms | 918.2 ms | 915 to 1,040 ms | `benchmark-cnn-batch.json` |
| 10 repeats | CNN 8×8 | 203.4 ms | 161.0 ms | 60 ms | `benchmark-cnn-batch-r10.json` |
| 10 repeats | CNN 28×28 | 1,019.6 ms | 934.9 ms | 915 to 1,040 ms | `benchmark-cnn-batch-r10.json` |

The 8×8 figure ranged from 78.7 ms to 203.4 ms between two runs with no code change. The
baseline has **not** been reproduced at 8×8. It needs a run on an idle machine before phase 2
uses it as a reference.

## Defects found

All eight known bugs reproduced, including the five marked "Read" in the source spec. They
account for 14 expected failures.

32 further expected failures come from defects outside the known-bug table. Locations and
observed values are in `tests/unit/KNOWN_FAILURES.md`.

| Area | Failing tests | Defect as recorded by the tests |
|---|---|---|
| `LSTM` | 9 | Gates are fed a hidden state that is always zero; gate derivatives applied to activated values |
| `GRU` | 7 | Same pattern as `LSTM` |
| `RNN` | 1 | Input gradient drops the recurrent path |
| `ConvLoop2D` | 3 | Forward pass raises on numpy 2.5, so its gradients are never reached |
| `LayerNormalization1D` | 1 | Input gradient uses batch-axis formulas |
| `Embedding` | 1 | Weight gradient has shape `(batch, input_dim)` instead of `(input_dim, output_dim)` |
| Activations | 4 | `linear`, `identity`, `softmax`, `softplus` derivatives |
| Objectives | 4 | `BinaryCrossEntropy`, `HingeLoss`, `HuberLoss`, `KLDivergence` derivatives do not match their losses |
| Optimizers | 2 | `rmsprop` cache formula; `adamax` never stores its moment estimates |

## Manual verification for the human

```bash
scripts/verify-feature.sh REFAC-001
.venv/bin/python -m pytest tests/unit -q -rx          # 41 passed, 46 xfailed
.venv/bin/python -m pytest tests/unit -q --runxfail   # 46 failed, 41 passed: the defects
.venv/bin/python benchmarks/cnn_batch.py --repeats 10 --warmup 2   # on an idle machine
```

Expected output of the first command: every suite PASSED except integration NOT_EXECUTED, and
`RESULT: INCOMPLETE` for that reason.

## Outstanding risks and limitations

- Untested functionality: `ConvLoop2D` gradient maths (forward crashes first);
  `ConvToeplitzMat` (no backward pass); `Embedding` input gradient (integer input); the
  classical estimators in `ztlearn/ml`, which phase 1 of the source spec does not cover.
- Test conventions that phase 2 may change on purpose: objective tests assert "derivative
  equals batch size times the gradient of the reported mean loss". `HingeLoss` and
  `BinaryCrossEntropy` fail that, and the implementer judged them defects, not conventions.
  Optimizer tests use batch size 2 and pin the current "gradient is a batch sum" behaviour.
- Environmental limitations: benchmark numbers taken on a loaded machine.
- Known defects: the 46 expected failures above. None is fixed; phase 1 may not change the
  library.
- Assumptions: spec section 15.
- Proof assumptions: none. No criterion is formal. Evals: none.
- Technical debt: none added.
- Human approvals still required: acceptance of the `UNLISTED` handling at this scale (the
  locked spec anticipated two candidates), and a decision on which of the 32 unlisted failures
  phase 2 fixes.

## Definition of Done

- [x] Agreed requirements are implemented
- [x] Acceptance lock intact; every MANDATORY criterion VERIFIED with evidence
- [x] Relevant suites executed and passed (integration NOT_EXECUTED: the task has none)
- [x] Regression suite passed
- [ ] Independent verification verdict PASS (or CONDITIONAL PASS with human sign-off): CONDITIONAL PASS, sign-off pending
- [x] No open CRITICAL or HIGH findings
- [x] Limitations disclosed above
- [x] Docs updated where behaviour changed (no behaviour changed)
- [x] Required human approvals obtained (Gate B not required)

## Final status

**VERIFIED, AWAITING HUMAN ACCEPTANCE**
