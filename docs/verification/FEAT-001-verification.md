# Verification report: FEAT-001

Verdict: **PASS**

Lock: `scripts/check-acceptance-lock.sh FEAT-001` gave "lock OK (18 files)".

## Suites (run through `TASK=FEAT-001 EVIDENCE_TAG=verifier scripts/verify-feature.sh FEAT-001` and `scripts/test-verification.sh`)

| Suite | Result as printed | Log |
|---|---|---|
| acceptance (`tests/acceptance/FEAT-001`, includes slow AC-16 subprocess runs of REFAC-010 and earlier) | 185 passed in 1045.43s | `.work/FEAT-001/evidence/20261213T133659Z-verifier-acceptance.log` |
| verification (own gap tests) | 10 passed | `.work/FEAT-001/evidence/20261213T135425Z-verifier-verification.log` |
| unit | 415 passed | `.work/FEAT-001/evidence/20261213T135426Z-verifier-unit.log` |
| integration | 23 passed (torch installed, none skipped) | `.work/FEAT-001/evidence/20261213T135428Z-verifier-integration.log` |
| regression | 429 passed, 4 warnings | `.work/FEAT-001/evidence/20261213T135430Z-verifier-regression.log` |

## Criteria

| ID | Status | Evidence |
|---|---|---|
| AC-01 to AC-16 | verified (tested) | acceptance log above; AC-16 slow tests ran inside it |
| V-01 | verified from the orchestrator's raw JSON files (not re-measured) | best min over 5 alternating runs, new/base: cnn_8x8 1.020, cnn_28x28 1.007, rnn 0.898, gru 0.987, lstm 0.964; all <= 1.05 |
| V-02 | verified | `git diff --stat 1682a61` shows only section 6 files plus the two re-locked test files and their locks. The REFAC-004 and REFAC-006 diffs add only the `Stack` and `Residual` entries (and the import in a6common.py), as section 15 corrections 1 and 3 say. Only the lock hashes and timestamps changed in the two lock files. |
| V-03 | verified (optional) | `containers.py`: class docstrings carry the equations and the He et al. 2015 reference with arXiv 1512.03385 |

## Own gap tests (`tests/verification/FEAT-001/test_gaps.py`)

- Three-deep nesting gives unique names; save and load with optimizer state reproduces predictions.
- A frozen model with a nested `BatchNormalization` changes no parameter and no running statistic.
- One instance used in two containers is rejected, and the model is left unchanged.
- Two prefixed sub-models have unique parameter names.
- Training with nested `Dropout` lowers the loss.
- A `Residual` shape mismatch names the layer and both shapes, and registers nothing.
- Invalid and duplicate sublayer names raise `ValueError`, and the model is left unchanged.

## Findings

No CRITICAL, HIGH or MEDIUM findings.

- LOW: V-01 rests on the orchestrator's files. I checked their arithmetic but did not re-run the benchmarks, so I cannot vouch for how the files were produced.
- LOW: the three long examples are out of scope by the spec and were not run. The `examples/sequences` scripts are covered only through the acceptance AC-16 test.

## Not executed

- Re-measurement of V-01.
- The torch `auto` configurations of the unit and regression suites beyond what the acceptance AC-16 tests run.
- The three long examples.
