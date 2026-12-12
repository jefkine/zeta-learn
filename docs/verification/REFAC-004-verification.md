# Independent verification: REFAC-004

| Field | Value |
|---|---|
| Verifier | independent-verifier (fresh context) |
| Date | 2026-12-12 |
| Git SHA / dirty | a045fdc / dirty (working tree) |
| Diff base | a045fdc |
| Inputs used | verifier-brief.md, spec, codebase. Not the implementer report. |

## 2. Lock and test audit
- Lock check: `[REFAC-004] lock OK (35 files)`.
- Skips/xfail in the acceptance log: 0 matches.
- Not audited line by line: the 1284 acceptance tests were not each read against the spec. The audit covered the runner results and a read of the diff.

## 3. Execution evidence
| Suite | Status | Counts as printed | Evidence |
|---|---|---|---|
| acceptance (incl. slow, AC-27) | PASSED | 1284 passed | .work/REFAC-004/evidence/20261212T134931Z-verifier-acceptance.log |
| unit | PASSED | 310 passed | .work/REFAC-004/evidence/20261212T135055Z-verifier-unit.log |
| regression | PASSED | 310 passed | .work/REFAC-004/evidence/20261212T135056Z-verifier-regression.log |
| integration | NOT_EXECUTED | no tests | .work/REFAC-004/evidence/20261212T135056Z-verifier-integration.log |
| tests/test_conv_pool.py (direct run) | PASSED | 32 passed | not captured by a script |
| verification (own gap tests) | PASSED | 12 passed | .work/REFAC-004/evidence/20261212T135318Z-verifier-verification.log |

## 4. Criteria
AC-01 to AC-29: all VERIFIED as tested. They are covered by the passing locked acceptance suite, which includes the slow subprocess tests (AC-12, AC-13, AC-25, AC-27) and the carried suites (AC-26). AC-28 was also run directly: 32 passed and version 2.0.0 (read from `ztlearn/__version__.py`; the package has no top-level `__version__` attribute, which is as before).

My own gap tests (`tests/verification/REFAC-004/test_gaps.py`) cover:
- seeds of `np.int64` and 0, and `seed(None)` differing from `seed(0)`;
- float32 dropout-mask values and keep rate;
- `normal` and `uniform` statistics;
- all 7 non-Nesterov optimizers over 6 steps with two parameters, against the a045fdc update rules in float64 (rtol 1e-10);
- decay `.value(epoch)` against the closed forms, with no accumulation across calls;
- unshuffled `minibatches`.

V-01: CARRIED.md lists the changes with their substitution numbers. Spot-checked, plausible. Not diffed byte for byte.
V-02: VERIFIED by reading. `dropout_mask` draws `random(shape, dtype=float32)`, compares, then `astype(float32)` and divides in place. No float64 array is made.
V-03: VERIFIED by reading. The `Sigmoid({})` inside `SoftPlus` was replaced. The recurrent layers cache their activation objects and the optimizer caches its decay object. A grep of `ztlearn` found no other per-call construction.
V-04: the unit-test diffs are fixtures (S2), `B.seed` (S1), and rewrites of tests that asserted numpy-global-stream equality. The last group is not literally listed in S1 to S12, but those tests cannot hold under FR-04. Expected values were not otherwise loosened. See F-02.
V-05: not mine. UNVERIFIED here, orchestrator measurement. No speed evidence was reviewed.

## 5. Findings
| ID | Severity | AC | Observation |
|---|---|---|---|
| F-01 | LOW | n/a | Nesterov is the only optimizer my gap tests did not compare against the old rule. The acceptance AC-16 float32/float64 comparison covers it. |
| F-02 | LOW | V-04 | Existing unit tests asserting numpy-global-stream equality were rewritten to assert backend-generator repeatability and an unchanged numpy global state. This is reasonable under FR-04, but is broader than the literal S1/S2/S5/S7 list and needs human acknowledgement. |
| F-03 | LOW | n/a | Unshuffled `minibatches` yields views of the caller's arrays (previously it was fancy-index copies). A caller that mutates a batch in place would mutate the dataset. The spec does not forbid this. |
| F-04 | LOW | n/a | `scripts/verify-feature.sh` reports RESULT: INCOMPLETE because `tests/integration` is empty. This is a repo state, not a defect. |

No CRITICAL, HIGH or MEDIUM findings.

## 6. Application-level checks
AC-27 (`digits_cnn.py` at least 97%) ran inside the acceptance suite and passed. I did not separately read its printed accuracy.

## 7. Limitations
- V-05 speed was not verified.
- Integration is NOT_EXECUTED (empty).
- The `Embedding` and other examples were not run.
- Acceptance tests were not individually audited for vacuity beyond the lack of skips and a diff read.

## 8. Verdict
**CONDITIONAL PASS.** All MANDATORY acceptance criteria pass under the scripted runners. No CRITICAL or HIGH findings were found. The conditions are the LOW findings (F-02 especially) and V-05, which the orchestrator must still complete and report with its evidence file.
