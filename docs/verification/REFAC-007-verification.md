# Independent verification: REFAC-007

| Field | Value |
|---|---|
| Verifier | independent-verifier (fresh context) |
| Date | 2026-12-12 |
| Git SHA / dirty | 23a88c2 / dirty |
| Diff base | 23a88c2 |
| Inputs used | verifier-brief.md, spec, codebase. Not the implementer report. |

## 1. Independently derived expectations
Planned from the spec before reading the diff:
- `get_engine` follows the mode on each call.
- `ManualEngine` matches the layers' hand-written backward bit for bit.
- `TapeEngine` matches `ManualEngine` within tolerance, and `release` leaves no `Variable` behind.
- Failure paths: an exception in the forward pass, in the engine, or in the optimizer step. In each case `release` is still called and the grads are cleared.
- The trainer holds no tape code.

## 2. Acceptance-lock and test-audit results
- Lock check: `[REFAC-007] lock OK (10 files)`. The REFAC-006 lock was re-locked, as section 7 of the spec allows. The only change in its `test_static.py` is the one added allowed directory, `differentiation`.
- Criteria with no real assertion: none found.
- Vacuous, skipped or xfail tests: none observed. I did not read every acceptance test line by line.
- Eval and formal criteria: none in this task.

## 3. Execution evidence
| Suite | Status | Counts as printed | Evidence log |
|---|---|---|---|
| acceptance (REFAC-007, includes slow subprocess suites) | PASSED | 95 passed in 645.73s | `.work/REFAC-007/evidence/20261212T163940Z-verifier-acceptance.log` |
| unit | PASSED | 354 passed | `.work/REFAC-007/evidence/20261212T165027Z-verifier-unit.log` |
| regression (regression, unit and integration directories) | PASSED | 368 passed | `.work/REFAC-007/evidence/20261212T165028Z-verifier-regression.log` |
| integration | NOT_EXECUTED | no test files | `.work/REFAC-007/evidence/20261212T165028Z-verifier-integration.log` |
| verification (my gap tests) | PASSED | 4 passed on the rerun | `.work/REFAC-007/evidence/20261212T165115Z-verifier-verification.log` |

The first verification run failed because of a bug in my own test, which patched the wrong method (log `20261212T165026Z`). I fixed the test and reran it. The `verify-feature.sh` summary therefore reads FAILED for that reason only.

## 4. Acceptance criteria
| ID | Method | Status |
|---|---|---|
| AC-01 to AC-11 | tested (acceptance suite, 95 passed) | VERIFIED |
| AC-12 | tested (slow subprocess tests, part of the 95) | VERIFIED |
| AC-13 | tested. I also grepped the docs: all six terms are present. | VERIFIED |
| V-01 | reading. `trainer.py` has no `Variable` or `autodiff` reference (grep returned nothing). It only calls `get_engine()`, `engine.gradients` and `engine.release(self)`. | VERIFIED |
| V-02 | `git diff --stat` shows no change under the layers, `activations.py`, `objectives.py`, `tests/unit`, `tests/regression`, `REFAC-004` or `REFAC-005`. In REFAC-006 only `test_static.py` changed, in one line, plus its lock. | VERIFIED |
| V-03 | The orchestrator's `.work/REFAC-007/evidence/benchmark-interleaved.txt` has 3 interleaved rounds. Best minimum, current against `23a88c2`: manual 28x28 500.4 against 486.0 ms (1.03); auto 28x28 562.8 against 552.8 ms (1.02); the 8x8 runs are about 1.0 or faster. All are within the 1.10 limit. Machine load was high (load average 8 to 12). I did not rerun the benchmark. | VERIFIED (measured by the orchestrator, not independently rerun) |

My own gap tests, in `tests/verification/REFAC-007/test_gaps.py`:
- A forward pass that raises under the tape leaves no live `Variable` and no traced `p.value`. The grads are cleared and the next batch trains.
- Manual and auto training agree over 4 batches in float32.
- `ManualEngine` in `auto` mode creates no `Variable`.
- `get_engine` follows a mode flip.

## 5. Findings
None at CRITICAL, HIGH or MEDIUM.

| ID | Severity | AC | Expected | Observed | Reproduction |
|---|---|---|---|---|---|
| F-01 | LOW | n/a | `TapeEngine.gradients` has the shape the spec describes. | `TapeEngine.plain_state` is a public static helper on the engine. It was a trainer helper that was allowed to move, so this is a naming nit only. | `ztlearn/differentiation/tape.py` |

## 6. Application-level checks
I trained small models through `train_on_batch` in both modes, in float32 and float64, with a dropout layer. The AC-05 and AC-10 suites check the resulting parameters bit for bit against the numbers recorded at `23a88c2`.

## 7. Limitations
- I did not rerun the speed benchmark.
- I did not exercise `ConvToeplitzMat`. It has no backward pass and is outside the scope of this task.
- The integration and e2e suites are empty.

## 8. Verdict
**PASS.** Every MANDATORY criterion is verified with evidence. Acceptance (95), unit (354) and regression (368) all pass, and the lock holds. The trainer is free of tape code. The engines satisfy the contract, including the failure paths I added tests for. I found no open CRITICAL, HIGH or MEDIUM finding.
