# Independent verification: FEAT-002

| Field | Value |
|---|---|
| Verifier | independent-verifier (fresh context) |
| Date | 2026-12-14 |
| Git SHA / dirty | cf4503e / dirty (uncommitted working tree) |
| Diff base | cf4503e (the brief names 1682a61; the task statement says cf4503e, which is the spec's base, and was used) |
| Inputs used | verifier-brief.md, spec, locked acceptance tests, codebase. **Not** the implementer report. |

## 1. Independently derived expectations
From the spec before reading the diff: seven functions in both `__all__` lists (119 names); float rule for sin/cos/erf (bool and int to float64, Python number to Python float); `tril` rejects fewer than 2 dimensions; `cumsum` bool and narrow ints to int64; `take_along_axis` broadcast, negative indices, IndexError and ValueError cases, TypeError without axis; `argsort` stable in both directions (ties keep the lower index when descending), int64; tape rules and `argsort` in INFO; torch autograd equal to the tape. Planned gap cases: descending ties against a Python sort for all dtypes and axes, int64 extremes, uint8, broadcast in x and in indices through the tape, negative indices through the tape, `cumsum` gradient on every axis and axis None, `tril` gradient on batches and non-square shapes for every k, error types on both backends, inputs not modified, lists as input, float32 erf accuracy, torch autograd against the tape on a broadcast `take_along_axis`.

## 2. Acceptance-lock and test-audit results
- Lock check (`scripts/check-acceptance-lock.sh`): REFAC-004 (35 files), REFAC-005 (6), REFAC-006 (10), REFAC-007 (10), REFAC-008 (13), REFAC-009 (8), REFAC-010 (15), FEAT-001 (18), FEAT-002 (18): every one printed `lock OK`.
- Test audit: `grep` for `skip|xfail` in `tests/unit` finds nothing. In `tests/acceptance/FEAT-002` the only hits are `pytest.importorskip('torch')` (torch is installed, so not skipped; run printed no skipped count) and a word list in `test_suites.py`. Every AC has a dedicated test file (names, elementwise, tril/cumsum, take_along_axis/argsort, agree, tape, torch autograd, compose, static docs, changed tests, suites). No vacuous assertions seen in the files I read (`test_changed_tests.py` in detail; the others by name and by the suite passing together with my independent tests).
- Eval and formal criteria: none in this task.

## 3. Execution evidence
| Suite | Status | Exit | Counts as printed | Evidence log |
|---|---|---|---|---|
| acceptance (`tests/acceptance/FEAT-002`, including its 6 slow tests) | PASSED | 0 | `3331 passed in 2333.91s (0:38:53)` | .work/FEAT-002/evidence/20261214T025739Z-verifier-acceptance.log |
| unit | PASSED | 0 | `436 passed in 2.59s` | .work/FEAT-002/evidence/20261214T033639Z-verifier-unit.log |
| integration | PASSED | 0 | `29 passed in 1.33s` | .work/FEAT-002/evidence/20261214T033643Z-verifier-integration.log |
| regression | PASSED | 0 | `450 passed, 4 warnings in 8.17s` | .work/FEAT-002/evidence/20261214T033645Z-verifier-regression.log |
| my gap tests (`tests/verification/FEAT-002`) | PASSED | 0 | `25 passed in 1.28s` | .work/FEAT-002/evidence/20261214T025838Z-verifier-verification.log |
| acceptance locks | PASSED | 0 | `lock OK` x9 | docs/specifications/*.lock (checked live) |

Buckets: executed and passed as above; failed 0; skipped 0 reported; not executed: none; not verified: see section 7. My first gap-test run (log 20261214T025828Z-verifier-verification.log) printed `2 failed, 23 passed`; the two failures were a bug in my own test (negating a bool), fixed in the test, not in the library. The unit, integration and regression runs above are the ones inside `verify-feature.sh`; I did not run the four-configuration unit/regression matrix separately (AC-15 does, inside the acceptance run).

## 4. Acceptance criteria
| ID | Method | Expected | Observed | Evidence | Status |
|---|---|---|---|---|---|
| AC-01 | tested | names, 119 per list, signatures | acceptance test_names passed | acceptance log | VERIFIED |
| AC-02 | tested | sin/cos accuracy, float rule | passed; also my float32/int/bool dtype checks | acceptance, verification logs | VERIFIED |
| AC-03 | tested | erf vs decimal, odd, inf, monotone | passed; my float32 accuracy (1e-6) on both backends | same | VERIFIED |
| AC-04 | tested | tril vs loops, ValueError | passed; my list input and error types | same | VERIFIED |
| AC-05 | tested | cumsum vs loops, dtype rule | passed; my int8/bool to int64 | same | VERIFIED |
| AC-06 | tested | take_along_axis vs loops, errors | passed; my broadcast in x and indices, negative, error types | same | VERIFIED |
| AC-07 | tested | argsort stable both ways | passed; my Python-sort reference on 5 dtypes x 3 axes x 2 directions, int64 extremes, uint8 | same | VERIFIED |
| AC-08 | tested | backends agree | passed | acceptance log | VERIFIED |
| AC-09 | tested | tape gradients vs finite differences and closed form | passed; my extra: cumsum on every axis of a 3-D array, tril k in {-5..9} on (2,3,5), take_along_axis broadcast and negative indices, sin*erf used twice | same | VERIFIED |
| AC-10 | tested | Variables, argsort info, top-k | passed | acceptance log | VERIFIED |
| AC-11 | tested | torch autograd equals tape | passed; my broadcast take_along_axis case agrees within 1e-12 | same | VERIFIED |
| AC-12 | tested | causal log-softmax composition | passed | acceptance log | VERIFIED |
| AC-13 | tested | static and docs | passed; I also confirmed scipy is imported only in `ztlearn/backend/numpy_backend.py` and `add.at` appears only in the pre-existing `reference.py` | acceptance log, grep | VERIFIED |
| AC-14 | tested | changed locked tests | passed (perturbation checks inside) | acceptance log | VERIFIED |
| AC-15 | tested (slow) | suites in four configurations and the earlier suites | the 6 slow tests are part of the 3331 passed | acceptance log | VERIFIED |
| V-01 | orchestrator measurement, I recomputed from the raw files only | best min new / best min base <= 1.05 | cnn_8x8 0.9973, cnn_28x28 1.0046, rnn 1.0198, gru 1.0128, lstm 1.0303 (5 rounds each). I did not re-measure. | .work/FEAT-002/evidence/v01/*.json | VERIFIED (on the orchestrator's data) |
| V-02 | reading | changes confined to section 6 | see below | `git diff cf4503e --stat` | VERIFIED with notes |

V-02 detail. Files changed at cf4503e..working tree: `docs/source/backend.rst`, `ztlearn/autodiff/rules.py`, `ztlearn/backend/numpy_backend.py`, `ztlearn/backend/torch_backend.py` (all listed in section 6); the three section 7 tests (`REFAC-008/test_functions.py`: only additions of cases for the seven functions, no existing case line altered; `REFAC-010` and `FEAT-001` `test_static_docs.py`: only the stored-list comparison relaxed to "current list with new names removed equals stored list"); three `.lock` files (the re-locks section 7 names); new unit and integration tests. Outside the lists: `tests/unit/NUMPY_ONLY.md` (one row added). This is justified: locked REFAC-009 `test_ac05` requires every unit file with a `numpy_only` test to be named in that file, and the new unit test uses it. `ztlearn/autodiff/dispatch.py` and `CLAUDE.md` unchanged. No library file outside the backend and `rules.py` uses the new functions.

## 5. Findings
| ID | Severity | AC | Expected | Observed | Reproduction |
|---|---|---|---|---|---|
| F-01 | LOW | n/a | Spec section 3 says each `__all__` has 119 names and CLAUDE.md/docs may state counts of 112 | Not a defect I could demonstrate: CLAUDE.md does not state a count; no stale statement found. Recorded only as a check made. | grep |
| F-02 | LOW | AC-06 (not specified) | Mismatched non-axis sizes in `take_along_axis` raise on both backends; the exception type is not specified | Not tested by me beyond the spec cases; unspecified behaviour | n/a |

No CRITICAL, HIGH or MEDIUM findings. F-01 and F-02 are informational (no defect observed).

## 6. Application-level checks
Library only, no application or UI. I exercised the real functions on both backends and in `auto` mode through `tests/verification/FEAT-002/test_gaps.py` and checked values and gradients against independent references (Python sorts, numpy finite differences, closed forms, `math.erf`).

## 7. Limitations
- V-01 not re-measured; judged on the orchestrator's raw files. Speed ratios at 1.02 to 1.03 for rnn/lstm are inside the limit but not by a wide margin; those benchmarks are noisy.
- The unit and regression suites in the four configurations were exercised only through the slow tests inside the FEAT-002 acceptance run, not run separately by me.
- `.github/` ignored as instructed. Behaviour with NaN, float or bool indices, 0-d `cumsum`/`argsort` is unspecified and not tested.

## 8. Verdict
**PASS.** The nine locks are intact; the full FEAT-002 acceptance run (3331 tests, including the slow earlier-suite re-runs), unit, integration, regression and my 25 independent gap tests all passed; V-01 ratios computed from the raw files are all at or under 1.05; V-02 changes are confined to the permitted files plus one justified documentation row required by a locked test.
