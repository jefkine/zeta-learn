# Independent verification: REFAC-008

| Field | Value |
|---|---|
| Verifier | independent-verifier (fresh context) |
| Date | 2026-12-13 |
| Git SHA / dirty | 811297e / dirty (uncommitted working tree) |
| Diff base | 811297e |
| Inputs used | verifier-brief.md, spec, codebase. **Not** the implementer report. |

## 1. Independently derived expectations
Derived from the spec: torch backend selectable by env var or `set_backend`, with `ImportError` naming torch when missing; same `__all__`; values equal numpy within tolerance; own seeded generator; own engine in auto mode with no tape; weight files portable; numpy unchanged; benchmark flag; docs and extra.
Planned gap tests: no argument writes (V-03), no thread-count or global-seed change, a float64 numpy input into a float32 torch model, back-and-forth backend switching, tape unavailable on torch but working on numpy, frozen layers in auto mode, and a fresh-process check that torch is not imported.

## 2. Acceptance-lock and test-audit results
- Lock check: `[REFAC-008] lock OK (13 files)`, run twice, including by verify-feature.
- Criteria with no real assertion: none found in a sampling read. I did not read all of the 4,989 parametrised cases.
- Skips: 161 skipped in the acceptance run. The spec records 159 designed list-variant skips. The other 2 are `pytest.skip('outside the domain')` in `test_functions.py`. No xfail.
- Eval and formal criteria: none (spec section 15).

## 3. Execution evidence
| Suite | Status | Exit | Counts as printed | Evidence log |
|---|---|---|---|---|
| acceptance-lock | PASSED | 0 | lock OK | docs/specifications/REFAC-008.lock |
| acceptance (REFAC-008, including slow examples) | PASSED | 0 | 4989 passed, 161 skipped, 1193.76 s | .work/REFAC-008/evidence/20261213T053340Z-verifier-acceptance.log |
| verification (my gap tests) | PASSED | 0 | 8 passed | .work/REFAC-008/evidence/20261213T054336Z-verifier-verification.log |
| unit (numpy) | PASSED | 0 | 354 passed | .work/REFAC-008/evidence/20261213T055337Z-verifier-unit.log |
| integration | PASSED | 0 | 21 passed | .work/REFAC-008/evidence/20261213T055340Z-verifier-integration.log |
| regression (regression + unit + integration) | PASSED | 0 | 389 passed | .work/REFAC-008/evidence/20261213T055342Z-verifier-regression.log |
| V-01: `tests/unit` and `tests/regression` with `ZTLEARN_BACKEND=torch`, manual | run by hand, not through the scripts | 1 | 191 failed, 177 passed | no evidence-script log; terminal output only |
| V-01: same, `ZTLEARN_DIFF=auto` | run by hand, not through the scripts | 1 | 191 failed, 177 passed | no evidence-script log; terminal output only |
| Benchmark (4 combinations plus `--backend nope`) | run by hand | 0, 0, 0, 0, and 2 for nope | JSON `backend` field was correct in every file | terminal output only |

Note: the slow examples (AC-20 and AC-21) were part of the acceptance run and passed, including the 46-minute-class `seq_*` scripts on torch with `auto`.

## 4. Acceptance criteria
| ID | Method | Observed | Status |
|---|---|---|---|
| AC-01 to AC-19 | tested (acceptance suite) | all passed; AC-04 and AC-05 are parametrised, with 161 skips as above | VERIFIED |
| AC-20 | tested (slow, subprocesses) | passed in the acceptance run; the unit and regression suites also passed on numpy | VERIFIED |
| AC-21 | tested (slow) | passed in the acceptance run | VERIFIED |
| AC-22 | tested; also checked by hand | all four backend and mode combinations exit 0 with the right `backend` field; `nope` exits 2; `setup.py` extra present | VERIFIED |
| AC-23 | tested | `docs/source/backend.rst` has 9 `torch` mentions; the acceptance test passed | VERIFIED |
| V-01 | verifier run | 191 failures in each mode. Of the ones I classified, 63 are test-side: `layer_adapter.py` assigns numpy arrays into a torch tensor. About 30 more are numpy-by-construction: `np.sum` on a tensor, `numpy.ndarray @ Tensor`, and dtype asserts against `np.float32`. 13 are the tape tests, which now correctly raise "tape not used". I did not triage all 191 individually. I found no library defect in the sample, but this is not a full classification. | PARTIAL: counts reported, classification by sampling |
| V-02 | reading | Changes outside the backend and `differentiation`: `autodiff/tape.py` (guard), `sequential.py` (`B.size` in summary), `data_utils.py` (`B.asarray` in four normalisers), `plot_utils.py` (`to_numpy`). These are all portability fixes or required by the spec. No existing test file was changed (`git diff` over `tests/unit` and `tests/regression` is empty). The change list is not recorded in a report that I could check. | VERIFIED |
| V-03 | reading and my tests | No `set_num_threads` or `torch.manual_seed` call exists; the only `manual_seed` is on the backend's own generator. `test_no_function_writes_into_its_arguments` and `test_thread_count_and_global_seed_untouched` passed. | VERIFIED |
| V-04 | orchestrator measurement | I did not measure speed and found no evidence file for it. | UNVERIFIED (not mine) |

## 5. Findings
| ID | Severity | AC | Expected | Observed | Reproduction |
|---|---|---|---|---|---|
| F-01 | LOW | V-01 | Every failure classified | 191 unit and regression failures on torch (same count in both modes); I classified only a sample, all test-side | `ZTLEARN_BACKEND=torch .venv/bin/python -m pytest tests/unit tests/regression -q` |
| F-02 | LOW | AC-04 | The 2 "outside the domain" skips are fine; the 159 are designed | Skip count is 161, spec says 159 | acceptance log above |
| F-03 | LOW | 4.4 | `autodiff.record()` raises `RuntimeError` | It does, but only when the context manager is entered (a generator-based context manager); `gradient(fn)` raises at call. Acceptance covers it. | `tests/verification/REFAC-008/test_gaps.py::test_tape_unavailable_on_torch_but_works_on_numpy` |

No CRITICAL, HIGH or MEDIUM findings.

## 6. Application-level checks
- The benchmark ran on both backends and in both modes under `-W error::RuntimeWarning`, with the correct JSON `backend` field.
- A fresh process on numpy does not import torch (my test).
- Frozen layers stayed unchanged and trainable ones changed in torch `auto` mode, with a float64 numpy input into a float32 model (my tests).

## 7. Limitations
- Speed (V-04) was not measured by me.
- V-01 triage was by sampling, and the V-01 runs were not captured through `scripts/`.
- GPU is out of scope.
- A torch-blocker import test (AC-02) was only checked through the acceptance suite.

## 8. Verdict
**CONDITIONAL PASS.** The acceptance lock holds. The whole REFAC-008 acceptance suite passed (4,989 passed, 161 skipped, including the slow examples). The numpy unit, integration and regression suites passed, and my 8 gap tests passed. I found no CRITICAL, HIGH or MEDIUM defect. The conditions are that the human accepts V-01's sampled classification of the 191 torch-run failures, and that the orchestrator supplies the V-04 speed evidence, which I did not verify.
