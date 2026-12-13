# Independent verification: REFAC-009

| Field | Value |
|---|---|
| Verifier | independent-verifier (fresh context) |
| Date | 2026-12-13 |
| Git SHA / dirty | e52c32d / dirty (working tree) |
| Diff base | e52c32d |
| Inputs used | verifier-brief.md, spec, codebase. Not the implementer report. |

## 1. Independently derived expectations
Four configurations (numpy/torch x manual/auto) must each give 368 PASSED; numpy_only fixture must restore backend; no library change (no `ztlearn/` diff, so FR-06 / V-02 has nothing to prove); the old-objectives data file must equal `git show aba47bc:ztlearn/objectives.py`; edits must change how values are made and compared, not what is asserted.

## 2. Acceptance-lock and test-audit results
- Lock check: `[REFAC-009] lock OK (8 files)`.
- No vacuous/skipped tests found: grep for `skip|xfail` in tests/unit and tests/regression is empty.
- Sample of the diff read (backend_extras, backend_phase4, c_utils, known_bugs, parameter_and_step, save_load, slice2, slice3, conftest, gradcheck, layer_adapter, objectives_3d, autodiff_engine). All changes are conversions (`B.asarray`, `B.to_numpy`, `B.dtype(x) == 'float32'`). Literal values and tolerances unchanged. `objectives_aba47bc.py` is byte-identical to the commit's file.
- The `test_nothing_survives_*` tape tests are numpy-only and the reasons listed in NUMPY_ONLY.md match the code.

## 3. Execution evidence
| Suite | Status | Exit | Counts as printed | Evidence log |
|---|---|---|---|---|
| acceptance REFAC-009 | PASSED | 0 | 29 passed in 968.97s | .work/REFAC-009/evidence/20261213T070424Z-verifier-acceptance.log |
| unit / integration / regression (verify-feature) | PASSED | 0 | | 20261213T072039Z-verifier-unit.log, ...072041Z-verifier-integration.log, ...072043Z-verifier-regression.log |
| my direct runs, numpy / numpy+auto / torch / torch+auto | passed | 0 | 368 passed each; 2.3s / 2.9s / 17.1s / 16.4s | terminal (not script-captured) |
| verifier gap tests | PASSED | 0 | 2 passed | 20261213T071343Z-verifier-verification.log |

## 4. Acceptance criteria
| ID | Method | Observed | Status |
|---|---|---|---|
| AC-01..AC-11 | tested (REFAC-009 acceptance, 29 tests, includes AC-09 torch sabotage and AC-11 earlier suites) | all passed | VERIFIED |
| AC-01..03 | tested, independently | 368 passed in all four configurations (my gap test also checks no SKIPPED/XFAIL on torch+auto) | VERIFIED |
| V-01 | verifier reading | no assertion removed or weakened except note M-1; no tolerance or literal changed; numpy-only reasons (tape, TapeEngine, numpy_backend internals) are allowed and true in the cases checked; 26 `numpy_only` markers (<=50) | VERIFIED (with note) |
| V-02 | verifier reading | no `ztlearn/` change, so no library fix | VERIFIED |
| V-03 | measurement | numpy 2.3s, torch about 17s, within limits | informational |

## 5. Findings
| ID | Severity | AC | Expected | Observed | Reproduction |
|---|---|---|---|---|---|
| F-1 | LOW | V-01 | `test_slice3...` bias-grad "owns its data" check keeps its strength | `grad.base is None` became `base is None or (not isinstance(base, np.ndarray) and B.size(base) == B.size(grad))`. On numpy it is equivalent. On torch, `to_np(grad).base` is the tensor, so the test accepts a numpy view of the tensor and cannot detect aliasing there. | `git diff e52c32d -- tests/unit/test_slice3_built_once_and_float.py` |
| F-2 | LOW | 4.2 | numpy_only fixture "calls set_backend, yields, restores" | It also sets floatx to float64 and restores it. Harmless and sensible, but beyond the spec text. | tests/unit/conftest.py |
| F-3 | LOW | | | Torch runs emit 4 FutureWarnings (`torch.distributed.reduce_op`) from `gc.get_objects()` scans in the tape tests. No filter added, which is as the spec requires. | torch run |

## 6. Application-level checks
Not applicable beyond running the suites.

## 7. Limitations
I read a sample of the diff in full, not every line of all 24 files. Reliance on the acceptance suite for AC-09 sabotage and AC-10 torch-blocked runs; I did not repeat those myself. My direct four-configuration runs were not script-captured.

## 8. Verdict
**CONDITIONAL PASS.** Every MANDATORY criterion is verified with evidence and no CRITICAL or HIGH finding is open. Only LOW notes remain (F-1 chiefly, a slightly weaker aliasing check on torch), which need human acknowledgement.
