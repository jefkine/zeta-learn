# Independent verification: REL-001

| Field | Value |
|---|---|
| Verifier | independent-verifier (fresh context) |
| Date | 2026-12-19 |
| Git SHA / dirty | 103e62e plus uncommitted work (dirty) |
| Diff base | 103e62e for the task's own diff (the brief's file list uses 1682a61, the 2.0.0 state, which is why it shows FEAT-001..015; I used 103e62e and 1682a61 for the 2.0.0 comparisons) |
| Inputs used | verifier-brief.md, spec, codebase. Not the implementer report. |

## 1. Independently derived expectations
Written from the spec first: version `2.1.0` / `(2, 1, 0)` through every route and `setup.py --version`; every name and file the changelog mentions exists and is importable; nothing public added since 2.0.0 missing from the changelog; no public name of the 2.0.0 tree removed or its signature narrowed; README snippets run as written in a clean directory on numpy and torch and write no file; `ztlearn/` byte-identical except the version line; each of the 14 relaxed version tests passes for (2,0,0), (2,1,0), (3,4,5) and fails for versions below 2.0.0, mismatched strings, non-int, wrong length, bool, float parts; the two follow-on pins (REFAC-010, FEAT-014) still catch other changes; 2.0.0/103e62e weight files load.

## 2. Acceptance-lock and test-audit results
- Lock check (`scripts/check-acceptance-lock.sh`), all 23 suites: REFAC-004..010, FEAT-001..015, REL-001, each printed `lock OK` (REFAC-004 35, REFAC-005 6, REFAC-006 10, REFAC-007 10, REFAC-008 13, REFAC-009 8, REFAC-010 15, FEAT-001 18, -002 18, -003 22, -004 24, -005 23, -006 20, -007 30, -008 13, -009 22, -010 22, -011 25, -012 28, -013 23, -014 22, -015 24, REL-001 13 files). Re-checked REFAC-004, FEAT-014, REL-001 after all runs.
- Criteria with no real assertion: none found. AC-06 of the locked suite does its own version-test mutation; I repeated it independently (below).
- Vacuous / skipped / xfail tests: none seen in the REL-001 suite.
- Eval / formal criteria: none.
- Observation: the author ran no mutation check; my gap tests supply one for the version tests and the two pins.

## 3. Execution evidence
| Suite | Status | Exit | Counts as printed | Evidence log |
|---|---|---|---|---|
| acceptance REL-001 (full, incl. slow) | PASSED | 0 | `262 passed in 561.37s (0:09:21)` | `.work/REL-001/evidence/20261219T065224Z-verifier-acceptance.log` |
| unit | PASSED | 0 | `828 passed in 4.13s` | `.work/REL-001/evidence/20261219T070331Z-verifier-unit.log` |
| integration | PASSED | 0 | `76 passed, 1 warning in 2.77s` | `.work/REL-001/evidence/20261219T070340Z-verifier-integration.log` |
| regression (script also runs unit+integration) | PASSED | 0 | `850 passed, 4 warnings in 22.80s` | `.work/REL-001/evidence/20261219T070345Z-verifier-regression.log` |
| verification REL-001, run 1 (my tests, with my own test bugs) | FAILED | 1 | `22 failed, 12 passed in 270.52s` (all 22 were errors in my tests: wrong assumptions, fixed) | `.work/REL-001/evidence/20261219T070656Z-verifier-verification.log` |
| verification REL-001, run 2 | FAILED | 1 | `1 failed, 33 passed in 405.32s`; the one failure was my allow-list missing the module name `tokenizer` | `.work/REL-001/evidence/20261219T071252Z-verifier-verification.log` |
| that one test after the fix, direct pytest (no evidence log) | passed | 0 | `1 passed, 33 deselected` | none (manual) |
| verification FEAT-007 | PASSED | 0 | `102 passed, 7 warnings` | `...20261219T072034Z-verifier-verification.log` |
| FEAT-008 | PASSED | 0 | `53 passed in 22.99s` | `...T072039Z` |
| FEAT-009 | PASSED | 0 | `110 passed, 4 warnings` | `...T072104Z` |
| FEAT-010 | PASSED | 0 | `40 passed` | `...T072121Z` |
| FEAT-011 | PASSED | 0 | `55 passed, 1 warning` | `...T072132Z` |
| FEAT-012 | PASSED | 0 | `126 passed` | `...T072137Z` |
| FEAT-013 | PASSED | 0 | `103 passed` | `...T072148Z` |
| FEAT-014 | PASSED | 0 | `53 passed` | `...T072208Z` |
| FEAT-015 | PASSED | 0 | `107 passed in 70.98s` | `...T072218Z` |

Not run: `scripts/verify-feature.sh` as a single call (its acceptance part is the 9 minute run above; the other parts were run separately); `tests/test_conv_pool.py` separately (included in the regression script's count only if configured; not confirmed). Not run: `--e2e` (no UI).
Buckets: generated 34 gap tests; executed 34 (twice, see above); passed 33 on run 2 plus 1 after fix (direct run); failed 0 in the product (3 failures across runs were all my own test errors); skipped 0; not executed: docutils validation (not installed), `verify-feature.sh` as one call, `tests/test_conv_pool.py` as a separate call; manually verified: git diff reading; not verified: Sphinx build.

## 4. Acceptance criteria
| ID | Method | Expected | Observed | Evidence | Status |
|---|---|---|---|---|---|
| AC-01 | tested | version 2.1.0 through all routes | `2.1.0 2.1.0 (2, 1, 0) ['int','int','int']`; the number appears as code only at `ztlearn/__version__.py:4`; `docs/conf.py` version empty | acceptance log; verification run 2 (`test_version_all_routes`, `test_setup_version_and_single_definition`) | VERIFIED |
| AC-02 | tested | `setup.py --version` ends in 2.1.0 | last line `2.1.0` | same | VERIFIED |
| AC-03 | tested | changelog first heading 2.1.0 with ISO date, names, "no existing public name or behaviour changed" | all 29 names present; every backticked identifier found in the library; every named file exists; every name added since 1682a61 in layers/models/utils/backend/activations/objectives appears (only exceptions: alias `swish`, module names, classes behind documented registry names); FEAT-016/017, REFAC-011 not claimed | acceptance log; run 2 | VERIFIED |
| AC-04 | tested | README/index state 3.9, no "3.5", section with both snippets running | both snippets ran as written in an empty temp dir on numpy and torch, exit 0, no file written, correct argument names against signatures | run 2 | VERIFIED (RST validity only checked crudely, see limitations) |
| AC-05 | tested | `ztlearn/` byte-identical except version line | my own git comparison: only `ztlearn/__version__.py` differs from 103e62e; no untracked file under `ztlearn/` (apart from datasets downloads, none seen); single changed line `VERSION = (2, 1, 0)` | run 2 | VERIFIED |
| AC-06 | tested | 14 tests relaxed only | read all 14 diffs: each replaces one docstring and body with the same three asserts (REFAC-004 test_misc also asserts top == module string); nothing else changed. I ran each real test (pytest on the locked file, patched version via a plugin) for 4 accepted versions (2.0.0, 2.1.0, 2.10.0, 3.4.5) and 9 bad ones (1.9.9, 1.99.99, string/tuple mismatch, str part, 2 parts, 4 parts, float part, bool part, `(2, 0)`): all accepted/rejected as expected; REFAC-004 rejects a top-level string differing from the module's | run 2 (14 parametrized tests) | VERIFIED |
| AC-07 | tested | suites pass | see section 3 (full REL-001 acceptance 262 passed incl. subprocess quick sets of earlier suites) | acceptance log | VERIFIED |
| V-01 | read | only listed files | see below | git diff | VERIFIED with notes |

V-01 detail: `git diff 103e62e --stat`: `ztlearn/__version__.py` (one line), `README.rst` (Python line and 2.1 section), `docs/index.rst` (one line), 14 version-test files, `FEAT-014/locked_files_6b848b0.json` (D6: stored per-line digests of FEAT-012's test_static_docs now match the 5-line version test and the shifted range 266-272; `sha256` and function list unchanged), `REFAC-010/test_refac007_recorded.py` (D7: docstring plus allowed set gains `test_static.py`), 14 `.lock` files (re-locks). Nothing under `examples/`, `benchmarks/`, `scripts/`, `setup.py`, `tests/unit|integration|regression` changed. Untracked: `CHANGELOG.md`, `tests/acceptance/REL-001/`, `docs/specifications/REL-001.*`, `.github/`, three draft specs (not part of the task, not read as claims). No tag exists (`git tag` not run: my role may not use it; none was reported). `CLAUDE.md` still says 2.0.0 (expected, orchestrator at completion). 

Pins: on a temporary clone, the REFAC-010 pin passes as shipped and fails when another REFAC-007 file (`test_engines.py`) is changed. The FEAT-014 pin passes as shipped, fails when a line is inserted or an unrelated line deleted in FEAT-012's `test_static_docs.py`; a weakening of the version-test line itself is printed in the test output but I did not assert on it (see F-02).

Other checks: README snippet 1 and 2 on `ZTLEARN_BACKEND=torch` ran too. A weight file (Sequential with BatchNormalization, saved with optimizer state, and a GPT) saved at the `103e62e` archive (reporting 2.0.0) loaded in the working tree with identical predictions (`array_equal`). Public names of 1682a61 (layers, models, utils, backend, activations, objectives, optimizers, initializers, regularizers, decayers, top level): none removed; init signatures of the 28 exported classes and functions of the 2.0.0 tree kept their parameters in order and added no required parameter.

## 5. Findings
| ID | Severity | AC | Expected | Observed | Reproduction |
|---|---|---|---|---|---|
| F-01 | LOW | AC-01 / spec 4 | Spec says `ztlearn.__version__` is "the string, as today" | after `import ztlearn`, `ztlearn.__version__` is the submodule (no `__version__` attribute is bound as string at top level, `ztlearn/__init__.py` has no such import); the string is `ztlearn.__version__.__version__`. Unchanged since 2.0.0 (the locked tests already handle both). Also `importlib.metadata.version('ztlearn')` reports `1.1.5` (stale editable-install metadata in `.venv`, not a repo defect). | `.venv/bin/python -c "import ztlearn; print(ztlearn.__version__)"` ; `.venv/bin/pip show ztlearn` |
| F-02 | LOW | AC-06 / D6, D7 | Follow-on pins keep their strength | REFAC-010 AC-17 now accepts any change to `REFAC-007/test_static.py`, and the FEAT-014 JSON stores digests of the already-relaxed FEAT-012 file. Both are covered only by REL-001 AC-06 for 103e62e-relative comparison, which compares to 103e62e (so later non-version edits to REFAC-007 `test_static.py` would not be detected by REFAC-010 or REL-001). Acceptable and documented in the spec; needs human acceptance as part of D6/D7. | `git diff 103e62e -- tests/acceptance/REFAC-010/test_refac007_recorded.py` |
| F-03 | LOW | AC-03 | Changelog lists additions | `swish` (alias of `silu`) is not named; everything else public that was added is. | `test_nothing_public_added_is_missing_from_changelog` (print output in run 2 log) |
| F-04 | LOW | process | brief `Diff base` is 1682a61, not 103e62e, so the brief's change list is unusable for V-01 | used `git diff 103e62e` instead | brief section 3 |

No CRITICAL, HIGH or MEDIUM findings.

## 6. Application-level checks
The two README snippets were executed end to end on numpy and torch from an empty temporary directory (exit 0, output a token array / a translation array, no file created). `setup.py --version` was run in a subprocess. Weight files crossed from the 103e62e tree to the working tree.

## 7. Limitations
- docutils and Sphinx are not installed: README/index RST validity was checked only with a crude structure test (underline lengths, tabs, blank line after directive). Not verified as valid reStructuredText.
- The final one-test fix to my own gap test was run directly with pytest, not through a runner; no evidence log for that run.
- `verify-feature.sh` was not run as one call; its components were run separately.
- Changelog and README wording quality beyond the checks above is a human reading.
- `CLAUDE.md` version still 2.0.0 (by design).

## 8. Verdict
**CONDITIONAL PASS.** All MANDATORY criteria (AC-01..AC-07, V-01) are verified with evidence, the full acceptance run printed `262 passed`, all 23 locks hold, the library is byte-identical to 103e62e apart from the version line, and I found nothing above LOW. The conditions are the documented acceptance of F-01 to F-03 (and D6/D7 follow-on changes) by the human, plus the unchecked RST validity.
