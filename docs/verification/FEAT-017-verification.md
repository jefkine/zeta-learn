# Independent verification: FEAT-017

| Field | Value |
|---|---|
| Verifier | independent-verifier (fresh context) |
| Date | 2026-12-19 |
| Git SHA / dirty | ca25cee, dirty (work uncommitted) |
| Diff base | ca25cee447d7c4fefa976bad269d3654e91fc788 |
| Inputs used | verifier-brief.md, spec, codebase. **Not** the implementer report. |

## 1. Independently derived expectations
Written from the spec before reading the diff: `fit` / `evaluate` get a last argument `log = True`; `log = False` prints nothing at fd level (with or without validation data, shuffle, several epochs, positional or keyword, Sequential / GPT / Transformer, numpy manual and auto, torch) and returns the same statistics, parameters and generator state as `log = True`; `log = True` or omitted prints what ca25cee printed (times aside); non-bool `log` and `verbose = True` with `log = False` raise `ValueError` before any batch (model, optimizer, generator untouched); errors inside a quiet fit propagate; `LogIfBusy` honours `log` by keyword or position, logs functions without `log` as before and leaves a bad call to raise the function's own `TypeError`; `ztlearn.__version__` is a `str` in every import order on both backends, `setup.py --version` agrees, numpy import does not import torch; examples have the new defaults and a quiet output, no file written; only the five library/example files differ from ca25cee.

## 2. Acceptance-lock and test-audit results
- Lock check: `scripts/check-acceptance-lock.sh` printed `lock OK` for all 24 suites (REFAC-004..010, FEAT-001..015, REL-001, FEAT-017 with 22 files).
- Criteria with no real assertion: none found. I did not run a mutation check of the locked suite; my own gap tests (below) cover the same ground independently.
- Vacuous / skipped / xfail tests in `tests/acceptance/FEAT-017/`: none (grep for `skip`, `xfail`, `assert True`: only a comment containing the word "skips").
- Changed locked tests (D6): `git diff ca25cee` of `tests/acceptance/REL-001/test_unchanged.py` is a comment, a `LATER_CHANGES` list of exactly the three library files, and one changed line (`and p not in LATER_CHANGES`); `tests/acceptance/FEAT-015/test_unchanged.py` is a comment, `LATER_CHANGES = ['ztlearn/dl/models/trainer.py']` and an early return that only checks the file exists. Both match spec section 15. The relaxed pins still cover every other file (REL-001 pins everything else by digest; the FEAT-015 stored digests are untouched, and the lists were checked by my test `test_relaxed_pins_still_fail_for_other_files`, which reads the lists; I did not edit a locked file to demonstrate a failure, so the "still fails for another file" step is checked by reading, not by running a mutated copy).
- Eval and formal criteria: none in this task.

## 3. Execution evidence
| Suite | Status | Exit | Counts as printed | Evidence log |
|---|---|---|---|---|
| FEAT-017 acceptance (`test-acceptance.sh`) | PASSED | 0 | `339 passed in 712.78s` | `.work/FEAT-017/evidence/20261219T091229Z-verifier-acceptance.log` |
| unit | PASSED | 0 | `838 passed` | `.work/FEAT-017/evidence/20261219T092721Z-verifier-unit.log` |
| integration | PASSED | 0 | `76 passed, 1 warning` | `.work/FEAT-017/evidence/20261219T092728Z-verifier-integration.log` |
| regression | PASSED | 0 | `860 passed, 4 warnings` | `.work/FEAT-017/evidence/20261219T092738Z-verifier-regression.log` |
| verifier gap tests FEAT-017 (first run) | FAILED | 1 | `1 failed, 120 passed` (my own test asserted that a bad call is not logged, wrong: ca25cee also printed START then raised) | `.work/FEAT-017/evidence/20261219T090947Z-verifier-verification.log` |
| verifier gap tests FEAT-017 (final, test corrected) | PASSED | 0 | `121 passed in 147.22s` | `.work/FEAT-017/evidence/20261219T094327Z-verifier-verification.log` |
| earlier verifiers FEAT-007 | PASSED | 0 | `102 passed` | `.work/FEAT-017/evidence/20261219T092921Z-verifier-verification.log` |
| FEAT-008 | PASSED | 0 | `53 passed` | `...20261219T092927Z-verifier-verification.log` |
| FEAT-009 | PASSED | 0 | `110 passed` | `...20261219T092953Z-verifier-verification.log` |
| FEAT-010 | PASSED | 0 | `40 passed` | `...20261219T093015Z-verifier-verification.log` |
| FEAT-011 | PASSED | 0 | `55 passed` | `...20261219T093028Z-verifier-verification.log` |
| FEAT-012 | PASSED | 0 | `126 passed` | `...20261219T093034Z-verifier-verification.log` |
| FEAT-013 | PASSED | 0 | `103 passed` | `...20261219T093045Z-verifier-verification.log` |
| FEAT-014 | PASSED | 0 | `53 passed` | `...20261219T093106Z-verifier-verification.log` |
| FEAT-015 | FAILED (expected) | 1 | `1 failed, 106 passed`; failed: `test_example_unchanged.py::test_files_listed_unchanged_have_no_diff` | `...20261219T093116Z-verifier-verification.log` |
| REL-001 | FAILED (expected) | 1 | `1 failed, 33 passed`; failed: `test_gaps.py::test_ztlearn_byte_identical_except_version` (already failing at ca25cee) | `...20261219T093452Z-verifier-verification.log` |

Buckets. Generated: 121 gap tests (plus the driver). Executed/passed: as in the table. Failed: the two known earlier-verifier tests above; the one failure of my first gap run was a mistake in my test, corrected and re-run. Skipped: 0. Not executed: `tests/verification/FEAT-004/test_cycle2.py::test_objectives_trainer_only_expected_lines_removed` (and the other four known-failing verifier tests of section 15; not in the requested set, so not run; the FEAT-004 one is predicted to fail by spec D8, not confirmed by me); the 24 `slow` deselected counts inside earlier suites are covered by the FEAT-017 `test_suites` slow tests, which are part of the 339. Manually verified: V-01, V-02, example checks of section 6. Not verified: a ninth or later seed; the readability of docs text.

## 4. Acceptance criteria
| ID | Method | Expected | Observed | Evidence | Status |
|---|---|---|---|---|---|
| AC-01 | tested | signature, `log` last, default True | acceptance `test_interface.py` passed; diff shows `log = True` last on both | acceptance log | VERIFIED |
| AC-02 | tested | silent at fd level, same stats | acceptance passed; my `test_quiet_equals_logged_sequential` (fit/evaluate x validation x shuffle x epochs on numpy manual, reduced matrix on numpy auto, torch manual, torch auto), `test_quiet_equals_logged_models` (GPT, Transformer), `test_positional_log_matches_keyword`: empty stdout and stderr, stats, parameters and generator draw equal to `log = True` | gap log | VERIFIED |
| AC-03 | tested | log True / omitted output equals ca25cee | acceptance passed; my `test_default_output_same_as_base` and `test_verbose_output_same_as_base` compare against a `git archive` of ca25cee (allowed) after replacing times: equal for Sequential and GPT, fit and evaluate, verbose both ways | gap log | VERIFIED |
| AC-04 | tested | `ValueError` naming `log`, before any batch | acceptance passed; my `test_invalid_log_leaves_everything_untouched` (11 bad values x fit/evaluate x keyword/position) and the verbose contradiction: ValueError, parameters and generator draw unchanged, nothing printed | gap log | VERIFIED |
| AC-05 | tested | `LogIfBusy` behaviour | acceptance passed; my tests: no-`log` function, `*args/**kwargs` (logged), log by position, keyword-only, default False, methods, bad call keeps function's own `TypeError` message | gap log | VERIFIED |
| AC-06 | tested + run | defaults, quiet output, error exits | acceptance passed; I ran tiny runs on numpy manual/auto and torch manual/auto: only run line, epoch lines, sample lines, no blank line; `--help` shows 0.0003 and 32; `--epochs 0` still an error exit; `git status` showed no new file | acceptance log, shell run | VERIFIED |
| AC-07 | tested + run | no START/FINISH/TIMER/Computing | acceptance passed; tiny run printed run line, epoch line (perplexity), generated text | acceptance log, shell run | VERIFIED |
| AC-11 | tested | version string | acceptance passed; my 14 import-order/backend cases, `import ztlearn.__version__ as m` binds a `str`, numpy import does not import torch, `setup.py --version` equals the VERSION line | gap log | VERIFIED |
| AC-08 | tested | only section 7 files differ; docs name `log` | acceptance passed; my `git diff --name-only ca25cee -- ztlearn examples` gives exactly the 5 files, no untracked files there; trainer diff leaves `train_on_batch`, `test_on_batch`, `predict` untouched | gap log | VERIFIED |
| AC-09 | tested | only approved lines differ | acceptance passed; diff read (section 2) | acceptance log | VERIFIED |
| AC-10 | tested | suites pass in own subprocess | part of the 339 passed | acceptance log | VERIFIED |
| V-01 | manual | 8 seeds: exit 0, <300 s, exact match >= 0.95 from epoch 2, >= 0.99 at epoch 4 | all 8 runs exit 0, wall 37 to 46 s; lowest exact match from epoch 2 on 0.9920 (seed 2, epoch 3); lowest at epoch 4 0.9990 (seed 4); all epoch lines identical to the orchestrator's (compared with diff, only the command lines differ). Load average before the first run was 2.6 (not idle: 2.6 to 5.5 during the runs). 16 runs recorded in all | `tests/verification/FEAT-017/v01-runs.txt`, `.work/FEAT-017/v01-orchestrator.txt` | VERIFIED (8 seeds only) |
| V-02 | manual | diff confined to section 7 | read `git diff ca25cee` and `git status --short`: library 3 files, 2 examples, CHANGELOG, README, one rst, two re-locked tests, new tests; the only other change is `tests/verification/REFAC-010/diff_script.py` (known accident, not mine, untouched) | this report | VERIFIED |

V-01 data from `v01-runs.txt` (exact match per epoch 1 to 4): seed 1 1.0000 1.0000 1.0000 1.0000; seed 2 0.9995 1.0000 0.9920 0.9995; seed 3 1.0000 0.9990 1.0000 1.0000; seed 4 0.9675 0.9970 0.9995 0.9990; seed 5 0.9990 0.9985 1.0000 1.0000; seed 6 0.9955 0.9995 0.9995 0.9995; seed 7 1.0000 0.9995 1.0000 1.0000; seed 8 0.9985 1.0000 1.0000 1.0000. Lowest value from epoch 2 on: 0.9920 (seed 2, epoch 3); lowest last epoch: 0.9990 (seed 4). Wall times 43, 46, 42, 37, 39, 38, 37, 39 s.

## 5. Findings
| ID | Severity | AC | Expected | Observed | Reproduction |
|---|---|---|---|---|---|
| F-01 | LOW | AC-05 | `LogIfBusy` stays a general decorator | It now raises `ValueError` for a non-bool `log` of any wrapped function that has a parameter named `log` (even one unrelated to this feature, before START is printed). Spec says only that bool handling applies to the `log` argument, so consistent with design, but a behaviour change for third-party users of `LogIfBusy`; not in the changelog. | `tests/verification/FEAT-017/test_gaps.py::test_logifbusy_nonbool_log_on_generic_function_raises` |
| F-02 | LOW | spec D8 | verifiers' tests of earlier tasks still pass | Two pin `trainer.py`: `tests/verification/FEAT-015/test_example_unchanged.py::test_files_listed_unchanged_have_no_diff` fails (confirmed, log above); `FEAT-004/test_cycle2.py::test_objectives_trainer_only_expected_lines_removed` predicted to fail, not run by me. Human decision D8 pending. | `TASK=FEAT-017 scripts/test-verification.sh FEAT-015` |
| F-03 | LOW | none | n/a | `REL-001/test_gaps.py::test_ztlearn_byte_identical_except_version` fails (already failed at ca25cee per spec). | REL-001 verification log above |
| F-04 | LOW | V-01 | idle machine | load average 2.6 to 5.5 during my runs (other work on the host); results are deterministic and equal to the orchestrator's, so only times are affected (all well under 300 s). | `v01-runs.txt` |
| F-05 | INFO | | | `tests/verification/REFAC-010/diff_script.py` is still modified (accident, human to restore); not touched. `CLAUDE.md` has no note on `log` yet (expected). | `git status` |

No CRITICAL, HIGH or MEDIUM finding.

## 6. Application-level checks
Ran the seq2seq example at defaults for seeds 1 to 8 (V-01), tiny runs of both examples on all four backend/mode pairs for the seq2seq example and the default for Shakespeare, observed the printed lines and that no file was created (`git status`). Ran models through a subprocess driver on Sequential, GPT and Transformer and compared parameters digest and generator draw after `fit` / `evaluate` and after rejected calls. Compared output byte-for-byte (times replaced) with a `git archive` of ca25cee. An exception inside a quiet `fit` (wrong label width, wrong feature size) propagated and printed nothing.

## 7. Limitations
- V-01 covers eight seeds only; the machine was not idle.
- The torch matrix of `fit`/`evaluate` option combinations is reduced (shuffle with 1 epoch, validation with 3 epochs), full on numpy manual. GPT and Transformer checked on numpy manual, numpy auto and torch manual only.
- The classical estimators' `fit` was checked only for `LinearRegression` (still logs).
- The "relaxed pins still fail for another file" check was done by reading the lists, not by running a mutated copy of the locked test.
- FEAT-004 verifier test and the other four known pre-existing failures were not run.

## 8. Verdict
**CONDITIONAL PASS.** Every MANDATORY criterion (AC-01 to AC-11, V-01, V-02) is verified: lock OK for 24 suites, acceptance 339 passed, unit 838, integration 76, regression 860, my 121 gap tests passed (one earlier failure was my own wrong assertion), and the eight seeds are steady with results identical to the orchestrator's. Open items needing human acceptance are LOW only: the pending D8 decision on two earlier verifiers' tests that pin `trainer.py` (one confirmed failing), the generic `LogIfBusy` `ValueError` behaviour (F-01, undocumented), and the non-idle V-01 host.
