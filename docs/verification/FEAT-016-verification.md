# Independent verification: FEAT-016

| Field | Value |
|---|---|
| Verifier | independent-verifier (fresh context) |
| Date | 2026-12-19 |
| Git SHA / dirty | 9a51f01, dirty (FEAT-016 implementation uncommitted) |
| Diff base | 6b19be5 (judged against `git diff HEAD` plus untracked tests; REFAC-011 files taken as given) |
| Inputs used | verifier-brief.md, spec, MANUAL.md, codebase. Not the implementer report. |

## 1. Independently derived expectations
Derived from the spec: weights exactly 0 at masked keys, rows sum to 1, outputs at real positions bit-identical when padded inputs change (causal, rotary, torch too); all-ones mask equals none; ValueError for wrong-shape or empty-row masks; RuntimeError with cache on; masked_scce equals scce without -1, zero gradient and no count at -1, IndexError for labels outside {-1} U [0,C); pad_token validation; end_token semantics (prefix equal to single-row call, pad afterwards, shape kept, early stop); seq2seq_pairs right-padding rule and copies; manual = auto = torch; no traced values left after release. Tests in `tests/verification/FEAT-016/`.

## 2. Acceptance-lock and test-audit results
- Lock check: `[FEAT-016] lock OK (22 files)`; `--all`: every lock OK except REFAC-001 to 003 (no tests, no lock, as before).
- Not reviewed line by line: the 222 locked tests were run and my own tests cover the main properties independently; I did not find vacuous assertions in the parts I sampled (no skip/xfail seen in the log). Not a full audit of every acceptance file.
- No eval or formal criteria.

## 3. Execution evidence
| Suite | Status | Exit | Counts as printed | Evidence log |
|---|---|---|---|---|
| unit | PASSED | 0 | 851 passed | .work/FEAT-016/evidence/20261219T154038Z-verifier-unit.log |
| integration | PASSED | 0 | 79 passed, 1 warning | .work/FEAT-016/evidence/20261219T154045Z-verifier-integration.log |
| regression | PASSED | 0 | 873 passed, 4 warnings | .work/FEAT-016/evidence/20261219T154052Z-verifier-regression.log |
| acceptance FEAT-016 (full, slow included) | PASSED | 0 | 222 passed in 799.98s | .work/FEAT-016/evidence/20261219T154218Z-verifier-acceptance.log |
| verification (my gap tests) | PASSED | 0 | 26 passed (final run) | .work/FEAT-016/evidence/20261219T160705Z-verifier-verification.log |
| first run of my gap tests | FAILED | 1 | 2 failed, 23 passed (my test bug: objective wrapper attribute names) | .work/FEAT-016/evidence/20261219T155719Z-verifier-verification.log |

Skipped: 0 reported. Not executed: `tests/test_conv_pool.py` was not run separately (AC-15's locked slow test covers it inside the acceptance run).
Earlier verifiers' tests, run by file name (not through a script, no evidence log; output of one pytest call): 311 passed, 4 failed, all four expected because they pin files this task changes on purpose: FEAT-015 `test_files_listed_unchanged_have_no_diff`, FEAT-017 `test_only_expected_library_and_example_files_differ_from_base` and `test_relaxed_pins_still_fail_for_other_files`, REL-001 `test_ztlearn_byte_identical_except_version`. Not edited. (REL-001 `test_nothing_public_added_is_missing_from_changelog` passes.)

## 4. Acceptance criteria
All via the full acceptance log above (222 passed) unless noted; "own" = my tests.
| ID | Method | Status | Evidence |
|---|---|---|---|
| AC-01 | tested | VERIFIED | acceptance log |
| AC-02 | tested | VERIFIED | acceptance log; own all-ones, no-pad-model-equals-unmasked, weights file tests |
| AC-03 | tested | VERIFIED | acceptance log; own: exact-zero weights, bit-identical real outputs, causal x rotary, bool/float masks, torch |
| AC-04 | tested | VERIFIED | acceptance log; own cross-attention test |
| AC-05 | tested | VERIFIED | acceptance log; own: whole-model finite difference, manual = auto = torch manual = torch auto (loss, updated params, translate tokens) |
| AC-06 | tested | VERIFIED | acceptance log; own loss properties |
| AC-07 | tested | VERIFIED | acceptance log; own: padded source equals shorter model (1e-9), default loss masked |
| AC-08 | tested | VERIFIED | acceptance log; own pairs tests |
| AC-09 | tested | VERIFIED | acceptance log; own: per-row prefix vs single-row, pad after end, early stop decode count, sampling prefix, validation |
| AC-10 | tested | VERIFIED | acceptance log |
| AC-11 | tested | VERIFIED | acceptance log; own validation tests |
| AC-12 | tested | VERIFIED | acceptance log; own: error lines, no new file |
| AC-13 | tested | VERIFIED | acceptance log |
| AC-14 | tested | VERIFIED | acceptance log |
| AC-15 | tested | VERIFIED | acceptance log (slow subprocess tests ran) |
| V-01 | manual | VERIFIED | `tests/verification/FEAT-016/v01_runs.md` (no runner log: the example was run by hand, as MANUAL.md asks) |
| V-02 | manual | VERIFIED | `git diff 6b19be5 --stat` for functions.py, trainer.py, sequential.py, README.md is empty; changed files are those of section 7; docstrings of the four `forward` methods state mask meaning, one real position per row, key-only masking |

V-01 results (valid exact match, last epoch; wall time): seed 1 1.0000, 37.9 s; seed 2 1.0000, 42.3 s; seed 3 1.0000, 43.2 s; seed 4 0.9995, 43.6 s. Extra seeds 5 to 8: 1.0000, 0.9995, 1.0000, 1.0000 (wall 44 to 75 s). Last valid loss/token below the first in all eight. Lowest last value 0.9995, so the 0.95 threshold has wide margin. Mid-run dips seen (seed 3: 0.7865 at epoch 1). Samples had sources of 2 to 6 digits without padding or end symbols; no new file in the example directory.

## 5. Findings
| ID | Severity | AC | Expected | Observed | Reproduction |
|---|---|---|---|---|---|
| F-01 | LOW | FR-08 | The halving of the learning rate per epoch in mixed-length runs is a decision taken after the lock, so it is outside the locked specification. | The example sets `model.optimizer.lr = args.lr * 0.5 ** epoch` only when `--min-digits < --digits`; fixed-length runs are byte-identical to 6b19be5 (default, `--task reverse --digits 4`, `--task add --digits 2`, tiny runs, seed 3). The CHANGELOG states the halving. Nothing else in that mode differs beyond what FR-08 requires. Needs recording by the human (spec section 15 is locked). | compare example output with a `6b19be5` worktree; V-01 runs |
| F-02 | LOW | section 9 | Errors "before any pass". | `translate` and the model's source check raise before any pass. A direct `EncoderDecoder.encode` with an all-pad source row raises inside the first encoder block, after the embedding and positional layers have run (no state change observed). Not tested by me beyond reading the code; the locked tests pass. | read `encoder_decoder.py` `encode` / `multihead.padding_mask` |

No CRITICAL, HIGH or MEDIUM finding.

## 6. Application-level checks
The example was run for 8 seeds (V-01) and with the error paths (`--min-digits 0`, `7`, `--task add --min-digits 1`: one-line `error:` messages); no file written. Gradients and updates were compared across numpy/torch and manual/auto on a padded model.

## 7. Limitations
Nagini/formal and eval do not apply. Sphinx build not checked. The acceptance files were run, not all re-read line by line. Static-rule checks rely on the locked AC-13 test (passed).

## 8. Verdict
**CONDITIONAL PASS.** Every MANDATORY criterion (AC-01 to AC-15, V-01, V-02) is verified with evidence; the full acceptance suite (222), unit, integration and regression pass, my 26 gap tests pass, and V-01 holds on 8 seeds with large margin. Remaining items are LOW: the example's per-epoch halving of the learning rate in mixed-length mode was decided after the lock and is outside the locked specification (it needs the human's recorded acceptance), and a minor ordering note on an all-pad source error. Four earlier verifier tests fail because they pin files changed on purpose.
