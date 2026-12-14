# Independent verification: FEAT-004 (cycle 2)

| Field | Value |
|---|---|
| Verifier | independent-verifier (fresh context) |
| Date | 2026-12-14 |
| Git SHA / dirty | 30df9ec / dirty (uncommitted working tree) |
| Diff base | 30df9ec |
| Inputs used | verifier-brief.md, spec, codebase, cycle-1 report and tests. **Not** the implementer report. |

## 1. Independently derived expectations
Derived from the spec before the diff: scce loss = mean over batch of summed -log softmax at the label, computed from logits with the row maximum removed; derivative (softmax - onehot)/N; accuracy by argmax; IndexError for labels outside [0, C), ValueError for shape/ndim; Trainer reads only `label_dtype`; other objectives still get float labels; no backend/autodiff/differentiation change; changes to the three locked tests are insertions only; speed ratio at most 1.05. Planned cases: C=1, C=2, extreme logits, label at the smallest logit, 3-D with T=1, all label dtypes, negative/huge labels, torch against numpy, auto against manual, recompiled models, diff scope and removed lines.

## 2. Acceptance-lock and test-audit results
- Lock check: FEAT-004 `lock OK (24 files)`, REFAC-004 `OK (35)`, REFAC-005 `OK (6)`, REFAC-006 `OK (10)`, REFAC-007 `OK (10)`, REFAC-008 `OK (13)`, REFAC-009 `OK (8)`, REFAC-010 `OK (15)`, FEAT-001 `OK (18)`, FEAT-002 `OK (18)`, FEAT-003 `OK (22)`. FEAT-004 lock re-checked by verify-feature.sh (PASSED).
- Criteria with no real assertion: not exhaustively re-audited in cycle 2; the cycle-1 audit and a passing 2072-test run are relied on. My own gap tests assert independently computed references (Python-loop reference, diff text).
- Vacuous / skipped / xfail: none in tests/unit/test_feat004_sparse_crossentropy.py (no `skip`/`xfail`; no `numpy_only` use, so no NUMPY_ONLY.md row needed). The acceptance run printed no skips.
- Eval and formal criteria: none in this task.

## 3. Execution evidence
| Suite | Status | Exit | Counts as printed | Evidence log |
|---|---|---|---|---|
| acceptance-lock | PASSED | 0 | `[FEAT-004] lock OK (24 files)` | docs/specifications/FEAT-004.lock |
| acceptance (full, incl. 9 slow) | PASSED | 0 | `2072 passed in 1297.62s (0:21:37)` | .work/FEAT-004/evidence/20261214T080859Z-verifier2-acceptance.log |
| verification (first run) | FAILED | 1 | `1 failed, 47 passed in 1.35s` (my own test had a wrong expected accuracy, 0.5 instead of 0.25; the library value 0.25 is correct by hand count; test corrected) | .work/FEAT-004/evidence/20261214T083038Z-verifier2-verification.log |
| verification (after fix) | PASSED | 0 | `48 passed in 1.27s` | .work/FEAT-004/evidence/20261214T083132Z-verifier2-verification.log |
| unit | PASSED | 0 | `530 passed in 2.36s` | .work/FEAT-004/evidence/20261214T083041Z-verifier2-unit.log |
| integration | PASSED | 0 | `35 passed in 1.31s` | .work/FEAT-004/evidence/20261214T083044Z-verifier2-integration.log |
| regression (numpy manual, numpy auto, torch manual, torch auto) | PASSED | 0 | `611 passed, 4 warnings in 4.26s`; `544 passed in 2.63s`; `544 passed, 4 warnings in 5.32s`; `544 passed, 4 warnings in 6.30s` | .work/FEAT-004/evidence/20261214T083046Z-verifier2-regression.log |

Buckets: executed = the above; failed = 1 (my own test, fixed, see above); skipped = 0 printed; not executed = e2e (not applicable), the earlier suites' separate quick sets beyond those run by the slow AC-17 tests inside the acceptance run; not verified = see section 7.

## 4. Acceptance criteria
| ID | Method | Observed | Evidence | Status |
|---|---|---|---|---|
| AC-01 to AC-16 | tested (locked acceptance) | all pass within the 2072 passed | 20261214T080859Z-verifier2-acceptance.log | VERIFIED |
| AC-17 (slow suites, 9 tests) | tested | included in the full run, passed | same log | VERIFIED |
| V-01 speed | measured, 3 sets | all ratios at most 1.05, see below | tests/verification/FEAT-004/v01-verifier2/, v01-verifier/, .work/FEAT-004/evidence/v01/ | VERIFIED with a noise caveat (F-02) |
| V-02 scope | verifier reading + tests/verification/FEAT-004/test_cycle2.py | see below | log 20261214T083132Z-verifier2-verification.log | VERIFIED |
| V-03 docstring (optional) | reading | class docstring gives the equations (log p, loss, derivative, accuracy), says inputs are LOGITS and the model must not end in a softmax, states the reduction (sum over non-batch axes, mean over batch; T times the per-token mean), and has two references with URLs | `ztlearn/objectives.py` | VERIFIED |

### V-01 ratios (best minimum new / best minimum base, 10 alternating rounds each)
Computed by me with `tests/verification/FEAT-003/v01_ratio.py`.

| Model | Orchestrator set (.work/FEAT-004/evidence/v01) | Previous verifier set (v01-verifier) | My set (v01-verifier2) |
|---|---|---|---|
| cnn_28x28 | 1.0137 | 1.0038 | 1.0401 |
| cnn_8x8 | 1.0172 | 1.0460 | 1.0032 |
| gru | 0.9828 | 1.0481 | 0.9934 |
| lstm | 0.9732 | 0.9590 | 1.0414 |
| rnn | 1.0078 | 1.0044 | 1.0096 |

Load averages (1-min). Orchestrator: files show `3.33` (07:32:57, one before-file), `1.45`, `4.32` and a per-round series 1.85 to 4.32. Previous verifier: rose from 1.85 to 4.32 over its rounds. Mine: before `0.79` (08:06:41), after rounds 1.14, 1.73, 2.48, 2.72, 3.33, 3.66, 3.79, 4.78, 4.60, 4.51, after `4.51` (08:08:47). The rise is largely my own benchmark (4 threads per process); I checked `ps` before starting: two other python processes at about 10 percent CPU each (not mine, in `/app/.venv`) and Firefox were present, so the machine was not perfectly idle. Fluctuation between sets (cnn_28x28 base 385 vs 453 ms) is larger than the effect measured, and the same code gives ratios from 0.96 to 1.048. The benchmarks do not use scce; the only hot-path change is one attribute lookup per batch in `Trainer`.

### V-02 scope (`git diff 30df9ec`)
- Tracked files changed: `docs/source/ztlearn.rst`, `ztlearn/objectives.py`, `ztlearn/dl/models/trainer.py`, `tests/unit/test_objective_gradients.py`, the three section-7 test files, and the three re-locked `.lock` files (REFAC-004/006/008; section 7 says the human re-locks). Nothing under `ztlearn/backend/`, `autodiff/` or `differentiation/` changed. `CLAUDE.md` (untracked by git): line 94 now says labels are one-hot except for `scce`, which takes integer class ids; permitted by section 6 and accurate.
- Removed or altered lines in `objectives.py` and `trainer.py` (exactly 3, checked by test): the two `B.asarray(..._label, dtype = B.floatx())` lines in `train_on_batch` and `test_on_batch` (now `self.objective.label_dtype or B.floatx()`), and the `'categorical_crossentropy'` registry entry (a comma added for the two new entries). All justified. `trainer.py` does not name the objective.
- Section-7 files: only two inserted lines each (a comment and a filtering `return`), the old `return` kept. 
- `tests/unit/test_objective_gradients.py`: one removed line, `'HuberLoss' : huber_pair` (only a trailing comma added); a `sparse_pair` generator and one `CASES` row added. Within section 6.
- Cycle-1 F-01 (whitespace-only changes to three unrelated continuation lines in `objectives.py`): re-checked. `git diff 30df9ec -U0` shows no such change; the diff is additions plus the three lines above; `test_no_whitespace_only_changes_in_objectives` passes. F-01 is resolved.

## 5. Findings
| ID | Severity | AC | Expected | Observed | Reproduction |
|---|---|---|---|---|---|
| F-02 | LOW | V-01 | speed measured on an idle machine | the three sets were taken with load above 1 at times (mine started at 0.79, then 4.5 due to the benchmark itself, with two foreign background processes at about 10 percent CPU); two ratios sit near the limit (previous verifier gru 1.0481, cnn_8x8 1.0460; mine 1.0414 and 1.0401), all within 1.05; noise exceeds the limit margin; no code path of the benchmarks changed | `.venv/bin/python tests/verification/FEAT-003/v01_ratio.py <dir>` |
| F-03 | LOW (observation) | none | `derivative` uses the row max without `B.detach`, unlike `loss` | harmless: `derivative` is the hand-written manual path, never traced; tape-vs-manual tests pass | read `ztlearn/objectives.py` |

No CRITICAL, HIGH or MEDIUM finding.

## 6. Application-level checks
No application to start (library). My tests drive the objective and `Trainer` directly on numpy (cycle-1 gap tests, 47 assertions) and on torch (`test_cycle2.py`): extreme logits (1000/-1000), 3-D shapes, derivative rows sum to 0 within 1e-12, IndexError for out-of-range and negative labels, `accuracy` 0.25 on a hand-counted case, `train_on_batch` and `test_on_batch` with float and list labels reach the objective as `torch.int64`.

## 7. Limitations
- V-01 not taken on a truly idle machine (F-02).
- The quick sets of earlier suites were not run separately; they ran as the slow AC-17 tests inside the full acceptance run only to the extent that suite defines.
- Torch run is the CPU build only.
- Examples were not run.

## 8. Verdict
**PASS.** The full FEAT-004 acceptance run (2072 tests, 9 slow) passed after the last code change; all earlier locks hold; unit, integration and the four-configuration regression runs pass; the cycle-1 whitespace finding is gone from the diff; V-02 and V-03 hold. V-01 ratios are all at most 1.05 in three independent sets, with a noted measurement-noise caveat (LOW, no human acceptance needed beyond awareness).
