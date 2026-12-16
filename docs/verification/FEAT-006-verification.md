# Independent verification: FEAT-006

| Field | Value |
|---|---|
| Verifier | independent-verifier (fresh context) |
| Date | 2026-12-16 |
| Git SHA / dirty | 69cd74e, dirty (uncommitted working tree) |
| Diff base | 69cd74e (the brief names 1682a61; the orchestrator said to use 69cd74e) |
| Inputs used | verifier-brief.md, spec, codebase. **Not** the implementer report. |

## 1. Independently derived expectations
Derived from the spec before reading the code. Planned cases: FeedForward with every listed activation and with `softmax` (non-elementwise); PositionalEmbedding gradient ownership, a second pass of another length, length L+1; PositionalEncoding at length 4096, float32, D in {1,2,5,8}, table not traced on torch; TransformerBlock with T=1, inputs scaled by 1000, long sequences, frozen with dropout, rebuild with another D, two independent blocks, `attention_weights` aliasing; Stack and Residual composition; argument edge cases outside the tested list; save and load with `rms` and `max_length` above the built length; manual, auto, numpy and torch agreeing under fixed dropout masks.

## 2. Acceptance-lock and test-audit results
- Lock check: `scripts/check-acceptance-lock.sh FEAT-006` printed `[FEAT-006] lock OK (20 files)`.
- Criteria with no real assertion: none found. Every MANDATORY criterion AC-01 to AC-16 has test files (structure, positional, feedforward, block, numerics, properties, modes, model, static_docs, changed_tests, suites).
- Vacuous, skipped or xfail tests: none observed. The acceptance run printed `713 passed` with no skips. Only an unconditional importorskip of torch exists in my own gap test and in the integration tests, and torch is installed.
- Eval and formal criteria: none in this task.

## 3. Execution evidence
| Suite | Status | Exit | Counts as printed | Evidence log |
|---|---|---|---|---|
| acceptance-lock | PASSED | 0 | `lock OK (20 files)` | docs/specifications/FEAT-006.lock |
| acceptance (incl. 6 slow) | PASSED | 0 | `713 passed in 1580.98s (0:26:20)` | .work/FEAT-006/evidence/20261216T055129Z-verifier-acceptance.log |
| verification (my gap tests) | PASSED | 0 | `26 passed in 1.31s` | .work/FEAT-006/evidence/20261216T061752Z-verifier-verification.log |
| unit | PASSED | 0 | `615 passed in 2.71s` | .work/FEAT-006/evidence/20261216T061754Z-verifier-unit.log |
| integration | PASSED | 0 | `42 passed in 1.36s` | .work/FEAT-006/evidence/20261216T061758Z-verifier-integration.log |
| regression (4 configs) | PASSED | 0 | `703 passed, 4 warnings in 4.71s`; `629 passed in 2.89s`; `629 passed, 4 warnings in 5.84s`; `629 passed, 4 warnings in 7.34s` | .work/FEAT-006/evidence/20261216T061801Z-verifier-regression.log |

Buckets: executed all of the above; failed 0; skipped 0 printed; not executed: none; not verified: see section 7. Earlier verification runs (20261216T055114Z, 20261216T055122Z) were preliminary runs of my gap tests (25 and 26 tests, all passing).
I did not separately run the earlier acceptance suites (REFAC-004 to REFAC-010, FEAT-001 to FEAT-005) in their own processes; the FEAT-006 slow tests re-run them as subprocesses and passed.

## 4. Acceptance criteria
| ID | Method | Expected | Observed | Evidence | Status |
|---|---|---|---|---|---|
| AC-01 | tested | Structure, names, shapes, init_method | Acceptance passed; my rebuild/independence test passed (16 params, `(8,32)` after rebuild with D=8) | acceptance log; verification log | VERIFIED |
| AC-02 | tested | PositionalEncoding values and float type | Passed; my test at length 4096, D=7, within 1e-10 (float64) and 1e-4 (float32, dtype float32) | acceptance; verification | VERIFIED |
| AC-03 | tested | PositionalEmbedding values, grads, length error | Passed; my ownership test: grad is a fresh array, second pass of another length leaves no stale rows, error leaves layer usable | acceptance; verification | VERIFIED |
| AC-04 | tested | FeedForward values and gradients | Passed; also finite-difference checks with softmax, sigmoid, leaky_relu, elu passed | acceptance; verification | VERIFIED |
| AC-05 | tested | Block forward vs reference | Passed | acceptance | VERIFIED |
| AC-06 | tested | Block backward vs central differences | Passed | acceptance | VERIFIED |
| AC-07 | tested | Dropout in block | Passed; my fixed-mask model test: manual and auto on numpy and torch agree within 1e-8 on every parameter gradient | acceptance; verification | VERIFIED |
| AC-08 | tested | Causality and order | Passed | acceptance | VERIFIED |
| AC-09 | tested | Modes and backends | Passed; torch table not traced (no grad on table, input grad equals ones) | acceptance; verification | VERIFIED |
| AC-10 | tested | Lengths 1, 3, 9 | Passed | acceptance | VERIFIED |
| AC-11 | tested | Numerical safety, float type | Passed; my test with 1000x inputs, T=1, RMS, warnings as errors, finite grads | acceptance; verification | VERIFIED |
| AC-12 | tested | Reversal task in four configurations | Passed (inside the 713) | acceptance | VERIFIED |
| AC-13 | tested | Save/load, freezing | Passed; my save/load with `rms`, dropout and `max_length` 12 over built length 5 gives identical predictions | acceptance; verification | VERIFIED |
| AC-14 | tested | Static and docs | Passed; the diff against 69cd74e shows `ztlearn/` changed only by 7 inserted lines in `ztlearn/dl/layers/__init__.py` plus the new package | acceptance; `git diff 69cd74e --stat` | VERIFIED |
| AC-15 | tested | Changed locked tests | Passed; diff shows the four files changed as section 7 says (5 inserted lines each in the two guard files; the `MAX_ADDED_LINES = 100` line in the two `test_changed_tests.py` files) | acceptance; git diff | VERIFIED |
| AC-16 | tested | Suites (slow) | Passed within the 713 | acceptance | VERIFIED |
| V-01 | read | Changes confined to spec sections 6 and 7 | `git diff 69cd74e --stat` lists only: `docs/source/ztlearn.dl.layers.rst` (+1), four lock files (re-locked, per section 7), four test files per section 7, `ztlearn/dl/layers/__init__.py` (+7). Untracked: new rst page, FEAT-006 spec/lock/tests, `tests/unit/test_feat006_transformer.py`, `tests/integration/test_feat006_torch.py`, new package. No other tracked file changed. `.github/` ignored as instructed. | git diff | VERIFIED |
| V-02 | read | Docstrings with equations, Vaswani citation, pre-norm | All four classes cite Vaswani et al. 2017 with URL and give the equations; `TransformerBlock` says "pre-norm". The `CLAUDE.md` layer bullet matches the code | source | VERIFIED |

## 5. Findings
No CRITICAL, HIGH or MEDIUM findings.

| ID | Severity | AC | Expected | Observed | Reproduction |
|---|---|---|---|---|---|
| F-01 | LOW (observation, spec silent) | section 15 | Spec lists numpy scalars and `dropout = 0` as an integer as not tested | `TransformerBlock(np.int64(2))`, `dropout = 0` and `dropout = np.float64(0.1)` are accepted, no error. Consistent with section 4 (integers and reals accepted, bools refused) | `tests/verification/FEAT-006/test_gaps.py::test_arg_gaps` (verification log) |
| F-02 | LOW (observation) | section 9 | Non-string `activation` | `TransformerBlock(2, activation = 3)` and `FeedForward(activation = None)` raise `ValueError` | same test |
| F-03 | LOW (observation) | section 4 | `input_shape` argument not taken | `TransformerBlock(2, input_shape = ...)` and `FeedForward(input_shape = ...)` raise `TypeError`, not `ValueError`; the spec says only that they take no such argument | same test |

Other behaviours checked and found consistent with the spec: rebuilding a block with another D recreates sublayers (16 parameters, dropout sublayers dropped when `dropout = 0`); two blocks share no parameters or names; a frozen block with dropout returns an input gradient and sets no parameter gradient; `attention_weights` is read-only and earlier arrays are not mutated by a later pass; a 300-long causal sequence is finite and warning-free; `Stack` and `Residual` composition passes finite-difference checks.

## 6. Application-level checks
No example application ships with this task (the example follows in FEAT-008). The AC-12 training task (loss falls, held-out accuracy at least 0.9, four configurations) ran inside the acceptance suite and passed. No UI or HTTP surface exists.

## 7. Limitations
- A torch versus numpy comparison under dropout with the backends' own random masks was not attempted (the backends draw differently by design); I used fixed masks.
- I did not run each earlier acceptance suite separately in its own process; I relied on the slow subprocess tests inside the FEAT-006 acceptance run.
- `CLAUDE.md` is not tracked by git, so its change was judged by reading only.
- Held-out evals and formal proofs: not applicable.

## 8. Verdict
**PASS.** The lock holds; all 713 acceptance tests (including the six slow suite re-runs) pass; unit, integration and the four regression configurations pass; my 26 gap tests pass. The diff against 69cd74e is confined to the files permitted by spec sections 6 and 7, and no library file changed other than inserted export lines. The only items are three LOW observations where the spec is silent.
