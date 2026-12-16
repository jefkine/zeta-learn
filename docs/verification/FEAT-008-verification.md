# Verification report: FEAT-008 (cycle 2, after one remediation)

Verdict: **PASS**

Base: commit `88a3e4a`, working tree. Independent verifier; implementation report not read.
Evidence logs are under `.work/FEAT-008/evidence/` (tag `verifier`); V-01 files are under `tests/verification/FEAT-008/v01-cycle2/`.

## Acceptance lock
`scripts/check-acceptance-lock.sh` printed `lock OK` for REFAC-004 (35 files), REFAC-005, REFAC-006, REFAC-007, REFAC-008, REFAC-009, REFAC-010, FEAT-001 to FEAT-007 and FEAT-008 (13 files).

## Runs (buckets)

| Run | Result line | Log |
|---|---|---|
| verification (my tests: cycle-1 `test_gaps.py` plus new `test_cycle2.py`) | `53 passed in 29.08s` | `20261216T120339Z-verifier-verification.log` |
| unit | `657 passed in 2.57s` | `20261216T120411Z-verifier-unit.log` |
| integration | `46 passed, 1 warning in 8.41s` | `20261216T120416Z-verifier-integration.log` |
| regression (four configurations) | PASSED; last line of the numpy default configuration printed `679 passed, 4 warnings in 23.83s` | `20261216T120428Z-verifier-regression.log` |
| acceptance FEAT-008 (97 tests, includes the 6 slow ones) | `97 passed in 2488.47s (0:41:28)` | `20261216T120544Z-verifier-acceptance.log` |
| pre-fix regression run (orchestrator, for reproduction) | `8 failed, 749 passed` | `20261216T112607Z-run-regression.log` |

Failed: none. Skipped: none. Not executed: `--e2e` (no UI), the torch backend run of the example by me beyond the acceptance and integration suites (those ran it). Not verified: nothing required.

## Findings F-01 to F-03 (from cycle 1)

- **F-01 (`--temperature -1`): FIXED.** The example now exits non-zero, with one non-blank stderr line and no traceback, before the run line and before any epoch. Neighbours also rejected: `nan`, `NaN`, `inf`, `Infinity`, `-inf`, `-1e-9`, `--generate -1` and `-5`, `--batch-size 0`, `-1`, `-4`. Valid values still accepted and run to exit 0 with empty stderr: `--temperature 0`, `-0.0`, `1e-9`, `5`; `--batch-size 1`, `7`; `--top-k 0`, `1000`. (`test_cycle2.py`, log `20261216T120339Z`.)
- **F-02 (`perplexity(10**400)`): FIXED.** Gives `inf`; `-10**400` gives `0.0`; huge values inside a list and a tuple work; `Fraction` huge works; `perplexity(10**400, 10**400)` is `e`; overflow edges (709/710, -745/-746, 1e308) correct. Bool, None, str, nested list, nan (also inside a list) and bad `length` still give `ValueError`.
- **F-03 (`--batch-size 0` traceback): FIXED.** One-line error, no traceback, before training.
- **Do the regression tests reproduce the findings?** Yes. The pre-fix log `20261216T112607Z-run-regression.log` shows 8 failures, all in `tests/regression/test_feat008_remediation.py` (2 perplexity, 6 option cases); all 679 pass after the fix. Note the regression file asserts exactly one stderr line and no `epoch`/run line in stdout, which is the right condition.
- **New problems from the fix:** none found. Order of steps and output of a valid run are unchanged (V-01 numbers identical to the pre-remediation record).

## Criteria

| ID | Verdict | Evidence |
|---|---|---|
| AC-01 | Verified (tested) | acceptance log `...120544Z`, plus my edge tests |
| AC-02 | Verified | same |
| AC-03 | Verified | same |
| AC-04 | Verified (numpy/torch, manual/auto) | same, plus integration log |
| AC-05 | Verified | same |
| AC-06 | Verified | same |
| AC-07 | Verified | same |
| AC-08 | Verified; also my extra cases (F-01/F-03 neighbours) | same, `...120339Z` |
| AC-09 | Verified | same |
| AC-10 | Verified: the six slow tests passed within the 97 | same; regression log `...120428Z` |
| V-01 | PASS | below |
| V-02 | PASS | below |
| V-03 | PASS (optional) | below |

No criterion is `formal` or `eval`; all are tested, none proved.

### V-01 (my repeat of the default run, after the remediation)
Command: `cd examples/text/shakespeare && time OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MPLBACKEND=Agg ../../../.venv/bin/python shakespeare_gpt.py`. Files: `tests/verification/FEAT-008/v01-cycle2/v01.txt`, `v01.out`, `v01.err` (empty, 0 bytes).
- Wall time: real 2m56.597s (176.6 s; limit 600 s). Exit 0.
- `uptime` before: load average 3.15, 7.61, 7.89 (12:00:13). After: load average 5.39, 6.48, 7.39 (12:03:10). Other heavy runs of mine were not in progress.
- Run line: `shakespeare gpt: chars=200000 vocab=62 train_windows=22492 valid_windows=312 parameters=112190`
- Epochs (train / valid loss per token / valid perplexity): 1: 2.4086 / 2.1589 / 8.66; 2: 1.8056 / 1.9005 / 6.69; 3: 1.6116 / 1.8028 / 6.07; 4: 1.5239 / 1.7836 / 5.95; 5: 1.4664 / 1.7535 / 5.77.
- Generated text begins `ROMEO:\nBut his triban's the surfe way:` and ends `...Conspirators them taing termiss own thee, and wort`; Shakespeare-like at character level.
- Unigram reference, computed by me with `f8common.unigram_loss_per_token` on the validation window targets: 3.3186.
- Conditions: last 1.7535 < first 2.1589; 1.7535 < 3.3186; 1.7535 < 2.0; time under 10 minutes. All met.
- Comparison with the pre-remediation record `.work/FEAT-008/v01-orchestrator.txt`: run line, all five epoch lines and the generated text are identical (the earlier record had blank lines filtered; ours shows them). Wall time 176.6 s against 276 s earlier (the load differed).
- `git status` after the run shows no new file from the example.

### V-02 (reading)
`git diff 88a3e4a`: only `docs/source/ztlearn.utils.rst` (14 lines added), `ztlearn/utils/__init__.py` (2 lines inserted) and `ztlearn/utils/tokenizer.py` (an `import math` line inserted at the top, then the new code appended at the end; no existing line altered). New untracked files are the example, the FEAT-008 spec, lock and acceptance suite, and new unit, integration and regression tests. No existing test file changed; no `skip`/`xfail` in `tests/unit`. `.github/` is untracked, predates the task, and is excluded. Backend `__all__` lists unchanged (AC-09 passed).

### V-03 (reading, optional)
The example has a short comment for each of the five steps; the docs state that a perplexity of k is the uncertainty of a fair choice among k characters and that `fit` reports a sum over the positions. Met.

## Findings

| ID | Severity | Description |
|---|---|---|
| N-01 | LOW | `tokenizer.py` gains a second module-level function, `real_loss`, not named in the spec; it is not exported from `ztlearn.utils`. Harmless; spec section 6 says "the new function only". |
| N-02 | LOW | Negative `--top-k` is silently treated as "no top-k" (`top_k > 0` test). The spec does not define it and no test covers it; not a failure. |

No CRITICAL, HIGH or MEDIUM findings.

## Limits of this verification
- The default-run numbers come from a single run on one machine at the load shown; the model is seeded and the numbers matched the earlier record exactly.
- Statements of AC-01 to AC-10 rest on the locked tests (I audited their size and the pass in log `...120544Z`; I did not re-audit every assertion this cycle beyond the cycle-1 audit and my own gap tests).
- The viewing of the example's output on the torch backend was by the acceptance and integration suites only.
