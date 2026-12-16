# Independent verification: FEAT-008

| Field | Value |
|---|---|
| Verifier | independent-verifier (fresh context) |
| Date | 2026-12-16 |
| Git SHA / dirty | 88a3e4a / dirty (working tree) |
| Diff base | 88a3e4a (the brief's printed base 1682a61 is stale; the real diff is 3 tracked files plus untracked new files) |
| Inputs used | verifier-brief.md, spec, MANUAL.md, codebase, orchestrator V-01 record (read after my own run). **Not** the implementer report. |

## 1. Independently derived expectations
From the spec: perplexity = math.exp(loss/length), float or list of floats, ValueError naming `length`/`loss` for bad
types, bools, nan, nested lists; inf on overflow. The example: option defaults of section 4, run line / epoch line /
marker format, exit non-zero with a one-line stderr message before training for the section 9 cases, determinism per seed,
no writes. Planned probes: numpy/torch 0-d values, inf/-inf, huge ints, option edges (length 0, step 0, batch 0, validation
out of range, negative temperature/top-k, epochs 0, lr 0, long prompt, `--chars 0`, dropout), torch and auto modes,
git status after a run.

## 2. Acceptance-lock and test-audit results
- Lock check: OK for REFAC-004 to REFAC-010 and FEAT-001 to FEAT-008 (`scripts/check-acceptance-lock.sh`, all printed "lock OK"; FEAT-008: 13 files).
- Criteria with no real assertion: none found. AC-01 to AC-03 assert against math.exp and independently computed log-probabilities.
- Vacuous/skipped tests: only `pytest.importorskip('torch')` (torch is installed; torch cases ran).
- Eval/formal: none for this task.

## 3. Execution evidence
| Suite | Status | Exit | Counts as printed | Evidence log |
|---|---|---|---|---|
| acceptance FEAT-008 (incl. 6 slow) | PASSED | 0 | 97 passed in 1417.55s | .work/FEAT-008/evidence/20261216T110046Z-verifier-acceptance.log |
| unit | PASSED | 0 | 657 passed | .work/FEAT-008/evidence/20261216T105959Z-verifier-unit.log |
| integration | PASSED | 0 | 46 passed, 1 warning | .work/FEAT-008/evidence/20261216T110005Z-verifier-integration.log |
| regression (4 configurations) | PASSED | 0 | last count printed 671 passed, 4 warnings | .work/FEAT-008/evidence/20261216T110011Z-verifier-regression.log |
| verification (my gap tests) | FAILED | 1 | 3 failed, 31 passed | .work/FEAT-008/evidence/20261216T105936Z-verifier-verification.log |

Not run as a separate command: `verify-feature.sh` (its parts were run individually above). Skipped: none reported. Not executed: nothing else.

## 4. Acceptance criteria
| ID | Method | Observed | Evidence | Status |
|---|---|---|---|---|
| AC-01 | tested | passed in acceptance run; my probes: inf, -inf, numpy ints/floats, 0-d numpy and torch, Fraction OK | acceptance log; verification log | VERIFIED (see F-02 for huge ints) |
| AC-02 | tested | passed; extra: 1-d array, np.bool_, torch nan rejected | same | VERIFIED |
| AC-03 | tested | passed | acceptance log | VERIFIED |
| AC-04 | tested | passed (numpy/torch, manual/auto); my gap run: torch, auto, torch+auto all exit 0 with run/epoch/generated lines | acceptance log; verification log | VERIFIED |
| AC-05 | tested | passed | acceptance log | VERIFIED |
| AC-06 | tested | passed | acceptance log | VERIFIED |
| AC-07 | tested | passed; my V-01 run also reproduced the orchestrator's output exactly | acceptance log | VERIFIED |
| AC-08 | tested | passed (section 9 cases); one extra bad option see F-01 | acceptance log | VERIFIED |
| AC-09 | tested | passed; git status after my runs shows no files written | acceptance log; verification log | VERIFIED |
| AC-10 | tested | slow tests inside the 97 passed | acceptance log | VERIFIED |
| V-01 | manual run | below | below | VERIFIED |
| V-02 | reading | below | git status, git diff 88a3e4a | VERIFIED |
| V-03 | reading (optional) | example has a comment before each step; docs say "a perplexity of k is the uncertainty of a fair choice among k characters" and explain the summed loss | diff | VERIFIED |

### V-01 (my own run, numpy, default options)
Command: `cd examples/text/shakespeare && time OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MPLBACKEND=Agg ../../../.venv/bin/python shakespeare_gpt.py`; exit 0.
- Wall time: real 3m30.356s (user 13m46.936s). Load average before 10:52:42: 6.08 / 8.07 / 9.91; after 10:56:13: 5.88 / 7.16 / 9.19 (other loads from the machine were present).
- `shakespeare gpt: chars=200000 vocab=62 train_windows=22492 valid_windows=312 parameters=112190`
- epoch 1/5: train loss/token 2.4086 | valid loss/token 2.1589 | valid perplexity 8.66
- epoch 2/5: 1.8056 | 1.9005 | 6.69
- epoch 3/5: 1.6116 | 1.8028 | 6.07
- epoch 4/5: 1.5239 | 1.7836 | 5.95
- epoch 5/5: 1.4664 | 1.7535 | 5.77
- Generated: "ROMEO:\nBut his triban's the surfe way:\nThis you were spoke upon him as thither!\nGLOUCESTER:\nFaith by this tribune the nobles! Away,\nThe way kne that his the tribune as aptience in their\ncause, as the gods.\nLADY ANNE:\nYou are yet not their banisherr! The\nConspirators them taking..." (blank lines omitted; full text in scratchpad v01-out.txt).
- Unigram reference (f8common.unigram_loss_per_token on validation window targets, first 200000 chars, add-one): 3.3186.
- Pass conditions: 210 s < 600 s; last 1.7535 < first 2.1589; 1.7535 < 3.3186; 1.7535 < 2.0. All hold. Numbers are identical to `.work/FEAT-008/v01-orchestrator.txt` (276 s there).
- `git status --short` after the run lists no new file besides those in the task.

### V-02
`git status --short` and `git diff 88a3e4a`: tracked changes are `docs/source/ztlearn.utils.rst` (inserted lines), `ztlearn/utils/__init__.py` (3 inserted lines), `ztlearn/utils/tokenizer.py` (import math plus a function appended at the end; existing lines unchanged). New: the example, spec/lock, acceptance tests, one integration and one unit test, `.github/` (predates, excluded). No existing test file or existing example changed. Note: the tokenizer also gains a second public-looking helper `real_loss` (not in `__all__`).

## 5. Findings
| ID | Severity | AC | Expected | Observed | Reproduction |
|---|---|---|---|---|---|
| F-01 | MEDIUM | spec s4 ("an option with a bad value ... ends the run ... before training starts") | `--temperature -1` rejected before training | The run trains all epochs, then `generate` raises ValueError with a full traceback and exit 1 (no one-line message). Training time wasted. | `cd examples/text/shakespeare && ../../../.venv/bin/python shakespeare_gpt.py --chars 4000 --length 16 --embedding 16 --layers 1 --heads 2 --epochs 1 --temperature -1`; `tests/verification/FEAT-008/test_gaps.py::test_example_option_edges[extra16-late]` (log 20261216T105936Z-verifier-verification.log) |
| F-02 | LOW | spec s4 ("a result too large for a float is inf, not an error"), s9 | `perplexity(10**400)` is inf, `perplexity(-10**400)` is 0.0 | Python ints beyond float range raise `OverflowError` from `value / length` (uncaught; not a ValueError); ints between 1e308 and the limit also raise. | `.venv/bin/python -c "from ztlearn.utils import perplexity as p; p(10**400)"`; tests `test_huge_positive_int_is_inf`, `test_huge_negative_int_is_zero_not_inf` |
| F-03 | LOW | observation | `--batch-size 0` | Run line is printed, then a traceback from `fit` (exit 1, no epoch line). Section 9 does not list it. | `... --batch-size 0` |

Observations (spec leaves undefined, not failures): `--validation 1.5` is accepted (negative slice, trains on part of the text); `--top-k -5` is treated as no top-k; `--epochs 0` exits 0 and generates from the untrained model; `--lr 0` runs. `--length 0`, `--step 0`, `--heads 3`, `--chars 10` (prompt not in vocabulary), a missing text file, `--text ../x` and an unknown option all exit non-zero without an epoch line. A prompt longer than `--length`, `--top-k 0`, `--dropout 0.2`, `--temperature 0`, `--generate 0` and `--chars 0` with the short text all exit 0. No special-casing of test inputs was found in the production code or the example.

## 6. Application-level checks
Default example run on numpy (above); small runs on torch, auto, and torch+auto exit 0 with correct output structure; the example wrote nothing (git status compared before and after, test_example_writes_nothing passed).

## 7. Limitations
`verify-feature.sh` and `--e2e` were not run as such (suites run individually via scripts). Wall time depends on machine load. Torch/numpy numeric agreement of the example's printed numbers was not checked beyond the acceptance tests.

## 8. Verdict
**CONDITIONAL PASS.** Every MANDATORY criterion (AC-01 to AC-10, V-01, V-02) is verified with evidence: 97 acceptance tests pass, unit/integration/regression pass, all locks hold, the default run repeats the orchestrator's numbers and meets all V-01 bounds. Open items need human acceptance: F-01 (MEDIUM, a bad `--temperature` fails only after training with a traceback) and F-02/F-03 (LOW).
