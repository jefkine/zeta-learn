# Verification report: FEAT-003

Verifier: independent-verifier (fresh context, brief only). Base used: `97c1770`. Working tree dirty (uncommitted).

## Verdict: CONDITIONAL PASS

All MANDATORY criteria verified; two LOW findings and one note on V-01 need human acceptance.

## Locks
`scripts/check-acceptance-lock.sh` printed "lock OK" for REFAC-004 (35 files), REFAC-005, REFAC-006, REFAC-007, REFAC-008, REFAC-009, REFAC-010, FEAT-001, FEAT-002 and FEAT-003 (22 files). (Run in shell, no evidence log; `docs/specifications/FEAT-003.lock` is listed as the lock evidence in `.work/FEAT-003/evidence/summary.jsonl`.)

## Result buckets

| Bucket | Detail |
|---|---|
| Executed | acceptance FEAT-003 (535 tests incl. 9 slow), unit (467), integration (32), regression (545 numpy/manual, then 481 each for numpy auto, torch manual, torch auto), my verification tests (35) |
| Passed | acceptance 535, unit 467, integration 32, regression all four configurations |
| Failed | 4 of my 35 verification tests (finding F-01) |
| Skipped | none counted by runners |
| Not executed | `--e2e` (not relevant); `tests/acceptance/REFAC-*`, FEAT-001/002 run on their own were not run separately (run inside AC-14 slow tests) |
| Not verified | V-01 not re-measured by me (judged from the supplied raw files) |

## Per-criterion

| Criterion | Result | Evidence |
|---|---|---|
| AC-01 to AC-13 | Verified (acceptance run) | `.work/FEAT-003/evidence/20261214T045922Z-verifier-acceptance.log`: `535 passed in 1718.64s (0:28:38)` |
| AC-14 | Verified (the 6 slow tests are in the 535; unit/regression in four configurations) | same log; `20261214T052810Z-verifier-regression.log` ends `481 passed, 4 warnings in 5.00s`; unit `467 passed in 2.33s` (`20261214T052804Z-verifier-unit.log`); integration `32 passed in 1.24s` (`20261214T052807Z-verifier-integration.log`) |
| V-01 | Met (see below) | `.work/FEAT-003/evidence/v01/`, `v01-second/` |
| V-02 | Met | see below |
| V-03 | Met | see below |

Acceptance tests were audited by sampling; the criteria are asserted against independently computed references. No `skip`/`xfail` in the new unit test file.

## V-01 (ratio = best min new / best min base, `min_ms`)

| Bench | First set (5 rounds) | Second set (10 rounds) |
|---|---|---|
| cnn_8x8 | 1.0382 (28.54 / 29.63 ms) | 1.0278 (29.69 / 30.52) |
| cnn_28x28 | 1.0000 | 1.0049 |
| rnn | **1.0687** (4.77 / 5.10) | 0.9834 |
| gru | 1.0130 | 0.9997 |
| lstm | 0.9702 | 1.0004 |

One ratio, the rnn in the first set, exceeds 1.05. That set was taken under high machine load and the 5 ms benchmark is noise-sensitive; the repeat of 10 rounds gives 0.9834 for the same benchmark and no ratio above 1.028. The diff adds two activation classes and a registry entries to `activations.py` and two layers in `normalization.py`; none of the benchmarked models uses them, and the benchmark path (Dense, Conv, RNN, tanh/relu activations) is unchanged. Judgement: V-01 met; the first-set exceedance is attributed to noise, not shown by a re-measurement of mine.

## V-02
`git diff 97c1770 --stat`: changed library files are `ztlearn/activations.py`, `ztlearn/dl/layers/normalization.py`, `ztlearn/dl/layers/__init__.py`, `docs/source/ztlearn.dl.layers.rst` (all permitted); nothing under `ztlearn/backend/` or `ztlearn/autodiff/`. Existing test files changed: the four of section 7 only, each by added lines (REFAC-004: 2 lines; REFAC-006 `a6common.py`: 7 added, none removed; REFAC-006 `test_components.py`: the two lines gain the three names; REFAC-008: 1 added line). Lock files of REFAC-004/006/008 changed (the re-lock section 7 describes). New: spec, FEAT-003 lock and tests, one unit and one integration test file. `tests/unit/NUMPY_ONLY.md` unchanged and not needed (the new unit file does not use `numpy_only`). `.github/` untracked, predates task. No out-of-list change.

## V-03
Docstrings give the equations and cite Hendrycks and Gimpel 2016 (GELU), Elfwing 2017 and Ramachandran 2017 (SiLU), Ba 2016 (LayerNormalization), Zhang and Sennrich 2019 (RMSNorm), with URLs.

## My tests
`tests/verification/FEAT-003/test_gaps.py`: unknown-name message lists new names, swish name, float32 derivatives on [-1000, 1000] with divide/over/invalid errors raised, bad `eps` values, large offset 1e6 in float64, D=1, rebuild, frozen layer, zero row gradients, a float32 model with `Residual(LayerNormalization, Dense(silu), Dense)` and RMSNorm trained on numpy/torch in manual/auto (loss falls, unique names). Result: `4 failed, 31 passed` (`.work/FEAT-003/evidence/20261214T052802Z-verifier-verification.log`; also `20261214T050015Z-verifier-verification.log`). The `verify-feature.sh` summary therefore prints `RESULT: FAILED` only because of these 4 verifier tests; all implementation suites in it passed.

## Findings

| ID | Severity | Criterion | Expected / observed |
|---|---|---|---|
| F-01 | LOW | spec section 9 | "eps must be a number greater than 0". `LayerNormalization(eps = np.float32(1e-5))` and `eps = np.int64(1)` raise `ValueError` (`check_eps` accepts only builtin `int`/`float`; `np.float64` passes since it subclasses float). Locked tests only cover builtin ints/floats, so spec is ambiguous. Repro: `pytest tests/verification/FEAT-003 -k numpy_scalar_eps`. Accept or widen with `numbers.Real`. |
| F-02 | LOW | V-01 | First V-01 set shows rnn ratio 1.0687 above the 1.05 limit; second set is within limit. Needs human acceptance of the noise explanation. |

No CRITICAL, HIGH or MEDIUM findings. Not verifiable by me: GPU (out of scope); V-01 by own measurement.
