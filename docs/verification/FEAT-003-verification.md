# Verification report: FEAT-003 (cycle 2)

Verifier: independent-verifier, fresh context, brief only. Base `97c1770`, working tree uncommitted. Evidence tag `verifier2`.

## Verdict: CONDITIONAL PASS

All MANDATORY criteria are verified. One LOW finding (V-01 first orchestrator set) and observations remain; see Findings.

## Locks
`scripts/check-acceptance-lock.sh` printed `lock OK` for REFAC-004 (35 files), REFAC-005 (6), REFAC-006 (10), REFAC-007 (10), REFAC-008 (13), REFAC-009 (8), REFAC-010 (15), FEAT-001 (18), FEAT-002 (18), FEAT-003 (22). `verify-feature.sh` also ran the FEAT-003 lock check: PASSED (`docs/specifications/FEAT-003.lock`).

## Suites (all through `TASK=FEAT-003 EVIDENCE_TAG=verifier2 scripts/verify-feature.sh FEAT-003`, `RESULT: PASSED`)

| Suite | Printed result line | Log |
|---|---|---|
| acceptance (535 tests, incl. 9 slow, full run, one pytest process for FEAT-003) | `535 passed in 1995.75s (0:33:15)` | `.work/FEAT-003/evidence/20261214T055050Z-verifier2-acceptance.log` |
| verification (previous verifier's `test_gaps.py` + my `test_cycle2.py`) | `143 passed in 2.53s` | `.work/FEAT-003/evidence/20261214T062408Z-verifier2-verification.log` |
| unit | `505 passed in 2.52s` | `.work/FEAT-003/evidence/20261214T062411Z-verifier2-unit.log` |
| integration | `32 passed in 1.28s` | `.work/FEAT-003/evidence/20261214T062414Z-verifier2-integration.log` |
| regression (script: regression + unit + integration) | `519 passed, 4 warnings in 8.75s` | `.work/FEAT-003/evidence/20261214T062417Z-verifier2-regression.log` |

Buckets: executed and passed as above; failed 0; skipped 0 reported by the runners; not executed: `--e2e` (not relevant), the REFAC-004..010, FEAT-001, FEAT-002 suites on their own (they ran inside the AC-14 slow tests of FEAT-003 only); not verified: GPU (out of scope), the four-configuration (torch / auto) unit and regression runs outside the AC-14 slow tests (those are inside the 535).

## Per-criterion

| Criterion | Result | Evidence |
|---|---|---|
| AC-01 to AC-14 | Verified | acceptance log above (535 passed, including the 9 slow tests that cover AC-13 and AC-14) |
| V-01 | Met on the second orchestrator set and on my own measurement; first set has one ratio over the limit (F-01 below) | see V-01 |
| V-02 | Met | see V-02 |
| V-03 (optional) | Met | see V-03 |

## F-01 recheck: the `eps` change

Code (`ztlearn/dl/layers/normalization.py`, `check_eps`): rejects `bool` and anything that is not a `numbers.Real`; converts with `float()` (an `OverflowError` becomes `inf`); accepts only `0 < value < inf`; stores a Python float. It is a general type-class and value rule; it holds no test literal. My tests (`tests/verification/FEAT-003/test_cycle2.py`, 108 cases of the 143) confirm:

- Accepted: builtin int/float, `np.float16/32/64`, `np.longdouble`, `np.int8/int64/uint16`, `Fraction`, tiny values (`5e-324`). `layer.eps` is a Python float equal to `float(eps)`. A numpy scalar `eps` does not change the dtype of the result (float32 and float64), and trains in manual and auto mode.
- Rejected (`ValueError`): 0, -0.0, negatives, NaN, `-inf`, str, None, list, tuple, dict, bytes, `True`, `False`, `np.bool_(True/False)`, `Decimal`, complex, `object()`, numpy 0-d and 1-d arrays, numpy zero and negative scalars. This covers everything of spec section 9 and the interpretations in section 15.
- Observations on unspecified inputs: `float('inf')` is now rejected (spec: "a number greater than 0"; section 15 says `inf` is not tested); numpy bool scalars are rejected (consistent with "a bool is not accepted"); `Decimal` is rejected, `Fraction` accepted; `eps` is stored as `float`, so an int `eps` reads back as float. `LayerNormalization1D` still takes any `eps` unvalidated (unchanged, as the spec says).
- Nothing else changed in the layers' arithmetic: the diff of `normalization.py` is the added `import numbers`, `check_eps` and the two classes.

## F-02 recheck: V-01 (ratio = best `min_ms` new / best `min_ms` base)

| Bench | Orchestrator set 1 (`v01/`, 5 rounds, high load) | Orchestrator set 2 (`v01-second/`, 10 rounds) | Mine (`tests/verification/FEAT-003/v01-verifier/`, 6 alternating rounds) |
|---|---|---|---|
| cnn_8x8 | 1.0382 | 1.0278 | 1.0383 |
| cnn_28x28 | 1.0000 | 1.0049 | 0.9357 |
| rnn | **1.0687 (over 1.05)** | 0.9834 | 0.9863 |
| gru | 1.0130 | 0.9997 | 0.9330 |
| lstm | 0.9702 | 1.0004 | 1.0339 |

Computed by `tests/verification/FEAT-003/v01_ratio.py`. Mine: `OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4`, baseline in a detached worktree at `97c1770` (removed afterwards), no suite running, load average 1.57 before and 3.87 after. Deviation: a role hook refused creating `.work/FEAT-003/evidence/v01-verifier/`, so my JSON files are in `tests/verification/FEAT-003/v01-verifier/` (not produced by a `scripts/` runner; they are raw output of `benchmarks/*.py --json`). Only my measurement postdates the F-01 change; the F-01 change only touched `check_eps`, which no benchmark calls. All of my ratios and set 2 are within 1.05; set 1 rnn exceeds it and was taken under heavy load; both repeats show it to be noise. The benchmarked path (Dense, Conv, RNN/GRU/LSTM, tanh/relu) contains no changed code.

## V-02
`git diff 97c1770` changes: `ztlearn/activations.py`, `ztlearn/dl/layers/normalization.py`, `ztlearn/dl/layers/__init__.py`, `docs/source/ztlearn.dl.layers.rst` (all in section 6), the three locks REFAC-004/006/008 (re-lock section 7 describes), and the four test files of section 7. Those four only gain lines: REFAC-004 +2 cases; REFAC-006 `a6common.py` +7 (helper and two configurations, import statement untouched); REFAC-006 `test_components.py` two lines gain the three names; REFAC-008 +1 line (`ACT_NAMES` extended). Nothing under `ztlearn/backend/` or `ztlearn/autodiff/`. New untracked: spec, lock, acceptance suite, `tests/unit/test_feat003_gelu_silu_norms.py` (no `skip`/`xfail`, no `numpy_only`, so `NUMPY_ONLY.md` correctly unchanged), `tests/integration/test_feat003_torch.py`, verification files. `.github/` ignored as told. Met.

## V-03
Docstrings contain the equations of section 4 and URLs: GELU (Hendrycks and Gimpel 2016), SiLU (Elfwing 2017 and Ramachandran 2017), LayerNormalization (Ba 2016), RMSNorm (Zhang and Sennrich 2019). Met.

## Findings

| ID | Severity | Criterion | Description |
|---|---|---|---|
| F-01 (cycle 1) | closed | spec section 9 | numpy real scalar `eps` now accepted; all required rejections hold; nothing else introduced (see recheck). |
| F-02 | LOW | V-01 | Orchestrator set 1 has rnn at 1.0687 (limit 1.05). Set 2 (10 rounds) and my 6 rounds are within the limit for all five benchmarks (max 1.0383). Needs human acceptance of the noise explanation; not a defect of the code, which does not touch the benchmarked path. |
| F-03 | LOW (observation) | spec section 9 | `inf` and `Decimal` are rejected, `Fraction` accepted; unspecified, recorded only. |

No CRITICAL, HIGH or MEDIUM findings. My own V-01 JSON could not be written under `.work/` (hook), noted above.
