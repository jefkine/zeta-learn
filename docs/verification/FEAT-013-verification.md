# Verification report: FEAT-013 (KV cache for GPT.generate)

Verifier: independent-verifier (fresh context, input: verifier brief only). Base `60c0b41`, working tree dirty.

## Verdict: PASS

Every MANDATORY criterion has evidence; no open finding of any severity beyond two LOW notes.

## Acceptance lock
All 20 suites (REFAC-004..010, FEAT-001..013) report `lock OK` (FEAT-013: 23 files; FEAT-007: 30 files, re-locked for the section 7 change). Run after and before the suites; no change.

## Per-criterion results

| ID | Result | Kind | Evidence |
|---|---|---|---|
| AC-01 .. AC-12 | verified | tested | `tests/acceptance/FEAT-013` quick + slow: `669 passed in 2394.31s` (log `.work/FEAT-013/evidence/20261217T125359Z-verifier-acceptance.log`) |
| AC-13 (slow suites) | verified | tested | same run; the slow tests re-ran the earlier suites down to REFAC-006..010 (no failure) |
| V-01 | verified | manual | below |
| V-02 | verified | reading | below |
| FR-02/04/05 (extra) | verified | tested | own gap tests `103 passed` (log `.work/FEAT-013/evidence/20261217T125650Z-verifier-verification.log`; first run `49 failed` was a bug in my test helper (`B.randn` does not exist) and a fit test that did not reseed; fixed in the tests, not in the library: log `...125509Z-verifier-verification.log`) |

No criterion is formal or eval; nothing is "proved" here (decisions.py unchanged, FEAT-007 proofs run inside the suite chain).

Acceptance audit: assertions read as real (compare incremental against full pass, observe `forward` inputs, scan state). No skip/xfail found in the new unit file by the locked scan (passes).

## V-01 (manual, recorded)
`OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 .venv/bin/python benchmarks/gpt_generate.py`, load average before `1.43 7.05 9.45`, after `1.43 7.05 9.45` (machine idle for one-minute average; 5- and 15-minute averages still elevated from earlier work):
- run 1: without cache 450.6 ms, with cache 63.7 ms, ratio 7.07, tokens equal: True, exit 0
- run 2: without cache 433.7 ms, with cache 62.7 ms, ratio 6.92, tokens equal: True, exit 0

Orchestrator's run (`.work/FEAT-013/v01-orchestrator.txt`): 442.1/61.8 (7.16), 435.4/62.5 (6.96). Consistent. Pass condition (tokens equal, cached faster) met. Copy: `tests/verification/FEAT-013/v01-verifier.txt`. Note: the numbers were typed into that file by me from the printed output (the shell redirect was blocked by the role guard), not captured by a runner.

## V-02 (reading)
`git status --short` / `git diff 60c0b41`: changed library files are `multihead.py`, `positional.py`, `gpt.py` only; docs `.rst` x3; the FEAT-007 test change is one test, the argument comparison narrowed to the first four names (diff read: the only edits are the docstring and that assert), plus the FEAT-007 lock. New files: benchmark, FEAT-013 spec/tests, unit and integration tests. `decisions.py`, `base.py`, `block.py`, `functions.py`, `attention.py`, backend, autodiff, differentiation and the Shakespeare example are untouched. CLAUDE.md notes on the cache read and accurate. `.github/` untracked and out of scope. Diff reading found no hard-coded values, swallowed exceptions or placeholders. `generate` calls `context_start` once per step and keeps the `finally` that stops every started layer.

## Other suites
- unit: `788 passed` (`.work/FEAT-013/evidence/20261217T152350Z-verifier-unit.log`)
- integration: `68 passed, 1 warning` (`...152355Z-verifier-integration.log`)
- regression (script includes unit and integration): `810 passed, 4 warnings` (`...152402Z-verifier-regression.log`)
- The four-configuration runs of AC-13 happen inside the slow acceptance tests (passed above); I did not run them separately.

## My gap tests (`tests/verification/FEAT-013/test_gaps.py`, 103 tests, all passed)
Random cuts on a 40-position sequence, batch 3, heads 1/2/3/4, rotary on/off, numpy and torch, 1e-10 for outputs and attention weights; non-causal incremental vs full pass on the prefix; float32 within 1e-4 one position at a time; start twice, stop twice, rebuild turns mode off; gradients after a start/stop pair identical to a never-cached twin; batch-size change error keeps the cache and the layer continues correctly; backward error; both position layers (limits, error leaves `cached_length`); `generate` greedy against my own independent uncached loop for 6 configurations x numpy/torch x manual/auto x prompts 1,2,6,7,8,12 x new 0,1,2,6,11 (experts, tie, dropout, all positionals); sampling with `top_k` None/1/3/50 equal and the next generator draw equal; per-step logits in float64/float32; `use_cache` validation comes before other argument checks and before any `forward`; a layer raising in step 4 leaves no layer cached, and a later call is right; parameters, grads, prompt array unchanged, `fit` after `generate` equals a fresh model when reseeded; alternating cached/uncached calls; observed `forward` shapes (`(1,3),(1,1)...` then the full window); benchmark options, `--json`, bad choice exits 2, torch run.

## Findings

| ID | Severity | Criterion | Note |
|---|---|---|---|
| F-01 | LOW | spec section 4 | `cached_key`/`cached_value` are public-looking attributes and class attributes on `MultiHeadAttention` (not in the spec); harmless, cleared by `stop_cache`. |
| F-02 | LOW | V-01 | Load average before/after was identical to the second decimal, and the 5/15-minute averages were 7 to 9 because of earlier suite runs; the speed ratio (about 7) is far from any threshold so the verdict does not depend on it. |

No CRITICAL, HIGH or MEDIUM findings.

## Result buckets
- generated: 103 verifier tests plus the locked and implementer tests
- executed / passed: acceptance 669, verification 103, unit 788, integration 68, regression 810
- failed: 0 (the first verification run, 49, was my own test errors, corrected; log kept)
- skipped: 0 reported by runners (torch is installed; none of my tests skipped on torch)
- not executed: the four-configuration unit/regression runs outside the slow acceptance chain; `scripts/verify-feature.sh` as one call (its acceptance step is what I ran separately); `--e2e` (not applicable)
- manually verified: V-01 (two runs), V-02
- not verified: Nagini/formal (none required)
