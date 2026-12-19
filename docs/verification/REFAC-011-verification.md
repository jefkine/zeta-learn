# Verification report: REFAC-011

Verdict: **PASS**

Verifier: independent-verifier, fresh context, input was only the brief. Base `6b19be5`, working tree.

## Evidence
| Item | Result | Log |
|---|---|---|
| Lock | `[REFAC-011] lock OK (16 files)`; `--all` OK except REFAC-001..003 `LOCK MISSING` (pre-existing: those folders hold no tests) | check-acceptance-lock.sh |
| Acceptance (AC-01..AC-08, incl. slow subprocess suites) | `111 passed in 697.33s` | `.work/REFAC-011/evidence/20261219T133254Z-verifier-acceptance.log` |
| Unit | `841 passed` | `.work/REFAC-011/evidence/20261219T134444Z-verifier-unit.log` |
| Integration | `76 passed, 1 warning` | `.work/REFAC-011/evidence/20261219T134452Z-verifier-integration.log` |
| Regression | `863 passed, 4 warnings` | `.work/REFAC-011/evidence/20261219T134457Z-verifier-regression.log` |
| Verifier gap tests | `6 passed` | `.work/REFAC-011/evidence/20261219T134643Z-verifier-verification.log` |

Buckets: executed 5 runs; failed 0; skipped 0; not executed: `tests/test_conv_pool.py` as a separate run (covered only as a subprocess inside AC-08), `verify-feature.sh` as a single wrapper (suites run individually); FEAT-016 suite deliberately not run (out of scope).

## Criteria
| ID | Status | Basis |
|---|---|---|
| AC-01 | verified | acceptance log (stored tokens and next draw, numpy) |
| AC-02 | verified | acceptance log |
| AC-03 | verified | acceptance log (torch installed; ran) |
| AC-04 | verified | acceptance log |
| AC-05 | verified | acceptance log |
| AC-06 | verified | acceptance log; diff read: `gpt.py` differs only in two import lines and the bodies of `greedy` and `sample`; `choice.py` gains `sample_kept`; `top_k_count` still called in both files; only `choice.py`, `gpt.py` and the `.rst` sentence differ in `ztlearn/` and docs |
| AC-07 | verified | acceptance log |
| AC-08 | verified | acceptance log |
| V-01 (desirable) | met on this machine | below |

## Own gap tests (`tests/verification/REFAC-011/`)
`scen.py` runs about 400 `generate` scenarios per backend setting (learned, rotary, experts, tied; temperature 0, 0.3, 1, 5, 1e-6; `top_k` None, 1, 2, 7, 50; cache on and off; batch 1 and 3), direct `greedy`/`sample` calls on tied logits (including all-equal rows) and `translate` (greedy and sampled). It prints tokens and the next backend draw. `test_vs_base.py` runs it under the base tree (a copy of `6b19be5`'s `ztlearn/`, byte-compared with `git archive` of the commit) and under the working tree, and requires equal output. Settings: numpy manual float64, numpy manual float32, numpy auto float64, torch manual float64, torch auto float32. All equal (tokens and generator state). The first run of these tests was invalid (my `-I` flag ignored PYTHONPATH, so both runs used the working tree); I fixed that and added a check that the two trees resolve to different folders (`test_trees_distinct` passes). Sampled-output variety is limited for tied logits (2 distinct outcomes), which is a weakness of that part; the model-level scenarios vary widely.

## V-01 (3 alternating runs, 4 threads, one machine, one day)
Uncached / cached ms, before then after: run 1 429.4/59.0 vs 427.5/59.7; run 2 426.7/59.4 vs 411.6/59.2; run 3 433.7/61.0 vs 427.2/60.7. Best before 426.7/59.0, best after 411.6/59.2: within 5% (after is not slower). Each run printed `tokens equal: True`. The "before" tree was a plain folder, not a git worktree (see note), confirmed identical to `6b19be5` for `ztlearn/` and `benchmarks/gpt_generate.py`. Noise is about 2 to 3%, so this shows no regression of 5% or more, not equality.

## Findings
- F-01 LOW: the spec section 15 says unreleased changes are recorded under `### Unreleased` in `CHANGELOG.md`; `CHANGELOG.md` is unchanged. No acceptance criterion requires it.
- F-02 INFO: REFAC-001..003 locks are missing (pre-existing, no test files).
- F-03 INFO: the scratchpad base folder was not created by `git worktree add` (a pre-existing folder blocked it), so no worktree needed removal. I accidentally extracted a second copy of `ztlearn/` into the scratchpad root; it is outside the repository and harmless. The role guard refused my attempt to delete it.

No CRITICAL, HIGH or MEDIUM findings. Not verified: behaviour on GPU (out of scope); wording of the `.rst` sentence (read, reads correctly, no test pins it).
