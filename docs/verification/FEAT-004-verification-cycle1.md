# Verification report: FEAT-004

Verdict: **CONDITIONAL PASS**

## Evidence (all under .work/FEAT-004/evidence/, tag verifier)

| Suite | Printed result | Log |
|---|---|---|
| lock check, 11 locks | `[FEAT-004] lock OK (24 files)`; all earlier locks OK | (script output) |
| acceptance FEAT-004 (incl. 9 slow) | `2072 passed in 1490.13s (0:24:50)` | 20261214T073548Z-verifier-acceptance.log |
| verification (my gap tests) | `43 passed in 0.52s` | 20261214T080042Z-verifier-verification.log |
| unit | `530 passed in 2.53s` | 20261214T080043Z-verifier-unit.log |
| integration | `35 passed in 1.26s` | 20261214T080047Z-verifier-integration.log |
| regression (4 configs) | `611 passed`, `544 passed`, `544 passed`, `544 passed` | 20261214T080049Z-verifier-regression.log |

Earlier gap run (1 failure was a bug in my test, name 'mae' not in registry; fixed): 20261214T073544Z-verifier-verification.log.

## Criteria

| ID | Result | Basis |
|---|---|---|
| AC-01 to AC-16 | verified (tested) | acceptance log above |
| AC-17 | verified (tested) | slow tests ran in the acceptance run above |
| V-01 | verified, narrow margin | see below |
| V-02 | verified by reading | diff vs 30df9ec: changes confined to section 6 files; the three section 7 files gained two inserted lines each; test_objective_gradients.py gained only sparse_pair and one CASES row |
| V-03 | verified by reading | docstring has equations, "LOGITS ... must not end in a softmax", and reduction |

## V-01 (best min new / best min base, limit 1.05, 10 alternating rounds)

| bench | orchestrator set | verifier set |
|---|---|---|
| cnn_28x28 | 1.0137 | 1.0038 |
| cnn_8x8 | 1.0172 | 1.0460 |
| gru | 0.9828 | 1.0481 |
| lstm | 0.9732 | 0.9590 |
| rnn | 1.0078 | 1.0044 |

Load: orchestrator before 1.45, after 3.33 (load files). Verifier before 1.85, after 4.32 (tests/verification/FEAT-004/v01-verifier/load-*.txt, load-rounds.txt); files in that directory. Verifier cnn_8x8 and gru are close to the limit on a slightly loaded machine; the benchmarks do not exercise the new code, so this is likely noise, but the margin is thin.

## Findings

- F-01 LOW (V-02): ztlearn/objectives.py has whitespace-only realignment of continuation lines in HellingerDistance and HuberLoss, unrelated to the task and outside spec scope. No behaviour change (unit, regression and AC-15 pass).
- F-02 observation: a non-whole float label (1.7) is truncated to 1 silently (unspecified by spec).
- F-03 observation: order of ValueError vs IndexError when both apply is shape check first (shape validated before range).

## Gap tests (tests/verification/FEAT-004/test_gaps.py), all passed

Label dtypes int8 to uint16, float16/32/64, bool; 3-D shapes with T or C of 1; C=1 gives zero loss and gradient; errors from forward, backward and accuracy (negative, equal to C, 10**12, wrong shape, scalar); uint64 label above int64 max still raises; inputs not modified; auto-mode tape gradient equals manual at logits clipped to +-1000 with no warnings; float32 extreme logits keep dtype and stay finite; existing objectives (mse, cce, huber) still receive float labels; recompile switches label_dtype; fit with shuffle, validation and a small last batch; unknown-name message lists new names. No special-casing of test inputs found in the diff.

## Result buckets

Executed and passed: all rows above. Failed: none (apart from the fixed test bug). Skipped: none. Not executed: none. Not verified: the CLAUDE.md change has no committed base; I read it and judged it adequate (lines 92 and 94). Torch-specific acceptance (AC-06) ran only if torch was importable; it is installed in the venv, and the log shows no skips.
