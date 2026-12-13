# Independent verification: REFAC-010

| Field | Value |
|---|---|
| Verifier | independent-verifier (fresh context) |
| Date | 2026-12-13 |
| Git SHA / dirty | e2a2e47 / dirty |
| Diff base | e2a2e47 |
| Inputs used | verifier-brief.md, spec, codebase. Not the implementer report. |

## 1. Independently derived expectations
Sigmoid must match the old formula to 1e-15 for all finite inputs without warnings. Recurrent layers must give the same outputs and gradients as e2a2e47 for any configuration, not only the recorded ones. These include other activations, odd sizes, and truncation below, at and above the step count. Truncated BPTT must keep its meaning, and the backward pass must not recompute activations. The scope must stay inside spec section 6.

## 2. Acceptance-lock and test-audit results
- Lock check: `[REFAC-010] lock OK (15 files)`. REFAC-007 lock OK (10 files).
- The REFAC-007 `test_recorded.py` change matches spec section 7. Only the LSTM kind is tolerant (1e-9 relative plus 1e-9 absolute). The MLP and CNN stay exact. The recorded data file is unchanged.
- I did not read every acceptance test line by line. Their names, the spec's description of them, and the full pass are my basis. I found no skip or xfail in the executed runs.

## 3. Execution evidence
| Suite | Status | Exit | Counts as printed | Evidence log |
|---|---|---|---|---|
| acceptance REFAC-010 (includes slow suites AC-15/16) | PASSED | 0 | 198 passed in 1608s | .work/REFAC-010/evidence/20261213T091752Z-verifier-acceptance.log |
| verification (my tests) | PASSED | 0 | 3 passed | .work/REFAC-010/evidence/20261213T094443Z-verifier-verification.log |
| unit | PASSED | 0 | not read | .work/REFAC-010/evidence/20261213T094444Z-verifier-unit.log |
| integration | PASSED | 0 | not read | .work/REFAC-010/evidence/20261213T094446Z-verifier-integration.log |
| regression | PASSED | 0 | 431 passed | .work/REFAC-010/evidence/20261213T094448Z-verifier-regression.log |

## 4. Acceptance criteria
| ID | Method | Observed | Status |
|---|---|---|---|
| AC-01 to AC-17 | tested (locked acceptance suite) | 198 passed, none skipped | VERIFIED |
| AC-03/AC-08 extra | tested, my differential run against an extracted e2a2e47 tree | 72 random configs (RNN with tanh, relu, sigmoid and softmax and truncation 1, 2, 3, 12 and 40; GRU; LSTM; sizes include 1 step, hidden 1, hidden above or below input) gave outputs, input gradients and all parameter gradients within rtol 1e-9 and atol 1e-11. None differed. | VERIFIED |
| AC-01/02 extra | tested, `tests/verification/REFAC-010/test_gap_sigmoid.py` | inf, -inf, nan, -0.0 and integer input match the old form. Fuzz at scales 1e-8 to 1e4 stays within 1e-15 of the old form under raised numpy errors. float32 is kept. | VERIFIED |
| AC-13 extra | manual | `rnn_batch.py` runs under `-W error::RuntimeWarning` and prints one line per layer. `--layer nope` exits 2. | VERIFIED |
| V-01 | not measured by me | Orchestrator measurement. My single run (4 threads, defaults, 5 repeats) gave rnn min 8.4 ms, gru 13.6 ms, lstm 14.6 ms. These are not ratios against the old tree. | UNVERIFIED (out of my scope) |
| V-02 | reading | See finding F-01. | see below |
| V-03 | reading | Docstring equations are kept. The batched steps carry comments that explain how they differ from the per-step equations. | OK |

## 5. Findings
| ID | Severity | AC | Expected | Observed | Reproduction |
|---|---|---|---|---|---|
| F-01 | LOW | V-02 | Changed files stay within spec section 6. | `.github/CODEOWNERS` and `.github/workflows/verify.yml` are new untracked files. They are CI and governance files that section 6 does not list. Both still hold placeholders (`@your-handle`). The workflow triggers on `main` while the repo's main branch is `master`. They look unrelated to REFAC-010. | `git status --short` |
| F-02 | LOW | none | Private per-step attributes are named as before. | GRU and LSTM no longer have `z`, `update_in`, `reset_in`, `forget_in`, `output_in`, `cell_tilde_in`, `z_tilde`, `update`, `reset`, `input` and `output` as separate attributes. They were merged into `gates`, `gates_in`, `pre_acts` and similar. No reader outside the layers was found by grep, and the suites pass. Section 4.2 allows this. | `grep -rn` |
| F-03 | INFO | none | The spec records `auto` mode not truncating RNN BPTT (section 15). This is a known and unchanged difference. | none | none |

## 6. Application-level checks
I exercised the layers through their public forward and backward API, and the benchmark CLI. I did not check speed ratios (V-01). The `examples/sequences` scripts ran as part of AC-16 inside the acceptance run, which passed.

## 7. Limitations
Torch and `auto`-mode equivalence rest on the locked acceptance tests only. I did not independently diff torch against the old tree. V-01 speed targets were not verified by me. I did not read the unit and integration run counts.

## 8. Verdict
**CONDITIONAL PASS.** Every MANDATORY acceptance criterion is verified by the passing 198-test acceptance run, including the slow suites. My own differential test against e2a2e47 found no numerical difference across 72 configurations beyond the acceptance tests' coverage. Remaining issues are low severity (F-01 out-of-scope `.github` files, F-02 renamed private attributes). V-01 needs the orchestrator's speed measurement.
