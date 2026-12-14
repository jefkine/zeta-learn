# Independent verification: FEAT-005

| Field | Value |
|---|---|
| Verifier | independent-verifier (fresh context) |
| Date | 2026-12-14 |
| Git SHA / dirty | 699b9b8, dirty (uncommitted working tree, branch feat-005-attention) |
| Diff base | 699b9b8 |
| Inputs used | verifier-brief.md, spec, codebase. **Not** the implementer report. |

## 1. Independently derived expectations
Written from the spec before reading the diff. Dense: rank 2..5 forward equals x@W+b; backward equals row-flattened closed form; 2-D path bit-identical; output_shape = input_shape[:-1]+(units,); batch 1 and T=1 work; a 2-D pass after a 3-D pass uses the current input. Attention: masked softmax rows sum to 1, masked entries exactly 0, T=1 gives weights 1, units != D inside Residual must fail clearly, num_heads == D and D == 1 work with finite-difference-correct gradients, long sequences stay finite, float32 at scores x1000 is finite and warning-free with float32 weights, auto equals manual gradients at extreme scores on both backends, attention_weights is not shared mutable state, a layer rebuilt with another D or reused in a second model behaves, unspecified arguments (`units = 4.0`, `num_heads = True`) are reported as observations, and nothing special-cases test inputs.

## 2. Acceptance-lock and test-audit results
- Lock check (scripts/check-acceptance-lock.sh): FEAT-005 `lock OK (23 files)`; REFAC-004 (35), REFAC-005 (6), REFAC-006 (10), REFAC-007 (10), REFAC-008 (13), REFAC-009 (8), REFAC-010 (15), FEAT-001 (18), FEAT-002 (18), FEAT-003 (22), FEAT-004 (24): all `lock OK`. The REFAC-004 and REFAC-006 locks show as modified; that is the section 7 re-lock approved in the spec. The runner also recorded acceptance-lock PASSED (`docs/specifications/FEAT-005.lock`).
- Audit of the acceptance tests: the only occurrences of `skip`/`xfail` are one each in `f5common.py` and `test_suites.py` (the former is the torch availability helper; I did not find an `xfail` marker or skip marker on a criterion). 600 tests collected and passed. I did not audit every test line; I relied on the independent gap tests below and the diff reading for substance.
- No eval or formal criteria in this task.

## 3. Execution evidence
| Suite | Status | Exit | Counts as printed | Evidence log |
|---|---|---|---|---|
| acceptance-lock | PASSED | 0 | `[FEAT-005] lock OK (23 files)` | docs/specifications/FEAT-005.lock (summary.jsonl) |
| acceptance (tests/acceptance/FEAT-005, incl. 8 slow) | PASSED | 0 | `600 passed in 2317.38s (0:38:37)` | .work/FEAT-005/evidence/20261214T113033Z-verifier-acceptance.log |
| verification (my gap tests) | FAILED | 1 | `1 failed, 37 passed in 1.39s` | .work/FEAT-005/evidence/20261214T120913Z-verifier-verification.log |
| unit | PASSED | 0 | `588 passed in 2.59s` | .work/FEAT-005/evidence/20261214T120915Z-verifier-unit.log |
| integration | PASSED | 0 | `39 passed in 1.31s` | .work/FEAT-005/evidence/20261214T120919Z-verifier-integration.log |
| regression (4 configs + integration + conv_pool) | PASSED | 0 | `673 passed, 4 warnings in 4.38s`; numpy auto `602 passed in 2.79s`; torch manual `602 passed, 4 warnings in 8.77s`; torch auto `602 passed, 4 warnings in 7.33s` | .work/FEAT-005/evidence/20261214T120921Z-verifier-regression.log |

Buckets: executed 5 suites plus lock checks; failed 1 (my gap test, a finding, see F-01); skipped 0; not executed: earlier acceptance suites were not run individually by me (the slow tests inside FEAT-005 AC-16 re-ran them, and passed); not verified: V-01 under the required load condition (see section 4).

## 4. Acceptance criteria
| ID | Method | Observed | Evidence | Status |
|---|---|---|---|---|
| AC-01 to AC-15 | tested (locked acceptance tests) | all 600 FEAT-005 acceptance tests pass | verifier-acceptance.log | VERIFIED |
| AC-16 (slow, suites in four configurations) | tested | passed inside the 600 | verifier-acceptance.log; unit/integration/regression logs | VERIFIED |
| V-01 speed | measured, repeated | see below | tests/verification/FEAT-005/v01-verifier*/ | NOT CLEANLY VERIFIED: load condition not met |
| V-02 confined changes | read the diff | `git diff 699b9b8 --check` clean; core.py changes only in `Dense` (output_shape, kernel shape, backward delegating rank>2 to new `backward_rows`; 2-D lines kept verbatim; no whitespace-only edits); REFAC-004 and REFAC-006 files changed by inserted lines only (3 each; verified in the diff); no other existing test file changed; other tracked changes are `__init__.py`, rst files, locks (section 7) | git diff | VERIFIED |
| V-03 docstrings (optional) | read | both classes give the equations, explain the causal mask, cite Vaswani et al. 2017 with URL | attention.py, multihead.py | VERIFIED |

### V-01 numbers (best min new / best min base, numpy, manual, 4 threads)
| Benchmark | Orchestrator (10 rounds) | Verifier set 1 (10 rounds) | Verifier set 2 (20 rounds) |
|---|---|---|---|
| cnn_28x28 | 0.9974 | 0.9949 | 1.0040 |
| cnn_8x8 | 0.9924 | 1.0180 | 0.9800 |
| gru | 0.9803 | 0.9268 | 1.0347 |
| lstm | 1.0296 | 1.0574 (OVER 1.05) | 1.0145 |
| rnn | 1.0188 | 0.9967 | 1.0160 |

Load: orchestrator before 0.88, rounds 1.79 to 3.99, after 3.99 (self-induced by the 4-thread benchmarks). Set 1 (`tests/verification/FEAT-005/v01-verifier/`): 1-minute load 0.96 when polled and 1.11 at start (`uptime` before 1.11), rounds 1.47 to 3.62 (`load-rounds.txt`), after 3.44. Set 2 (`v01-verifier2/`): load never fell below about 1.4 to 2.3 on this machine (other processes), start 2.29, rounds up to 5.27, after 5.08. So the "below 1.0 at start" condition was not met for set 2 and only marginally missed for set 1. The CNN benchmarks, which exercise the changed `Dense`, are within 1.02 in every set. The one value over the limit (lstm 1.0574, set 1) is on a path (LSTM) that the diff does not touch and the 20-round set gives 1.0145; I read it as noise, but I cannot claim a clean pass under the stated protocol.

## 5. Findings
| ID | Severity | AC | Expected | Observed | Reproduction |
|---|---|---|---|---|---|
| F-01 | LOW | FR-07, AC-09 | `attention_weights` is a plain array kept for inspection; a caller changing it should not alter the next `backward` | on numpy, `attention_weights = B.detach(self.weights)` is the same array `backward` uses; `layer.attention_weights[...] = 0` then `backward` returns all-zero input gradient silently | `tests/verification/FEAT-005/test_gaps.py::test_attention_weights_mutation_aliasing`; log 20261214T120913Z-verifier-verification.log |
| F-02 | LOW | V-01 | measurement under load < 1.0 | the machine had background load of 1.4 to 2.3 when idle; verifier set 1 lstm ratio 1.0574 | v01-verifier*/ files, `python tests/verification/FEAT-003/v01_ratio.py <dir>` |
| O-01 | observation | spec section 15 | unspecified arguments | `Attention(units = 4.0)` and `MultiHeadAttention(2.0)` raise ValueError; `MultiHeadAttention(True)` raises ValueError; `units = np.int64(4)` is accepted | scratch run, no log |

Checked and found correct (passing gap tests, log 20261214T120913Z-verifier-verification.log): Dense on rank 5, batch of 1, T = 1, 2-D pass after a 3-D pass; `Residual(Attention(units = 4))` over D = 8 fails at `add` with a clear ValueError (shape of chain differs from input); num_heads = D, D = 1, a 600-long causal sequence (rows sum to 1, mask exactly 0, no warning); float32 at x1000 inputs finite, warning-free, float32 weights and gradients; a layer rebuilt with another D; a layer reused across two models; build errors name the argument; auto vs manual gradients agree within 1e-8 at input scales 1, 300 and 3000 for both layers, causal and not, on numpy and torch. No special-casing of test inputs found in the diff.

## 6. Application-level checks
Library only; the real code was exercised directly through the gap tests and the example-shaped model suites.

## 7. Limitations
- V-01 load condition not met (see above).
- I did not run the earlier acceptance suites individually (they ran inside AC-16).
- CLAUDE.md line 90 (the allowed change) reads accurately against the code.
- Docs were read, not built with Sphinx.

## 8. Verdict
**CONDITIONAL PASS.** All MANDATORY acceptance criteria (600 tests, including the slow suites) pass, all locks hold, unit, integration and regression suites pass in four configurations, and V-02 and V-03 hold. Remaining items needing human acceptance: F-01 (LOW, aliasing of `attention_weights` with the backward cache) and V-01, which was repeated twice but not under the required idle-load condition, with one lstm ratio of 1.0574 on code the diff does not touch.
