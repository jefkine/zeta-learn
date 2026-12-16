# Verification report: FEAT-007 (GPT, generate, CharTokenizer)

Verifier: independent-verifier (fresh context, brief only). Base `bafcd41`, working tree uncommitted.
**Verdict: CONDITIONAL PASS** (all MANDATORY criteria verified; two LOW findings remain, no CRITICAL/HIGH/MEDIUM).

## Evidence logs (all under `.work/FEAT-007/evidence/`)

| Suite | Printed result line | Log |
|---|---|---|
| lock check | `[FEAT-007] lock OK (30 files)` (FEAT-005, FEAT-006 also OK) | `docs/specifications/FEAT-007.lock` (script output) |
| acceptance (full, incl. 6 slow) | `626 passed, 1 warning in 1882.57s (0:31:22)` | `20261216T082725Z-verifier-acceptance.log` |
| proofs alone | `25 passed, 1 warning in 2.39s` (re-run of test_proofs.py, console only) | n/a |
| verification (mine) | `102 passed, 7 warnings in 4.75s` | `20261216T085849Z-verifier-verification.log` (first runs: `20261216T082856Z...` 6 failed = errors in my own tests, `20261216T082947Z...` 102 passed) |
| unit | `637 passed in 3.73s` | `20261216T085855Z-verifier-unit.log` |
| integration | `45 passed, 1 warning in 1.59s` | `20261216T085900Z-verifier-integration.log` |
| regression (regression+unit+integration+conv_pool, 4 configs) | `651 passed, 4 warnings in 17.05s` (last of the config runs) | `20261216T085903Z-verifier-regression.log` |
| verify-feature | `RESULT: PASSED` | summary.jsonl |

Buckets: executed = all above; failed = 0 (final); skipped = 0; not executed = 0; not verified = Sphinx build (`make html`, MANUAL reading check) and a real-example run were not done.

## Per-criterion

| AC | Kind | Result | Basis |
|---|---|---|---|
| AC-08 `context_start` | **proved** | Proved | `test_proofs.py` clauses cover all four spec statements (fits -> 0; longer -> length-max_length; 0<=r<length; length-r<=max_length). `requires` match spec section 15 word for word. 4 mutants are plausible (never slides, off-by-one both sides, unclamped). Log: acceptance log above (25 proof cases pass, ran again separately). |
| AC-09 `top_k_count` | **proved** | Proved | Clauses match spec (no top-k -> vocab; <= vocab -> top_k; > vocab -> vocab; 1<=r<=vocab). 5 plausible mutants (ignore flag, max for min, no clamp, off-by-one, k+1). |
| AC-01..AC-07, AC-10..AC-17 | **tested** | Pass | acceptance log (626 passed, including 6 slow AC-17 tests) |
| V-01 | reading | Pass | `git diff bafcd41 --stat`: only 2 `__init__.py` (inserted lines only, verified in the diff), two `.rst` (additions only), `FEAT-006/test_static_docs.py` (two tests removed, comment names FEAT-007 and bafcd41), `FEAT-006.lock` (human re-lock, per section 7), new files gpt.py, decisions.py, tokenizer.py, FEAT-007 spec, lock, tests. Nothing under backend/autodiff/differentiation, no layer, Sequential or Trainer change. No unit test file contains skip/xfail. `.github/` ignored as told. |
| V-02 | reading | Pass | `GPT` docstring lists the six layers, says output is logits with no softmax, cites Radford (GPT, GPT-2) and Vaswani 2017 with URLs; `generate` docstring explains temperature, top_k (ties), window, return type. It does not mention the ValueErrors (minor). |

The proofs cover only the two functions. Wiring is tested by AC-10 (passed). Reading `gpt.py`: `generate` calls `context_start(B.shape(rows)[1], self.max_length)` and `top_k_count(top_k is not None, top_k if top_k is not None else 0, self.vocab_size)`; no second copy of either decision (the only `if` on those subjects is inside decisions.py; `order[:, count - 1:count]` consumes the count). Requires clauses hold at every call: `length >= 1` (prompt validated non-empty), `max_length >= 1` (constructor), `vocab_size >= 1`, `top_k >= 1` when given (check_integer minimum 1). All validation runs before the first forward or draw (verified with spies, my test `test_validation_before_any_work`, 24 bad calls, 0 forward calls, 0 uniform calls, both backends).
Limitation: Nagini is not installed; the proofs rest on Z3's model cross-checked on running code (UserWarning printed in the log). Termination not checked.

CLAUDE.md note (line 92) read: accurate (Sequential subclass, logits, default loss, greedy at 0, numpy int64, decisions.py with no imports, tokenizer helpers).

## Gap tests (tests/verification/FEAT-007/test_gaps.py, 102 cases, both backends where relevant)

Confirmed behaviours (all pass): greedy picks the first index on exact ties (2, 3 and 5 way ties; float32 and float64; numpy and torch; float32-rounded near ties); top-k keeps every logit tied at the k-th; tokens of probability 0 never drawn (2000 rows x 3 steps, both floatx, both backends); draw of 0.0 never picks a zero-probability first token, draw 1-1e-16 picks the last kept token, a draw of exactly 1.0 (outside the uniform range) falls back to the most probable token; temperatures 1e-300, 1e-30, 1e-10, 1e-3, 100, 1e6, 1e30, 1e300 give valid tokens and no NaN token in float32 and float64 (small ones equal greedy); prompt longer than `max_length` on a `'learned'` model matches an independent sliding-window loop; 2-D rows independent under greedy; same seed gives same samples; backend-array prompt equals list prompt; `generate` in `auto` mode on torch leaves no graph, no gradient, parameters unchanged, and a later `fit` works; numpy scalars for `max_new_tokens`, `top_k`, `temperature` accepted; bool prompts, bool arguments, integral float prompt values, ragged prompts, strings, `None` raise ValueError; `CharTokenizer` with combining characters, a lone surrogate, emoji, one distinct character, `''` round trip; `decode` of numpy uint8 and backend arrays; `next_token_pairs` against slicing for n 2..29, length 1..3, step 1..7, `step` larger than data, exactly length+1 tokens, errors; save/load of `positional='sinusoidal'`, `normalization='rms'` across numpy->torch, torch->numpy and same backend with identical logits (<1e-12) and greedy output; two GPTs with different `layer_prefix` trained in one process in manual and auto, both backends; no test-specific strings in the three new modules.

## Findings

| ID | Sev | Criterion | Expected | Observed | Repro |
|---|---|---|---|---|---|
| F-01 | LOW | section 3 (no NaN) | Very small temperature should not warn or risk NaN | In float32 on numpy, a temperature below float32's range (e.g. 1e-300, 5e-324) is cast to 0 in `(logits - max) / temperature`, giving divide-by-zero and invalid-value RuntimeWarnings and a NaN for the max element. The result is still the correct greedy token because of the argmax fallback, so no wrong output was observed. | `test_extreme_temperatures_no_nan[1e-300-float32-numpy]`, `test_subnormal_temperature`; log `20261216T085849Z-verifier-verification.log` lines 13-19 |
| F-02 | LOW | section 9 (observation) | Spec silent on 2-D `decode`, non-int ids, non-str `encode`, uint64 prompt on torch | `decode` of a 2-D list raises TypeError (not ValueError); `decode([True])` and `decode([1.0])` are accepted; `decode([None])` and `encode(5)` / `encode(None)` raise TypeError; `encode(['h','e'])` is accepted (iterates a list); a uint64 prompt on torch raises NotImplementedError from torch (numpy: ValueError). None contradicts sections 4 or 9 (section 15 lists them as not tested). | `pytest tests/verification/FEAT-007/test_gaps.py -s -k observation` |

Further observations (no finding): `GPT(dropout = -0.1)` is silently accepted (no `Dropout` layer added; section 4 says dropout as in `TransformerBlock`, which the block validates later or not; spec silent). `generate` docstring omits the ValueErrors (optional V-02 item 2).

My earlier test failures (`20261216T082856Z-verifier-verification.log`, 6 failed) were mistakes in my own expectations (`'eh'` vs `'he'`, a uniform draw of 1.0 outside the generator's range, uint64 on torch, a 2-D decode observation), corrected without touching the implementation.

## Not verified
Sphinx build and page rendering; running examples; Nagini-based proof (not installed).
