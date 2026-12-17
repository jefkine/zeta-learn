# Completion report: FEAT-013

KV cache for `GPT.generate`: an incremental mode (`start_cache()`, `stop_cache()`,
`cached_length`) on `MultiHeadAttention`, `PositionalEmbedding` and `PositionalEncoding`,
`generate(..., use_cache = False)` and the benchmark `benchmarks/gpt_generate.py`.
Medium risk. Base commit `60c0b41`, branch `feat-013-kv-cache`. Written by the orchestrator
on 2026-12-17. Evidence logs are under `.work/FEAT-013/evidence/`.

## Implementation summary

- `MultiHeadAttention`: after `start_cache()` each `forward` of `t` positions stands for
  the positions `L .. L + t - 1` (`L` is `cached_length`). Query, key and value are computed
  for the new positions only (rotated by the angles of those positions when `rotary`); the
  new keys and values are detached and appended per head with `B.concatenate`; the new
  queries attend over all `L + t` positions with the rows `L ..` of the causal mask.
  `attention_weights` is then `(N, h, t, L + t)`. A different batch size raises
  `ValueError` and leaves the cache unchanged; `backward` raises `RuntimeError` while the
  mode is on; `stop_cache()` and building the layer again drop the cache.
- `PositionalEmbedding` and `PositionalEncoding` share a small mixin,
  `IncrementalPositions`: in the mode they add the rows `L .. L + t - 1` of their table.
  The learned layer raises its existing `ValueError` beyond `max_length` before anything
  changes.
- `GPT.generate(tokens, max_new_tokens, temperature = 1.0, top_k = None, use_cache = False)`:
  with `True` and a prompt that fits, it starts the mode on every layer of `all_layers()`
  that has it, feeds the prompt once and then the newest token per step while
  `context_start(length, max_length)` is 0; at the first step that slides it stops the mode
  and continues as without the cache. A `finally` stops every started layer. The steps are
  in a new helper, `generate_steps`. With `False` the behaviour is as before.
- `benchmarks/gpt_generate.py` times both paths and exits non-zero when the tokens differ.
- `attention/functions.py`, `models/decisions.py`, `base.py`, `block.py`, the backend,
  autodiff and differentiation packages and the Shakespeare example are unchanged. No
  backend function and no layer class exported from `ztlearn.dl.layers` was added.

## Changes made

| File | Change |
|---|---|
| `ztlearn/dl/layers/attention/multihead.py` | the mode, `forward_cached`, the `backward` guard, docstring (+71 lines) |
| `ztlearn/dl/layers/transformer/positional.py` | `IncrementalPositions`, the offset in both `forward`s, the `backward` guards, docstrings |
| `ztlearn/dl/models/gpt.py` | `use_cache`, its check, the start/stop with `try/finally`, `generate_steps`, docstring |
| `benchmarks/gpt_generate.py` | new |
| `docs/source/ztlearn.dl.layers.attention.rst`, `ztlearn.dl.layers.transformer.rst`, `ztlearn.dl.models.rst` | prose |
| `tests/unit/test_feat013_kv_cache.py` (57 tests), `tests/integration/test_feat013_kv_cache_torch.py` (16 tests) | new (implementer) |
| `tests/acceptance/FEAT-013/` | new, locked (669 tests, 6 slow) |
| `tests/verification/FEAT-013/` | verifier's tests (103) and its V-01 note |
| `CLAUDE.md` | notes on the cache and the benchmark (excluded from git) |

Locked file of an earlier task changed with the human's approval (decision D5, spec section
7), re-locked by the human on 2026-12-17:

| Suite | File | Change |
|---|---|---|
| FEAT-007 | `test_generate_greedy.py` | the signature check of `generate` compares the first four argument names, so later arguments are tolerated; its docstring says so (2 lines) |

## Verification

One cycle, by a fresh independent verifier given only the mechanical brief. Verdict:
**PASS** (`docs/verification/FEAT-013-verification.md`). No remediation was needed.

| Suite | Executed | Passed | Failed | Skipped | Log |
|---|---|---|---|---|---|
| Acceptance FEAT-013 (incl. 6 slow) | 669 | 669 | 0 | 0 | `20261217T125359Z-verifier-acceptance.log` |
| Verifier's tests | 103 | 103 | 0 | 0 | `20261217T125650Z-verifier-verification.log` |
| Unit | 788 | 788 | 0 | 0 | `20261217T152350Z-verifier-unit.log` |
| Integration | 68 | 68 | 0 | 0 | `20261217T152355Z-verifier-integration.log` (1 warning) |
| Regression | 810 | 810 | 0 | 0 | `20261217T152402Z-verifier-regression.log` (4 warnings) |

The orchestrator checked each of these result lines in the logs. An earlier run of the
verifier's tests had 49 failures (`20261217T125509Z-verifier-verification.log`); the
verifier reports them as faults in its own tests (a call to a backend function that does
not exist, and a missing reseed), which it corrected; the implementation was not changed.

The implementer's runs before it: unit `788 passed` (`20261217T120057Z-run-unit.log`),
integration `68 passed, 1 warning` (`20261217T120102Z-run-integration.log`), regression
`810 passed, 4 warnings` (`20261217T120109Z-run-regression.log`), full acceptance
`669 passed in 2171.47s` (`20261217T121326Z-run-acceptance.log`, result line checked by the
orchestrator). The implementer also reports that the quick sets of FEAT-013 and the
nineteen earlier suites passed (existing skips in REFAC-005 and REFAC-008) and that the
earlier verifiers' tests of FEAT-007 to FEAT-012 printed `102`, `53`, `110`, `40`, `55`
and `126 passed`; the orchestrator did not re-check those lines one by one.

All 20 acceptance locks (REFAC-004 to REFAC-010, FEAT-001 to FEAT-013) printed `lock OK`
after verification (checked by the verifier and again by the orchestrator; console output,
not logged).

### Criteria

| Criterion | How | Verdict |
|---|---|---|
| AC-01 to AC-13 | tested (locked acceptance suite) | pass |
| V-01 | manually verified, twice (below) | pass |
| V-02 | verifier reading of the diff | pass |

No criterion is `formal` (nothing new is proved; `context_start`, proved in FEAT-007, is
reused unchanged) and none is `eval`.

### V-01 (manually verified)

`OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 .venv/bin/python benchmarks/gpt_generate.py`
(numpy, float32, `max_length` 256, prompt of 8 tokens, 248 greedy tokens, best of 3).

| Run | Without cache | With cache | Ratio | Tokens equal |
|---|---|---|---|---|
| Orchestrator 1 (`.work/FEAT-013/v01-orchestrator.txt`) | 442.1 ms | 61.8 ms | 7.16 | True |
| Orchestrator 2 | 435.4 ms | 62.5 ms | 6.96 | True |
| Verifier 1 (`tests/verification/FEAT-013/v01-verifier.txt`) | 450.6 ms | 63.7 ms | 7.07 | True |
| Verifier 2 | 433.7 ms | 62.7 ms | 6.92 | True |

Load average at the orchestrator's runs: 1.68 before, 2.04 after (1 minute). Condition:
tokens equal and the cached time below the uncached time. Met. For information (no
condition): with `--positional rotary` the orchestrator's run printed 461.1 ms and 86.3 ms
(ratio 5.34), tokens equal.

Beyond the locked tests the verifier checked: random cuts of a 40-position sequence with 1
to 4 heads, rotary on and off; non-causal layers; float32; gradients after a start/stop
pair equal to those of a layer that never cached; `generate` against its own uncached
reference loop for six model configurations on both backends and in both modes; sampling
with `top_k` and the generator state afterwards; a layer raising in the middle of
`generate`; `fit` after `generate`; alternating cached and uncached calls; the benchmark's
options.

## Findings

| ID | Severity | Finding | Status |
|---|---|---|---|
| F-01 | LOW | `MultiHeadAttention` has two attributes the spec does not name, `cached_key` and `cached_value` (the cached arrays; `None` when the mode is off). The spec left the names to the implementer. | accepted by the human, 2026-12-17 |
| F-02 | LOW | V-01 has no `scripts/` evidence log (printed output recorded in the two files above), and at the verifier's run the 5- and 15-minute load averages were still 7 to 9 from earlier runs. The ratio of about 7 is far from the pass bound of 1. | accepted by the human, 2026-12-17 |

## Not executed / not verified

- The earlier suites were not run standalone in full by the verifier (the slow FEAT-013
  tests re-run them as subprocesses).
- `scripts/verify-feature.sh` as one command and `--e2e`: not executed.
- The Sphinx build of the docs: not executed (the `.rst` text was read).
- Torch was the CPU build only.
- The pre-lock check against a throw-away reference (spec section 15) has no evidence log
  and is not part of this verification.

## Final status

**COMPLETE AND VERIFIED.** The human accepted findings F-01 and F-02 as they are on
2026-12-17.
