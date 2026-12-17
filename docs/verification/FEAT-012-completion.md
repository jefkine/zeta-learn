# Completion report: FEAT-012

Rotary position embeddings (RoPE): `rotary` on `MultiHeadAttention` and
`TransformerBlock`, `GPT(positional = 'rotary')` and the example option `--positional`.
Medium risk. Base commit `ae180a0`, branch `feat-012-rope`. Written by the orchestrator on
2026-12-17. Evidence logs are under `.work/FEAT-012/evidence/`.

## Implementation summary

- `ztlearn/dl/layers/attention/functions.py` gains `rotary_tables`, `rotate_pairs` and
  `rotate_pairs_back`: the cosine and sine tables of the angles `t * 10000^(-2i / d)`
  (float64, detached, cast), the rotation of each feature pair `(2i, 2i + 1)`, and its
  inverse. The existing functions are unchanged.
- `MultiHeadAttention(num_heads, causal = False, rotary = False)`: with `rotary = True` the
  query and key of every head are rotated by position before the scores; the value is not
  rotated; no parameter is added. The hand-written `backward` rotates the query and key
  gradients back. The head size must be even.
- `TransformerBlock(..., rotary = False)` passes the value to its `attention` sublayer.
- `GPT(positional = 'rotary')`: no positional layer is added and every block is built with
  `rotary = True`; the signature is unchanged. `'learned'` and `'sinusoidal'` are as
  before.
- `examples/text/shakespeare/shakespeare_gpt.py` takes
  `--positional {learned,sinusoidal,rotary}` (default `learned`).
- No backend, autodiff or differentiation file changed; no layer class was added.

## Changes made

| File | Change |
|---|---|
| `ztlearn/dl/layers/attention/functions.py` | three new functions (+34 lines, none removed) |
| `ztlearn/dl/layers/attention/multihead.py` | the argument and its checks, the rotation in `forward` and `backward`, docstring |
| `ztlearn/dl/layers/transformer/block.py` | the argument, its check, the attribute, the line that builds `attention`, docstring |
| `ztlearn/dl/models/gpt.py` | the `positional` check, the even-head-size check, the positional-layer lines, the two block lines, docstring |
| `examples/text/shakespeare/shakespeare_gpt.py` | the option, a comment, the `GPT(...)` call |
| `docs/source/ztlearn.dl.layers.attention.rst`, `ztlearn.dl.layers.transformer.rst`, `ztlearn.dl.models.rst`, `ztlearn.utils.rst` | prose |
| `tests/unit/test_feat012_rotary.py`, `tests/integration/test_feat012_rotary_torch.py` | new (implementer) |
| `tests/acceptance/FEAT-012/` | new, locked (468 tests, 6 slow) |
| `tests/verification/FEAT-012/` | verifier's tests (126) |
| `CLAUDE.md` | note (excluded from git) |

Locked files of earlier tasks changed with the human's approval (decision D5, spec section
7), each suite re-locked by the human on 2026-12-17:

| Suite | File | Change |
|---|---|---|
| FEAT-005 | `test_attn_structure.py` | the constructor test compares the first two `MultiHeadAttention` arguments, so later arguments are tolerated |
| FEAT-006 | `test_structure.py` | two inserted lines cut the `TransformerBlock` argument list to its first seven before the existing comparison |

FEAT-009 `test_changed_tests.py`, which D5 also covered, did not need a change.

## Verification

One cycle, by a fresh independent verifier given only the mechanical brief. Verdict:
**PASS** (`docs/verification/FEAT-012-verification.md`). No remediation was needed.

| Suite | Executed | Passed | Failed | Skipped | Log |
|---|---|---|---|---|---|
| Acceptance FEAT-012 (incl. 6 slow) | 468 | 468 | 0 | 0 | `20261217T095107Z-verifier-acceptance.log` |
| Verifier's tests | 126 | 126 | 0 | 0 | `20261217T095047Z-verifier-verification.log` |
| Unit | 731 | 731 | 0 | 0 | `20261217T094745Z-run-unit.log` |
| Integration | 52 | 52 | 0 | 0 | `20261217T094751Z-run-integration.log` (1 warning) |
| Regression | 753 | 753 | 0 | 0 | `20261217T094756Z-run-regression.log` (4 warnings) |

Two earlier runs of the verifier's tests printed `3 failed, 123 passed`
(`20261217T095011Z-verifier-verification.log`) and `1 failed, 125 passed`
(`20261217T095031Z-verifier-verification.log`); the verifier reports the failures as faults
in its own tests, which it corrected; the implementation was not changed.

The implementer's runs before it: unit `731 passed` (`20261217T090455Z-run-unit.log`),
integration `52 passed, 1 warning` (`20261217T090500Z-run-integration.log`), regression
`753 passed, 4 warnings` (`20261217T090511Z-run-regression.log`), the quick sets of FEAT-012
and the eighteen earlier suites (`20261217T090641Z` to `20261217T091325Z`
`-run-acceptance.log`, all passed; existing skips in REFAC-005 and REFAC-008), the earlier
verifiers' tests of FEAT-007 to FEAT-011 (`102`, `53`, `110`, `40`, `55 passed`;
`20261217T091400Z` to `20261217T091455Z` `-run-verification.log`), full acceptance
`468 passed in 1736.24s` (`20261217T091508Z-run-acceptance.log`). The orchestrator checked
each of these result lines in the logs.

All 19 acceptance locks (REFAC-004 to REFAC-010, FEAT-001 to FEAT-012) printed `lock OK`
after verification (checked by the verifier and again by the orchestrator; console output,
not logged).

### Criteria

| Criterion | How | Verdict |
|---|---|---|
| AC-01 to AC-14 | tested (locked acceptance suite) | pass |
| V-01 | manually verified, twice (below) | pass |
| V-02 | verifier reading of the diff | pass |

No criterion is `formal` (nothing is proved) and none is `eval`.

### V-01 (manually verified)

`cd examples/text/shakespeare && OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MPLBACKEND=Agg ../../../.venv/bin/python shakespeare_gpt.py --positional rotary`

| Run | Wall time | Valid loss/token per epoch | Last perplexity |
|---|---|---|---|
| Orchestrator (`.work/FEAT-012/v01-orchestrator.txt`) | 165 s (load average 8.6 at the start) | 1.9819, 1.8011, 1.7228, 1.6975, 1.6980 | 5.46 |
| Verifier (its report) | 175 s | the same five values | 5.46 |

Run line: `shakespeare gpt: chars=200000 vocab=62 train_windows=22492 valid_windows=312 parameters=108094`.
Conditions: under 25 minutes; last valid loss/token below the first, below the unigram
value 3.3186 and below 2.0. All met. For comparison (no condition in the spec): the
learned-position run of FEAT-008 ended at 1.7535 (perplexity 5.77) with 112,190
parameters, so rotary positions are better here with fewer parameters.

Beyond the locked tests the verifier checked: the layer against its own complex-number
formulation of the rotation (head sizes 2 to 64, 1 to 8 heads, lengths up to 600); norms
preserved; scores depending on `i - j` only; finite differences for the input and every
parameter of the layer and the block on both backends; `manual`, `auto` and torch agreeing
for seven `GPT` variants; `rotary = False` layers and the learned and sinusoidal `GPT`
bit-identical to the tree of `ae180a0`; error paths; `generate` with a long prompt;
causality; save and load; no traced value left after the tape engine's `release`. It
measured a forward plus backward pass of `MultiHeadAttention` at 1.03 times the unrotated
time (ad hoc, no criterion).

## Findings

| ID | Severity | Finding | Status |
|---|---|---|---|
| F-01 | LOW | The V-01 runs and the lock checks have no `scripts/` evidence log; their numbers come from printed output recorded in the reports. This is how V-01 and the lock checks were done in every earlier task. | accepted by the human, 2026-12-17 |
| F-02 | LOW (observation) | In float32 at sequence length 600 the layer differs from the float64 formula by at most 1.9e-4. This is float32 precision, not a defect. | accepted by the human, 2026-12-17 |
| F-03 | LOW (observation) | `tests/unit/NUMPY_ONLY.md` is unchanged; the spec allows but does not require a change, and the new unit tests do not use the `numpy_only` fixture. | accepted by the human, 2026-12-17 |

## Not executed / not verified

- The earlier suites were not run standalone in full by the verifier (their quick sets were
  run by the implementer; the slow FEAT-012 tests re-run them as subprocesses).
- `scripts/verify-feature.sh` as one command and `--e2e`: not executed.
- The Sphinx build of the docs: not executed (the `.rst` text was read).
- Torch was the CPU build only.
- The pre-lock check against a throw-away reference (spec section 15) has no evidence log
  and is not part of this verification.

## Final status

**COMPLETE AND VERIFIED.** The human accepted findings F-01 to F-03 as they are on
2026-12-17.
