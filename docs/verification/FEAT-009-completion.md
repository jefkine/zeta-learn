# Completion report: FEAT-009

MixtureOfExperts layer and a `feed_forward` argument on TransformerBlock. Medium risk. Base
commit `5acfb2a`, branch `feat-009-mixture-of-experts`. Written by the orchestrator on
2026-12-16. Evidence logs are under `.work/FEAT-009/evidence/`.

## Implementation summary

- `MixtureOfExperts(num_experts, top_k = None, units = None, activation = 'gelu')` in
  `ztlearn/dl/layers/transformer/mixture.py`, exported from `ztlearn.dl.layers.transformer`
  and `ztlearn.dl.layers`. A composite layer: a `Dense` gate and `num_experts`
  `FeedForward` experts as sublayers, no parameter of its own. The output at a position is
  the gate-weighted sum of the experts; with `top_k = k` only the `k` largest gate scores
  get a weight (lower index first on a tie) and the others are exactly 0. Hand-written
  `backward`; trains in `manual` and `auto` mode on numpy and torch. `gate_weights` holds an
  untraced copy of the last pass's weights. Every expert is computed for every position.
- `TransformerBlock` takes a new last argument `feed_forward = None`: a layer instance used
  as the `feed_forward` sublayer in place of the default `FeedForward`.
- No backend function was added; `GPT` is unchanged.

## Changes made

| File | Change |
|---|---|
| `ztlearn/dl/layers/transformer/mixture.py` | new |
| `ztlearn/dl/layers/transformer/block.py` | signature, three argument checks, the line that builds `feed_forward` plus a shape check, docstring; `forward` and `backward` untouched |
| `ztlearn/dl/layers/transformer/__init__.py`, `ztlearn/dl/layers/__init__.py` | 4 and 1 inserted lines |
| `docs/source/ztlearn.dl.layers.transformer.rst` | +26 lines |
| `tests/unit/test_feat009_mixture.py`, `tests/integration/test_feat009_torch.py` | new (implementer) |
| `tests/acceptance/FEAT-009/` | new, locked (408 tests, 6 slow) |
| `tests/verification/FEAT-009/` | verifier's tests |
| `CLAUDE.md` | note (excluded from git) |

Locked files of earlier tasks changed with the human's approval (spec section 7), each
suite re-locked by the human on 2026-12-16:

| Suite | File | Change |
|---|---|---|
| FEAT-006 | `test_structure.py` | expected `TransformerBlock` signature gains `('feed_forward', None)`; docstring |
| FEAT-006 | `test_changed_tests.py` | the assertion that every line inserted into the guard files names FEAT-006 or its classes removed from one test; docstring |
| REFAC-004 | `test_float_type.py` | 2 inserted lines: a float32 case for `MixtureOfExperts` |
| REFAC-006 | `a6common.py` | 2 inserted lines: a configuration for `MixtureOfExperts` |

## Verification

One cycle, by a fresh independent verifier given only the mechanical brief. Verdict:
**PASS** (`docs/verification/FEAT-009-verification.md`). No remediation was needed.

| Suite | Executed | Passed | Failed | Skipped | Log |
|---|---|---|---|---|---|
| Acceptance FEAT-009 (incl. 6 slow) | 408 | 408 | 0 | 0 | `20261216T145149Z-verifier-acceptance.log` |
| Verifier's tests | 110 | 110 | 0 | 0 | `20261216T145430Z-verifier-verification.log` (4 warnings) |
| Unit | 694 | 694 | 0 | 0 | `20261216T145513Z-verifier-unit.log` |
| Integration | 49 | 49 | 0 | 0 | `20261216T145520Z-verifier-integration.log` (1 warning) |
| Regression, four configurations | 797 / 716 / 716 / 716 | all | 0 | 0 | `20261216T145559Z-verifier-regression.log` |

The implementer's runs before it: unit `694 passed` (`20261216T140750Z-run-unit.log`),
integration `49 passed, 1 warning` (`20261216T140755Z-run-integration.log`), regression
`797 / 716 / 716 / 716 passed` (`20261216T140804Z-run-regression.log`), the quick sets of
the fifteen earlier suites (`20261216T1409*` to `20261216T1412*` logs, as reported by the
implementer), full acceptance `408 passed in 2103.17s`
(`20261216T141510Z-run-acceptance.log`).

All 16 acceptance locks (REFAC-004 to REFAC-010, FEAT-001 to FEAT-009) printed `lock OK`
after verification (checked by the verifier and again by the orchestrator).

### Criteria

| Criterion | How | Verdict |
|---|---|---|
| AC-01 to AC-13 | tested (locked acceptance suite) | pass |
| V-01 | verifier reading of the diff | pass |
| V-02 (optional) | verifier reading of the docstring | pass |

No criterion is `formal` (nothing is proved) and none is `eval`.

Beyond the locked tests the verifier checked, against its own numpy reference on both
backends: up to 12 experts, ties among 3 and 4 equal scores, float32, ranks 2 to 4;
finite differences with other activations and sizes and with two stacked MoE blocks;
`auto` against `manual`; `gate_weights` untraced, a copy and not saved; save on numpy and
load on torch with optimizer state; freezing; and that the default `TransformerBlock` and
`GPT` give bit-identical outputs, gradients and parameter names to a tree extracted from
`5acfb2a`.

## Findings

| ID | Severity | Finding | Status |
|---|---|---|---|
| F-01 | LOW | In `TransformerBlock.create_parameters` the output-shape check runs after `build_sublayer`, so a wrong-shaped `feed_forward` layer has already been registered when the `ValueError` is raised. Whether that layer instance can be used again afterwards was not probed. | accepted by the human, 2026-12-16 |
| F-02 | LOW (observation) | numpy integers are accepted as `num_experts` and `top_k`; the spec does not define the case. Reusing one instance in a second block raises the existing `build_sublayer` error, as section 9 expects. | accepted by the human, 2026-12-16 |

## Not executed / not verified

- The six slow AC-13 tests ran inside both full acceptance runs; the earlier suites were
  not run standalone in full by the verifier.
- `scripts/verify-feature.sh` as one command and `--e2e`: not executed.
- The Sphinx build of the docs: not executed (the `.rst` text was read).
- The steps of `tests/acceptance/FEAT-009/MANUAL.md`: not run as written (V-01 and V-02
  were done by reading the diff).
- More than 12 experts, and speed: not examined (no speed criterion).
- The verifier's unit, integration, regression and verification runs overlapped in time
  with its full acceptance run.
- The pre-lock check against a throw-away reference (spec section 15) has no evidence log
  and is not part of this verification.

## Final status

**COMPLETE AND VERIFIED.** The human accepted findings F-01 and F-02 as they are on
2026-12-16.
