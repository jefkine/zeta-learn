# Completion report: FEAT-014

`CrossAttention` layer and `DecoderBlock`: the first two-input layers (the pair
`[x, context]`). Medium risk. Base commit `6b848b0`, branch `feat-014-cross-attention`.
Written by the orchestrator on 2026-12-18. Evidence logs are under
`.work/FEAT-014/evidence/`.

## Implementation summary

- `CrossAttention(num_heads)` (`ztlearn/dl/layers/attention/cross.py`): multi-head scaled
  dot-product attention with the queries from `x` `(N, T, D)` and the keys and values from
  `context` `(N, S, C)`; output `(N, T, D)`. `forward` takes the pair `[x, context]`,
  `build` the pair of shapes, and the hand-written `backward` returns the list
  `[grad_x, grad_context]`. The weights are `Dense` sublayers `query`, `key`, `value`,
  `output`; it uses `attend` and `attend_backward` unchanged; no mask, no `rotary`, no
  cache. `attention_weights` is an untraced `(N, h, T, S)` copy.
- `DecoderBlock(num_heads, units = None, activation = 'gelu', dropout = 0.0, causal = True,
  normalization = 'layer')` (`ztlearn/dl/layers/transformer/decoder.py`): pre-norm
  self-attention on `x`, cross-attention to the context (not normalised by the block) and
  feed-forward, each added back. Sublayers `norm_1`, `attention`, `norm_2`,
  `cross_attention`, `norm_3`, `feed_forward` and `dropout_1..3` when `dropout > 0`;
  `attention_weights` and `cross_attention_weights`; hand-written `backward` returning the
  pair of gradients.
- Two helpers in `cross.py`, `check_pair_shape` and `check_pair_inputs`, raise the errors
  for a wrong pair of shapes or inputs; `decoder.py` uses them too.
- Both classes are exported from their package and from `ztlearn.dl.layers`. Neither owns a
  parameter. `Sequential.add`, `Stack` and `Residual` refuse them at build with a
  `ValueError`.
- No existing library file changed except three `__init__.py` files (lines added). No
  backend function was added.

## Changes made

| File | Change |
|---|---|
| `ztlearn/dl/layers/attention/cross.py` | new |
| `ztlearn/dl/layers/transformer/decoder.py` | new |
| `ztlearn/dl/layers/__init__.py`, `attention/__init__.py`, `transformer/__init__.py` | exports (+2, +4, +4 lines) |
| `docs/source/ztlearn.dl.layers.attention.rst`, `ztlearn.dl.layers.transformer.rst` | prose (+22, +24 lines) |
| `tests/unit/test_feat014_cross_attention.py` (16 tests), `tests/integration/test_feat014_cross_attention_torch.py` (4 tests) | new (implementer) |
| `tests/acceptance/FEAT-014/` | new, locked (380 tests, 6 slow) |
| `tests/verification/FEAT-014/` | verifier's tests (53) |

Locked files of earlier tasks changed with the human's approval (decisions D5 and D6, spec
section 7), each suite re-locked by the human on 2026-12-17:

| Suite | File | Change |
|---|---|---|
| REFAC-004 | `test_float_type.py` | 26 inserted lines: a small composite that feeds a two-input layer `[x, x]`, and rows for the two classes |
| REFAC-006 | `a6common.py` | 20 inserted lines, the same |
| FEAT-012 | `test_static_docs.py` | the export-names test: every stored name must still be present, added names are tolerated |

## Verification

One completed cycle, by a fresh independent verifier given only the mechanical brief.
Verdict: **CONDITIONAL PASS** (`docs/verification/FEAT-014-verification.md`): every
mandatory criterion verified, three LOW findings. No remediation of code was needed.

A first verifier instance was interrupted when its session ended, before any report or
verdict; its acceptance log is incomplete and is not used. It left a draft gap-test file,
which the second, fresh verifier read, kept and extended, and answers for.

| Suite | Executed | Passed | Failed | Skipped | Log |
|---|---|---|---|---|---|
| Acceptance FEAT-014 (incl. 6 slow) | 380 | 380 | 0 | 0 | `20261218T021309Z-verifier-acceptance.log` |
| Verifier's tests | 53 | 53 | 0 | 0 | `20261218T025633Z-verifier-verification.log` |
| Unit | 804 | 804 | 0 | 0 | `20261218T025644Z-verifier-unit.log` |
| Integration | 72 | 72 | 0 | 0 | `20261218T025650Z-verifier-integration.log` (1 warning) |
| Regression | 826 | 826 | 0 | 0 | `20261218T025656Z-verifier-regression.log` (4 warnings) |

The orchestrator checked each of these result lines in the logs. An earlier run of the
verifier's tests printed `1 failed, 52 passed`
(`20261218T025620Z-verifier-verification.log`); the verifier reports the failure as a fault
in its own test, which it corrected; the implementation was not changed.

The implementer's runs before it: unit `804 passed` (`20261217T175422Z-run-unit.log`),
integration `72 passed, 1 warning` (`20261217T175428Z-run-integration.log`), regression
`826 passed, 4 warnings` (`20261217T175434Z-run-regression.log`), full acceptance
`380 passed in 2656.75s` (`20261217T180704Z-run-acceptance.log`); the orchestrator checked
these four lines. The implementer also reports the quick sets of FEAT-014 and nineteen
earlier suites passed and the earlier verifiers' tests of FEAT-007 to FEAT-013 printed
`102`, `53`, `110`, `40`, `55`, `126`, `103 passed`; not re-checked line by line. It did
not run REFAC-005; the orchestrator ran that quick set: `198 passed, 1 skipped, 3
deselected` (`20261217T185226Z-run-acceptance.log`; the skip is an existing one).

All 21 acceptance locks (REFAC-004 to REFAC-010, FEAT-001 to FEAT-014) printed `lock OK`
after verification (checked by the verifier and again by the orchestrator; console output,
not logged).

### Criteria

| Criterion | How | Verdict |
|---|---|---|
| AC-01 to AC-12 | tested (locked acceptance suite) | pass |
| V-01 | verifier reading of the diff | pass |

No criterion is `formal` (nothing is proved) and none is `eval`.

Beyond the locked tests the verifier checked: its own numpy formulation of both layers and
finite differences at other sizes (`S = 1`, `T = 1`, `C` different from `D`, 1 to 8 heads,
lengths other than at build); `manual`, `auto` and torch agreeing within `1e-9`; causal on
and off; both normalisations; dropout in training from the same seed; one context into two
blocks; frozen layers; rebuilding; every error of spec section 9 and the layer usable
afterwards; float32; an encoder-decoder composite trained with `fit` in the four
configurations with save and load and no traced value left; and `MultiHeadAttention`,
`TransformerBlock` and `GPT` bit-identical to the tree of `6b848b0`.

## Findings

| ID | Severity | Finding | Status |
|---|---|---|---|
| L-01 | LOW | `CLAUDE.md` has no note on the two layers or the two-input convention (spec section 6 lists it among the files to change). A hook refused the implementer's edit ("Agents may not modify guardrail files (CLAUDE.md). Ask the human."); nobody worked around it. The file is excluded from git. | closed 2026-12-18: on the human's instruction the orchestrator added the note to `CLAUDE.md` (not independently re-verified; the file is excluded from git) |
| L-02 | LOW | The Sphinx build of the docs was not run (Sphinx is not installed in the venv); the `.rst` text was read. As in every earlier task. | accepted by the human, 2026-12-18 |
| L-03 | LOW (information) | The FEAT-012 export-names test was loosened from exact equality to "no stored name removed", as approved (D6). | accepted by the human, 2026-12-18 |

## Not executed / not verified

- The earlier suites were not run standalone in full by the verifier (the slow FEAT-014
  tests re-run them as subprocesses).
- `scripts/verify-feature.sh` as one command and `--e2e`: not executed.
- The Sphinx build of the docs: not executed.
- Torch was the CPU build only.
- The pre-lock check against a throw-away reference (spec section 15) has no evidence log
  and is not part of this verification.

## Final status

**COMPLETE AND VERIFIED** (verifier: CONDITIONAL PASS), L-01 closed and L-02, L-03
accepted by the human on 2026-12-18.
