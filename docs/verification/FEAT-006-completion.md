# Completion report: FEAT-006

`FeedForward`, `TransformerBlock`, `PositionalEmbedding` and `PositionalEncoding`. Every
number below comes from an evidence log under `.work/FEAT-006/evidence/` or from
`docs/verification/FEAT-006-verification.md`.

## Implementation summary

- New package `ztlearn/dl/layers/transformer/`, all four classes exported from
  `ztlearn.dl.layers`.
- `FeedForward(units = None, activation = 'gelu')`: sublayers `hidden`, `activation`,
  `output`; hidden size `4 * D` by default.
- `TransformerBlock(num_heads, units = None, activation = 'gelu', dropout = 0.0,
  causal = False, normalization = 'layer')`: pre-norm block with sublayers `norm_1`,
  `attention`, `norm_2`, `feed_forward`, and `dropout_1`, `dropout_2` only when
  `dropout > 0`; hand-written `backward`; read-only `attention_weights`.
- `PositionalEmbedding(max_length = None)`: learned `(L, D)` table, any pass length up to `L`.
- `PositionalEncoding()`: sinusoidal table, no parameters, not traced.
- No existing library file changed except seven inserted lines in
  `ztlearn/dl/layers/__init__.py`. No backend function added.

## Changes made

| File / component | Change |
|---|---|
| `ztlearn/dl/layers/transformer/` (new) | `feedforward.py`, `block.py`, `positional.py`, `__init__.py` |
| `ztlearn/dl/layers/__init__.py` | 7 inserted lines: package import and four exports |
| `docs/source/ztlearn.dl.layers.transformer.rst` (new), `docs/source/ztlearn.dl.layers.rst` | package page; one toctree line |
| `CLAUDE.md` (not in git) | one bullet in the layer contract |
| `tests/unit/test_feat006_transformer.py`, `tests/integration/test_feat006_torch.py` (new) | implementer's tests |
| `tests/acceptance/FEAT-006/` (new, locked) | 713 acceptance tests |
| `tests/acceptance/REFAC-004/test_float_type.py`, `tests/acceptance/REFAC-006/a6common.py` | 5 inserted lines each (spec section 7) |
| `tests/acceptance/FEAT-004/test_changed_tests.py`, `tests/acceptance/FEAT-005/test_changed_tests.py` | one line each: `MAX_ADDED_LINES = 6` to `100` (spec section 7) |
| `tests/verification/FEAT-006/test_gaps.py` (new) | verifier's gap tests |

The four changes to earlier locked files were approved by the human on 2026-12-16 and
re-locked at Gate A.

## Verification

One cycle. Independent verifier (fresh context, mechanical brief only): **PASS**. No
remediation.

| Suite | Executed | Passed | Failed | Skipped | Log (tag `verifier`) |
|---|---|---|---|---|---|
| Acceptance FEAT-006 (6 slow included) | 713 | 713 | 0 | 0 | `20261216T055129Z-verifier-acceptance.log` |
| Verification (gap tests) | 26 | 26 | 0 | 0 | `20261216T061752Z-verifier-verification.log` |
| Unit | 615 | 615 | 0 | 0 | `20261216T061754Z-verifier-unit.log` |
| Integration | 42 | 42 | 0 | 0 | `20261216T061758Z-verifier-integration.log` |
| Regression (last configuration printed) | 629 | 629 | 0 | 0 | `20261216T061801Z-verifier-regression.log` |

Implementer: full acceptance `713 passed` (`20261216T052304Z-run-acceptance.log`); quick
sets of REFAC-004 to REFAC-010 and FEAT-001 to FEAT-005 passed, each in its own process
(`20261216T0520*` to `0522*`). Its first unit and regression runs (`20261216T051849Z`,
`20261216T051859Z`) failed on five of its own new tests, a misuse of the gradient helper in
the test file; the tests were fixed and re-run before the acceptance runs.

Locks: all thirteen `lock OK` (orchestrator, after verification).

Acceptance criteria: AC-01 to AC-16 VERIFIED (tested). V-01 and V-02 VERIFIED (read).

## Observations (LOW, spec silent; nothing changed)

- F-01: `num_heads = np.int64(2)`, `dropout = 0` (integer) and `dropout = np.float64(0.1)`
  are accepted.
- F-02: a non-string `activation` (`3`, `None`) raises `ValueError`.
- F-03: passing `input_shape` to `FeedForward` or `TransformerBlock` raises `TypeError`
  (no such argument).

## Not executed / not verified

- The earlier suites were not re-run on their own by the verifier (they ran inside the slow
  AC-16 tests).
- Dropout was compared across backends with fixed masks only; each backend draws its own
  masks by design.
- The Sphinx docs were read, not built.
- No speed measurement: the spec has no speed criterion (no existing code path changed).

## Final status

**COMPLETE AND VERIFIED.**
