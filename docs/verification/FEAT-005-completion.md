# Completion report: FEAT-005

`Dense` over the last axis, `Attention` and `MultiHeadAttention`. Every number below comes
from an evidence log under `.work/FEAT-005/evidence/` or from
`docs/verification/FEAT-005-verification.md` (cycle 2) and
`docs/verification/FEAT-005-verification-cycle1.md`.

## Implementation summary

- `Dense` applies its weights to the last axis of an input of any rank from 2: feature size
  `input_shape[-1]`, `output_shape = input_shape[:-1] + (units,)`. 2-D input keeps its
  `backward` lines verbatim; higher ranks go through the new `backward_rows`.
- `Attention(units = None, causal = False)` and `MultiHeadAttention(num_heads, causal = False)`
  in the new package `ztlearn/dl/layers/attention/`: self-attention on `(N, T, D)`, all
  weights in `Dense` sublayers (`query`, `key`, `value`, and `output` for multi-head), masked
  softmax with weights exactly 0 at masked positions, hand-written `backward`, any sequence
  length, `attention_weights` kept as an untraced copy after each forward pass.
- No backend, autodiff or differentiation file changed.

## Changes made

| File / component | Change |
|---|---|
| `ztlearn/dl/layers/core.py` | `Dense` only: `output_shape`, kernel shape, early branch in `backward`, new `backward_rows` (+17 -2) |
| `ztlearn/dl/layers/attention/` (new) | `attention.py`, `multihead.py`, `functions.py`, `__init__.py` |
| `ztlearn/dl/layers/__init__.py` | exports both classes |
| `docs/source/ztlearn.dl.layers.attention.rst` (new), `docs/source/ztlearn.dl.layers.rst` | package page, toctree entry, prose |
| `CLAUDE.md` (not in git) | one bullet in the layer contract |
| `tests/unit/test_feat005_attention.py`, `tests/integration/test_feat005_torch.py` (new) | implementer's tests |
| `tests/acceptance/FEAT-005/` (new, locked) | 600 acceptance tests |
| `tests/acceptance/REFAC-004/test_float_type.py`, `tests/acceptance/REFAC-006/a6common.py` | 3 inserted lines each (spec section 7), approved and re-locked by the human at Gate A |
| `tests/verification/FEAT-005/` (new) | verifier's gap tests and speed files |

## Verification, cycle by cycle

| Cycle | Verdict | Findings |
|---|---|---|
| 1 | CONDITIONAL PASS | F-01 LOW: `attention_weights` shared memory with the array `backward` reads. F-02 LOW: speed not measured at load below 1.0; one lstm ratio 1.0574 |
| Remediation 1 | - | `attention_weights = B.copy(B.detach(self.weights))` in both layers; unit test added (failed before the fix: `2 failed, 588 passed`, `20261214T121147Z-remediation1pre-unit.log`) |
| 2 (fresh verifier) | CONDITIONAL PASS | F-01 resolved. F-02 carried, LOW |

Process note: the cycle 2 verifier sent an interim hand-back and was resumed twice in the same
context to finish; its verdict is taken from its report file.

## Results (final code, cycle 2 verifier, tag `verifier2`)

| Suite | Executed | Passed | Failed | Skipped | Log |
|---|---|---|---|---|---|
| Acceptance FEAT-005 (8 slow included) | 600 | 600 | 0 | 0 | `20261214T130757Z-verifier2-acceptance.log` |
| Verification (gap tests) | 38 | 38 | 0 | 0 | `20261214T133829Z-verifier2-verification.log` |
| Unit | 590 | 590 | 0 | 0 | `20261214T133833Z-verifier2-unit.log` |
| Integration | 39 | 39 | 0 | 0 | `20261214T133838Z-verifier2-integration.log` |
| Regression (last configuration printed) | 604 | 604 | 0 | 0 | `20261214T133841Z-verifier2-regression.log` |

Implementer, after the fix (tag `remediation1`): full acceptance `600 passed`
(`20261214T121519Z-remediation1-acceptance.log`); quick sets of REFAC-004, REFAC-006,
REFAC-009, REFAC-010, FEAT-001, FEAT-003, FEAT-004 passed, each in its own process. Before
the fix, the quick sets of all eleven earlier suites passed (`20261214T1035*` to `1037*`).

Locks: all twelve `lock OK` (verifier, cycle 2).

Acceptance criteria: AC-01 to AC-16 VERIFIED (tested). V-02, V-03 VERIFIED (read).

## V-01 speed (limit 1.05, best minimum new / best minimum base `699b9b8`)

| Benchmark | Orchestrator, 10 rounds, before fix | Orchestrator, 12 rounds, final code | Verifier 1, 10 rounds | Verifier 1, 20 rounds | Verifier 2, 12 rounds, final code |
|---|---|---|---|---|---|
| cnn_28x28 | 0.9974 | 1.0282 | 0.9949 | 1.0040 | 1.0071 |
| cnn_8x8 | 0.9924 | 1.0021 | 1.0180 | 0.9800 | 1.0071 |
| gru | 0.9803 | 1.0139 | 0.9268 | 1.0347 | 0.9938 |
| lstm | 1.0296 | 1.0106 | **1.0574** | 1.0145 | 1.0185 |
| rnn | 1.0188 | 1.0070 | 0.9967 | 1.0160 | 1.0037 |

Load at start: 0.88, 1.51, about 1.1, 2.29, 2.44. Only the first set started below 1.0, and
load rose to 2 to 5 during every set. One of 25 ratios is over the limit (lstm, verifier 1's
first set); on the final code every ratio is at most 1.0282. The condition of spec section 3
(start below 1.0) was not met for the final code: other processes on the machine kept the
load above 1.6 through a ten-minute poll.

## Not executed / not verified

- V-01 under the required idle condition on the final code.
- The Sphinx docs were read, not built.
- The earlier suites were not re-run on their own by the verifiers (they ran inside the slow
  AC-16 tests).
- Unspecified arguments (observation O-01): `units = 4.0`, `num_heads = 2.0` and
  `num_heads = True` raise `ValueError`; `units = np.int64(4)` is accepted. Not changed.

## Carried forward

- FEAT-004's locked AC-16 allows 6 lines added to `REFAC-004/test_float_type.py` since
  `30df9ec`; 5 are used. The next task that exports a layer must change that test with human
  approval and a re-lock of FEAT-004.
- `CLAUDE.md`'s sentence on `attention_weights` is accurate but does not say the array is a
  per-pass copy.

## Final status

**COMPLETE AND VERIFIED.** The human accepted finding F-02 (speed measured above the idle
load condition; ratios within the limit on the final code) as measurement noise on
2026-12-14.
