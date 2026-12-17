# Completion report: FEAT-011

Weight tying: the `TiedDense` layer, `GPT(tie_weights)` and the example flag
`--tie-weights`. Medium risk. Base commit `c42e7ff`, branch `feat-011-weight-tying`.
Written by the orchestrator on 2026-12-17. Evidence logs are under
`.work/FEAT-011/evidence/`.

## Implementation summary

- `TiedDense(source)` in `ztlearn/dl/layers/embedding.py`, exported from
  `ztlearn.dl.layers`: an output layer that computes `x @ transpose(source.weights)` from
  the weights of an `Embedding` layer. It owns no parameter and has no bias, so parameter
  names stay unique and weight files and the optimizer are unchanged.
- In `manual` mode `TiedDense.backward` hands its gradient of the shared matrix to
  `source.tied_gradient`; `Embedding.backward` adds it to its own gradient and clears it
  (`Embedding.forward` clears it too). In `auto` mode the tape and torch sum the two uses
  themselves. An `Embedding` without a `TiedDense` is unchanged.
- `GPT(..., tie_weights = False)`: with `True` the model ends in
  `TiedDense(<its Embedding>)` instead of `Dense(vocab_size)` and has
  `vocab_size * embedding_dim + vocab_size` fewer parameters. The default model is
  unchanged.
- `examples/text/shakespeare/shakespeare_gpt.py` takes the flag `--tie-weights`.
- No backend, autodiff or differentiation file changed.

## Changes made

| File | Change |
|---|---|
| `ztlearn/dl/layers/embedding.py` | new class `TiedDense`; in `Embedding` the `tied_gradient` attribute and the lines of `forward` and `backward` that clear and add it |
| `ztlearn/dl/layers/__init__.py` | +1 line (export) |
| `ztlearn/dl/models/gpt.py` | import, docstring, the argument and its check, the attribute, the last `add` |
| `examples/text/shakespeare/shakespeare_gpt.py` | the flag, a comment, the `GPT(...)` call |
| `docs/source/ztlearn.dl.layers.rst`, `ztlearn.dl.models.rst`, `ztlearn.utils.rst` | prose |
| `tests/unit/test_feat011_tied_dense.py`, `tests/integration/test_feat011_tied_torch.py` | new (implementer) |
| `tests/acceptance/FEAT-011/` | new, locked (412 tests, 6 slow) |
| `tests/verification/FEAT-011/` | verifier's tests (55) |
| `CLAUDE.md` | note (excluded from git) |

Locked files of earlier tasks changed with the human's approval (decision D5, spec section
7), each suite re-locked by the human on 2026-12-17:

| Suite | File | Change |
|---|---|---|
| REFAC-004 | `test_float_type.py` | +3 lines: a float32 case for `TiedDense` |
| REFAC-006 | `a6common.py` | +10 lines: a helper that builds the `Embedding`, and the `TiedDense` row |
| FEAT-007 | `test_structure.py` | the signature test compares the first 15 argument names and defaults, so later arguments are tolerated |
| FEAT-010 | `test_changed_tests.py` | one line: the text it looks for in that FEAT-007 test |

## Verification

One cycle, by a fresh independent verifier given only the mechanical brief. Verdict:
**PASS** (`docs/verification/FEAT-011-verification.md`). No remediation was needed.

| Suite | Executed | Passed | Failed | Skipped | Log |
|---|---|---|---|---|---|
| Acceptance FEAT-011 (incl. 6 slow) | 412 | 412 | 0 | 0 | `20261217T064153Z-run-acceptance.log` |
| Verifier's tests | 55 | 55 | 0 | 0 | `20261217T064145Z-verifier-verification.log` (1 warning) |
| Unit | 715 | 715 | 0 | 0 | `20261217T063900Z-run-unit.log` |
| Integration | 51 | 51 | 0 | 0 | `20261217T063905Z-run-integration.log` (1 warning) |
| Regression | 737 | 737 | 0 | 0 | `20261217T063910Z-run-regression.log` (4 warnings) |

An earlier run of the verifier's tests printed `11 failed, 44 passed`
(`20261217T064130Z-verifier-verification.log`); the verifier reports all eleven as faults
in its own tests, which it corrected; the implementation was not changed.

The implementer's runs before it: unit `715 passed` (`20261217T055915Z-run-unit.log`),
integration `51 passed, 1 warning` (`20261217T055920Z-run-integration.log`), regression
`737 passed, 4 warnings` (`20261217T055928Z-run-regression.log`), the quick sets of FEAT-011
and the seventeen earlier suites (`20261217T060020Z` to `20261217T060558Z`
`-run-acceptance.log`, all passed; existing skips in REFAC-005 and REFAC-008), the earlier
verifiers' tests of FEAT-007 to FEAT-010 (`102`, `53`, `110`, `40 passed`;
`20261217T060712Z` to `20261217T060758Z` `-run-verification.log`), full acceptance
`412 passed in 1601.10s` (`20261217T060811Z-run-acceptance.log`). The orchestrator checked
each of these result lines in the logs.

All 18 acceptance locks (REFAC-004 to REFAC-010, FEAT-001 to FEAT-011) printed `lock OK`
after verification (checked by the verifier and again by the orchestrator; console output,
not logged).

### Criteria

| Criterion | How | Verdict |
|---|---|---|
| AC-01 to AC-15 | tested (locked acceptance suite) | pass |
| V-01 | manually verified, twice (below) | pass |
| V-02 | verifier reading of the diff | pass |

No criterion is `formal` (nothing is proved) and none is `eval`.

### V-01 (manually verified)

`cd examples/text/shakespeare && OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MPLBACKEND=Agg ../../../.venv/bin/python shakespeare_gpt.py --tie-weights`

| Run | Wall time | Valid loss/token per epoch | Last perplexity |
|---|---|---|---|
| Orchestrator (`.work/FEAT-011/v01-orchestrator.txt`) | 176 s (load average 4.6 at the start) | 2.2860, 2.0088, 1.8683, 1.8231, 1.7888 | 5.98 |
| Verifier (its report) | 168 s | the same five values | 5.98 |

Run line: `shakespeare gpt: chars=200000 vocab=62 train_windows=22492 valid_windows=312 parameters=108160`.
Conditions: under 25 minutes; last valid loss/token below the first, below the unigram
value 3.3186 and below 2.0. All met. For comparison (no condition in the spec): the untied
run of FEAT-008 ended at 1.7535 (perplexity 5.77) with 112,190 parameters, so tying is
slightly worse at this size and number of epochs.

Beyond the locked tests the verifier checked: the shared gradient against its own numpy
reference, `auto` mode, torch and finite differences with layers between the two, repeated
and unused tokens, ranks 2 to 4 and two `TiedDense` layers; the untied `Embedding` and the
default `GPT` bit-identical to the files of `c42e7ff`; `tied_gradient` `None` after
`predict`, `evaluate`, a forward pass, a full backward pass and `train_on_batch`; the
shared parameter updated once per step; no traced value left after the tape engine's
`release`; save and load across backends; the error paths with odd values; the example
flag and its misuse.

## Findings

| ID | Severity | Finding | Status |
|---|---|---|---|
| F-01 | LOW | After a backward pass that never reaches the `Embedding`, `tied_gradient` stays set until the next forward pass clears it. This is what the spec describes, and the next pass is clean. | accepted by the human, 2026-12-17 |
| F-02 | LOW | `TiedDense.build` detects an unbuilt source by reading the private `_parameters` attribute; the base `Layer` has no public "is built" accessor. It works in every case tried. | accepted by the human, 2026-12-17 |

## Not executed / not verified

- The earlier suites were not run standalone in full by the verifier (their quick sets were
  run by the implementer; the slow FEAT-011 tests re-run them as subprocesses).
- `tests/test_conv_pool.py` and the four-configuration unit and regression runs were not
  run separately by the verifier; they ran inside the slow acceptance tests.
- `scripts/verify-feature.sh` as one command and `--e2e`: not executed.
- The Sphinx build of the docs: not executed (the `.rst` text was read).
- The V-01 runs have no `scripts/` evidence log; their output is recorded in the two files
  named above.
- That a `TiedDense` comes after its source in the same model is documented, not checked
  by the library (spec section 15).
- The pre-lock check against a throw-away reference (spec section 15) has no evidence log
  and is not part of this verification.

## Final status

**COMPLETE AND VERIFIED.** The human accepted findings F-01 and F-02 as they are on
2026-12-17.
