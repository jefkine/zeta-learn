# Completion report: FEAT-010

Mixture-of-experts blocks in `GPT` (`num_experts`, `expert_top_k`) and the example options
`--experts` / `--expert-top-k`. Medium risk. Base commit `f30bf15`, branch
`feat-010-gpt-moe`. Written by the orchestrator on 2026-12-17. Evidence logs are under
`.work/FEAT-010/evidence/`.

## Implementation summary

- `GPT(..., layer_prefix = '', num_experts = None, expert_top_k = None)` in
  `ztlearn/dl/models/gpt.py`. With `num_experts = E` each block is
  `TransformerBlock(num_heads, dropout = dropout, causal = True, normalization = normalization, feed_forward = MixtureOfExperts(E, top_k = expert_top_k, units = units, activation = activation))`,
  a new `MixtureOfExperts` per block. Both arguments are checked before any layer is added
  (`ValueError` for a bad value, for `expert_top_k` above `num_experts`, and for
  `expert_top_k` without `num_experts`) and kept as attributes. With the defaults the old
  `TransformerBlock(...)` line runs, so the default model is unchanged.
- `examples/text/shakespeare/shakespeare_gpt.py` takes `--experts` (0: plain blocks) and
  `--expert-top-k` (0: all experts). Bad values end with a one-line error before training.
  The output formats are unchanged.
- No layer, backend, autodiff or differentiation file changed; `generate` and
  `decisions.py` are untouched.

## Changes made

| File | Change |
|---|---|
| `ztlearn/dl/models/gpt.py` | import, docstring, two arguments, checks, two attributes, block loop (+33 / -2) |
| `examples/text/shakespeare/shakespeare_gpt.py` | two options, three checks, comments, the `GPT(...)` call (+18 / -2) |
| `docs/source/ztlearn.dl.models.rst`, `docs/source/ztlearn.utils.rst` | +9 and +7 lines |
| `tests/unit/test_feat010_gpt_experts.py`, `tests/integration/test_feat010_gpt_experts_torch.py` | new (implementer; 14 and 1 tests) |
| `tests/acceptance/FEAT-010/` | new, locked (303 tests, 6 slow) |
| `tests/verification/FEAT-010/` | verifier's tests (40) |
| `CLAUDE.md` | note (excluded from git) |

Locked file of an earlier task changed with the human's approval (spec), suite re-locked by
the human on 2026-12-16:

| Suite | File | Change |
|---|---|---|
| FEAT-007 | `test_structure.py` | the expected `GPT` signature gains `num_experts` and `expert_top_k`, both default `None` |

## Verification

One cycle, by a fresh independent verifier given only the mechanical brief. Verdict:
**CONDITIONAL PASS** (`docs/verification/FEAT-010-verification.md`): every mandatory
criterion verified, one LOW style finding. No remediation cycle was run.

| Suite | Executed | Passed | Failed | Skipped | Log |
|---|---|---|---|---|---|
| Acceptance FEAT-010 (incl. 6 slow) | 303 | 303 | 0 | 0 | `20261217T040143Z-run-acceptance.log` |
| Verifier's tests | 40 | 40 | 0 | 0 | `20261217T044739Z-verifier-verification.log` |
| Unit | 708 | 708 | 0 | 0 | `20261217T040029Z-run-unit.log` |
| Integration | 50 | 50 | 0 | 0 | `20261217T040034Z-run-integration.log` (1 warning) |
| Regression | 730 | 730 | 0 | 0 | `20261217T040045Z-run-regression.log` (4 warnings) |

An earlier run of the verifier's tests printed `6 failed, 34 passed`
(`20261217T044712Z-verifier-verification.log`); the verifier reports all six as faults in
its own tests, which it corrected; the implementation was not changed between the two runs.

The implementer's runs before it (2026-12-16): unit `708 passed`
(`20261216T175836Z-run-unit.log`), integration `50 passed, 1 warning`
(`20261216T175843Z-run-integration.log`), regression `730 passed, 4 warnings`
(`20261216T175857Z-run-regression.log`), the quick sets of FEAT-010 and the sixteen earlier
suites (`20261216T180023Z` to `20261216T180709Z` `-run-acceptance.log`, all passed; existing
skips in REFAC-005 and REFAC-008), the earlier verifiers' tests for FEAT-007, FEAT-008 and
FEAT-009 (`102`, `53`, `110 passed`; `20261216T180829Z`, `20261216T180837Z`,
`20261216T180930Z` `-run-verification.log`), full acceptance `303 passed in 2851.27s`
(`20261216T180957Z-run-acceptance.log`). The orchestrator checked each of these result
lines in the logs.

All 17 acceptance locks (REFAC-004 to REFAC-010, FEAT-001 to FEAT-010) printed `lock OK`
after verification (checked by the verifier and again by the orchestrator; console output,
not logged).

### Criteria

| Criterion | How | Verdict |
|---|---|---|
| Acceptance criteria of the spec | tested (locked acceptance suite) | pass |
| V-01 | manually verified, twice (below) | pass |
| V-02 | verifier reading of the diff | pass |

No criterion is `formal` (nothing is proved) and none is `eval`.

### V-01 (manually verified)

`cd examples/text/shakespeare && OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MPLBACKEND=Agg ../../../.venv/bin/python shakespeare_gpt.py --experts 4 --expert-top-k 2`

| Run | Wall time | Valid loss/token per epoch | Last perplexity |
|---|---|---|---|
| Orchestrator (`.work/FEAT-010/v01-orchestrator.txt`) | 479 s | 2.0819, 1.8337, 1.7520, 1.7220, 1.7131 | 5.55 |
| Verifier (its report) | 478 s | the same five values | 5.55 |

Run line: `shakespeare gpt: chars=200000 vocab=62 train_windows=22492 valid_windows=312 parameters=311238`.
Conditions: under 25 minutes; last valid loss/token below the first, below the unigram
value 3.3186 and below 2.0. All met. For comparison (no condition in the spec): the plain
run of FEAT-008 ended at 1.7535 (perplexity 5.77) in 276 s. An earlier orchestrator attempt
on 2026-12-16 was cut off by a machine restart and left no result.

Beyond the locked tests the verifier checked: validation with bool, 0, negative, float,
string, list and numpy values, and that it happens before any layer is added; the default
model against `gpt.py` loaded from `f30bf15` (layers, parameter names, shapes and logits
bit-identical); one `MixtureOfExperts` instance per block with `units` and `activation`
reaching every expert; loss and gradients agreeing across numpy and torch in `manual` and
`auto` mode; `generate` with experts on both backends; save and load with optimizer state,
and plain and MoE files refused in both directions; six bad option combinations of the
example; the example without the options equal to `--experts 0 --expert-top-k 0`.

## Findings

| ID | Severity | Finding | Status |
|---|---|---|---|
| F-01 | LOW (style) | The two new `add_argument` lines in `shakespeare_gpt.py` are not column-aligned with their neighbours (`default = 0,      help`, `type = int,  default`), against the convention in `CLAUDE.md`. No effect on behaviour. | fixed on the human's instruction, 2026-12-17 (below) |

### F-01 fix (after verification)

The human asked for F-01 to be fixed. The orchestrator re-spaced the `add_argument` block of
`shakespeare_gpt.py` (lines 18 to 36: one more space after each option name, so
`--expert-top-k` fits the column; whitespace only, no other character changed). This was
not re-verified by an independent verifier. Runs after the change, all on 2026-12-17:

| Suite | Result | Log |
|---|---|---|
| Unit | `708 passed` | `20261217T045830Z-run-unit.log` |
| Acceptance FEAT-010, quick set | `297 passed, 6 deselected` | `20261217T045835Z-run-acceptance.log` |
| Acceptance FEAT-008, quick set | `91 passed, 6 deselected` | `20261217T045906Z-run-acceptance.log` |
| Verifier's tests FEAT-008 | `53 passed` | `20261217T045928Z-run-verification.log` |
| Verifier's tests FEAT-010 | `40 passed` | `20261217T045953Z-run-verification.log` |
| Integration | `50 passed, 1 warning` | `20261217T050005Z-run-integration.log` |
| Regression | `730 passed, 4 warnings` | `20261217T050010Z-run-regression.log` |

The full acceptance run (with the six slow tests) and V-01 were not repeated after the
whitespace change.

## Not executed / not verified

- The earlier suites were not run standalone in full by the verifier (their quick sets were
  run by the implementer; the six slow FEAT-010 tests re-run them as subprocesses).
- `scripts/verify-feature.sh` as one command and `--e2e`: not executed.
- The Sphinx build of the docs: not executed (the `.rst` text was read).
- "Example output unchanged without the options" was not compared with output captured
  before the change; it rests on the locked tests and the comparison with
  `--experts 0 --expert-top-k 0`.
- The verifier did not examine `CLAUDE.md`.
- The pre-lock check against a throw-away reference (spec section 15) has no evidence log
  and is not part of this verification.

## Final status

**COMPLETE AND VERIFIED.** The one finding (F-01, LOW, style) was fixed on the human's
instruction on 2026-12-17; the fix is whitespace only and was checked by the runs listed
above, not by a second independent verification.
