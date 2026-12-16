# Completion report: FEAT-008

Shakespeare GPT example with per-token loss and perplexity. Medium risk. Base commit
`88a3e4a`, branch `feat-008-shakespeare-gpt`. Written by the orchestrator on 2026-12-16.
Evidence logs are under `.work/FEAT-008/evidence/`.

## Implementation summary

- `perplexity(loss, length = 1)` in `ztlearn/utils/tokenizer.py`, exported from
  `ztlearn.utils`: `exp(loss / length)` for a loss summed over `length` tokens; a list or
  tuple gives a list; 0-d backend arrays (what `fit` returns on torch) are accepted; a result
  too large for a float is `inf`.
- `examples/text/shakespeare/shakespeare_gpt.py`: trains a character-level `GPT` on the
  Shakespeare text already in the repository, prints the training and validation loss per
  token and the validation perplexity after each epoch, then prints generated text. Options
  with defaults; no download, no plot, no file written.
- Docs: `docs/source/ztlearn.utils.rst` explains per-token loss and perplexity and how to
  run the example.

## Changes made

| File | Change |
|---|---|
| `ztlearn/utils/tokenizer.py` | +43 lines: `import math`; `real_loss` (validation helper, not exported) and `perplexity` appended |
| `ztlearn/utils/__init__.py` | +2 inserted lines |
| `docs/source/ztlearn.utils.rst` | +14 lines |
| `examples/text/shakespeare/shakespeare_gpt.py` | new |
| `tests/unit/test_feat008_perplexity.py`, `tests/integration/test_feat008_example_torch.py` | new (implementer) |
| `tests/regression/test_feat008_remediation.py` | new (remediation cycle 1) |
| `tests/acceptance/FEAT-008/` | new, locked (97 tests, 6 slow) |
| `tests/verification/FEAT-008/` | verifiers' tests (`test_gaps.py`, `test_cycle2.py`) and the V-01 record of cycle 2 |
| `CLAUDE.md` | note (excluded from git) |

No locked file of an earlier task changed. No backend, layer or model file changed.

## Verification

Independent verification ran twice, each time with a fresh verifier given only the
mechanical brief.

**Cycle 1: CONDITIONAL PASS** (`docs/verification/FEAT-008-verification-cycle1.md`).
Acceptance `97 passed` (`20261216T110046Z-verifier-acceptance.log`); gap tests
`3 failed, 31 passed` (`20261216T105936Z-verifier-verification.log`). Findings F-01 to F-03
below went back to an implementer.

**Remediation cycle 1.** Regression tests reproducing the findings were logged failing
first: `8 failed, 749 passed, 5 warnings` (`20261216T112607Z-run-regression.log`), then
passing: `757 passed, 5 warnings` on the first configuration and `679 passed` in each of the
other three (`20261216T112719Z-run-regression.log`). Full acceptance after the fix:
`97 passed in 1711.28s` (`20261216T113018Z-run-acceptance.log`).

**Cycle 2: PASS** (`docs/verification/FEAT-008-verification.md`).

| Suite | Executed | Passed | Failed | Skipped | Log |
|---|---|---|---|---|---|
| Acceptance FEAT-008 (incl. 6 slow) | 97 | 97 | 0 | 0 | `20261216T120544Z-verifier-acceptance.log` |
| Verifiers' tests | 53 | 53 | 0 | 0 | `20261216T120339Z-verifier-verification.log` |
| Unit | 657 | 657 | 0 | 0 | `20261216T120411Z-verifier-unit.log` |
| Integration | 46 | 46 | 0 | 0 | `20261216T120416Z-verifier-integration.log` (1 warning) |
| Regression, four configurations | 757 / 679 / 679 / 679 | all | 0 | 0 | `20261216T120428Z-verifier-regression.log` |

All 15 acceptance locks (REFAC-004 to REFAC-010, FEAT-001 to FEAT-008) printed `lock OK`
after cycle 2 (checked by the verifier and again by the orchestrator).

### Criteria

| Criterion | How | Verdict |
|---|---|---|
| AC-01 to AC-10 | tested (locked acceptance suite) | pass |
| V-01 | default run, orchestrator and both verifiers | pass |
| V-02 | verifier reading of the diff | pass |
| V-03 (optional) | verifier reading | pass |

No criterion is `formal` (nothing is proved) and none is `eval`.

### V-01, the default run

Numpy, 4 threads, default options. The three runs printed identical lines:

```text
shakespeare gpt: chars=200000 vocab=62 train_windows=22492 valid_windows=312 parameters=112190
epoch 1/5: train loss/token 2.4086 | valid loss/token 2.1589 | valid perplexity 8.66
epoch 2/5: train loss/token 1.8056 | valid loss/token 1.9005 | valid perplexity 6.69
epoch 3/5: train loss/token 1.6116 | valid loss/token 1.8028 | valid perplexity 6.07
epoch 4/5: train loss/token 1.5239 | valid loss/token 1.7836 | valid perplexity 5.95
epoch 5/5: train loss/token 1.4664 | valid loss/token 1.7535 | valid perplexity 5.77
```

| Run | Wall time | Load average at start | Record |
|---|---|---|---|
| Orchestrator (before the remediation) | 276 s | 5.10 | `.work/FEAT-008/v01-orchestrator.txt` |
| Verifier, cycle 1 | 210 s | 6.08 | `docs/verification/FEAT-008-verification-cycle1.md` |
| Verifier, cycle 2 (final code) | 176.6 s | 3.15 | `tests/verification/FEAT-008/v01-cycle2/` |

Unigram loss per token of the training text on the validation targets: 3.3186. Pass
conditions: under 600 s; last validation loss per token 1.7535 below the first (2.1589),
below 3.3186 and below 2.0. All hold. The orchestrator did not repeat the run after the
remediation; the cycle 2 verifier did, on the final code.

## Findings

| ID | Severity | Finding | Status |
|---|---|---|---|
| F-01 | MEDIUM | `--temperature -1` trained every epoch, then failed in `generate` with a traceback | fixed in remediation 1, confirmed in cycle 2 |
| F-02 | LOW | `perplexity(10**400)` raised `OverflowError` instead of returning `inf` | fixed, confirmed |
| F-03 | LOW | `--batch-size 0` gave a traceback from `fit` | fixed, confirmed |
| N-01 | LOW | `tokenizer.py` has a second public-looking function, `real_loss`, that the spec does not name; it is not exported | accepted by the human, 2026-12-16 |
| N-02 | LOW | a negative `--top-k` is treated as "no top-k"; the spec does not define the case | accepted by the human, 2026-12-16 |

Other option values the spec leaves undefined and that run without error (cycle 1
observations): `--validation 1.5`, `--epochs 0`, `--lr 0`.

## Not executed / not verified

- `--e2e` and `scripts/verify-feature.sh` as one command: not executed (the suites were run
  one by one).
- The Sphinx build of the docs: not executed.
- The earlier acceptance suites as standalone full runs by the verifier: not executed; they
  ran inside the six slow AC-10 tests, and the implementer ran their quick sets
  (`20261216T1009*` to `20261216T1014*` logs) before the remediation.
- Printed numbers on torch were checked only through the acceptance and integration tests.
- The pre-lock check against a throw-away reference (spec section 15) has no evidence log
  and is not part of this verification.

## Final status

**COMPLETE AND VERIFIED.** The human accepted findings N-01 and N-02 as they are on
2026-12-16.
