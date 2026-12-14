# Completion report: FEAT-003

GELU and SiLU activations, last-axis `LayerNormalization` and `RMSNorm`. Every number below
comes from an evidence log under `.work/FEAT-003/evidence/` or from
`docs/verification/FEAT-003-verification.md` (cycle 2) and
`docs/verification/FEAT-003-verification-cycle1.md`.

## Implementation summary

- FR-01, FR-02: activations `gelu` (class `GELU`, exact form with `erf`) and `silu` / `swish`
  (class `SiLU`), elementwise, with hand-written derivatives.
- FR-03: `LayerNormalization(eps = 1e-5)` over the last axis, `gamma` and `beta` per feature.
- FR-04: `RMSNorm(eps = 1e-6)` over the last axis, `gamma` only.
- FR-05, FR-06: both layers have a hand-written `backward`, train in `auto` mode on both
  backends, are exported, saved, loaded and frozen like other layers.
- FR-07: docs and docstrings with equations and references.
- FR-08: `LayerNormalization1D` and everything else unchanged; no backend function added.

## Changes made

| File / component | Change |
|---|---|
| `ztlearn/activations.py` | `GELU`, `SiLU`; registry names `gelu`, `silu`, `swish` |
| `ztlearn/dl/layers/normalization.py` | `LayerNormalization`, `RMSNorm`, shared `check_eps` |
| `ztlearn/dl/layers/__init__.py` | exports the two layers |
| `docs/source/ztlearn.dl.layers.rst` | section naming the new layers and activations |
| `tests/unit/test_feat003_gelu_silu_norms.py`, `tests/integration/test_feat003_torch.py` (new) | implementer's tests |
| `tests/acceptance/REFAC-004/test_float_type.py` | two layer cases added; spec section 7, human re-locked |
| `tests/acceptance/REFAC-006/a6common.py` | two layer configurations and a lookup helper added; section 7, re-locked |
| `tests/acceptance/REFAC-006/test_components.py` | three activation names appended to the test list and the guard; section 7, re-locked |
| `tests/acceptance/REFAC-008/test_components.py` | one line extending `ACT_NAMES`; section 7, re-locked |

New dependencies: none. Nothing under `ztlearn/backend/` or `ztlearn/autodiff/` changed.

## Test results

Final runs, by the second independent verifier (`EVIDENCE_TAG=verifier2`), after the
remediation.

| Layer | Passed | Failed | Skipped | Not executed | Evidence |
|---|---|---|---|---|---|
| Acceptance (incl. 9 slow) | 535 | 0 | 0 | 0 | `20261214T055050Z-verifier2-acceptance.log` |
| Unit | 505 | 0 | 0 | 0 | `20261214T062411Z-verifier2-unit.log` |
| Integration | 32 | 0 | 0 | 0 | `20261214T062414Z-verifier2-integration.log` |
| End-to-end | | | | not applicable | |
| Regression | 519 | 0 | 0 | 0 | `20261214T062417Z-verifier2-regression.log` |
| Verifiers' gap tests (both cycles) | 143 | 0 | 0 | 0 | `20261214T062408Z-verifier2-verification.log` |

Earlier runs: the implementer's full acceptance run before verification, 535 passed
(`20261214T041626Z-run-acceptance.log`); the first verifier's, 535 passed
(`20261214T045922Z-verifier-acceptance.log`), with its gap tests at 4 failed, 31 passed
(`20261214T052802Z-verifier-verification.log`), which was finding F-01.

## Acceptance criteria

| ID | Method | Expected | Observed | Evidence | Status |
|---|---|---|---|---|---|
| AC-01 to AC-14 | tested | spec section 10 | all tests passed | `20261214T055050Z-verifier2-acceptance.log` | VERIFIED |
| V-01 | measurement | new / base (`97c1770`) at most 1.05 | three sets, below; one ratio of the first set is over the limit | `v01/`, `v01-second/`, `tests/verification/FEAT-003/v01-verifier/` | VERIFIED by the verifier's own measurement; the first set's exceedance accepted by the human as noise (F-02) |
| V-02 | verifier reading | changes confined to sections 6 and 7 | as expected | verification report | VERIFIED |
| V-03 (optional) | verifier reading | equations and the four references | present | verification report | VERIFIED |

V-01 ratios (best minimum new / best minimum base):

| Benchmark | Orchestrator, 5 rounds, machine under load | Orchestrator, 10 rounds | Verifier, 6 rounds |
|---|---|---|---|
| cnn 8x8 | 1.038 | 1.028 | 1.038 |
| cnn 28x28 | 1.000 | 1.005 | 0.936 |
| rnn | **1.069** | 0.983 | 0.986 |
| gru | 1.013 | 1.000 | 0.933 |
| lstm | 0.970 | 1.000 | 1.034 |

The two orchestrator sets were taken before the F-01 change, which touched only the `eps`
check; the verifier's set was taken after it. The verifier's files are raw benchmark output
kept under `tests/verification/FEAT-003/v01-verifier/` (a role hook refused a new directory
under the evidence folder); they were not written by a `scripts/` runner.

No criterion is `formal` or `eval`.

## Independent verification

- Did independent verification occur? Yes, twice, each by a fresh-context agent given only
  `.work/FEAT-003/verifier-brief.md` (the second could also read the first one's report).
- Verdict, cycle 1: CONDITIONAL PASS, findings F-01 and F-02 (both LOW).
- Verdict, cycle 2: **CONDITIONAL PASS**. No CRITICAL, HIGH or MEDIUM findings. F-01 closed.
- Remediation cycles used: 1 / 3.
- Security review: not required (medium risk).

Findings:

- **F-01 (LOW, closed).** The `eps` check accepted only the builtin `int` and `float`, so a
  numpy scalar such as `np.float32(1e-5)` raised `ValueError` although spec section 9 says a
  number greater than 0 is accepted. Fixed: any real number greater than 0 is accepted and
  stored as a Python `float`. No test or criterion changed.
- **F-02 (LOW, accepted by the human on 2026-12-14: "yes, accepted").** The rnn ratio of the first speed set is
  1.069. That set was taken right after a 39-minute test run, with a load average of 14 to
  16. The 10-round repeat and the verifier's own measurement are within the limit for all
  five benchmarks, and the change touches no code the benchmarks run.
- **F-03 (LOW, observation).** For `eps` inputs the spec does not cover: `inf` and `Decimal`
  are rejected, `Fraction` is accepted, a numpy bool is rejected, an integer reads back as a
  float.

## Manual verification for the human

```bash
scripts/verify-feature.sh FEAT-003
```

Expected output: `RESULT: PASSED`, with every suite PASSED (about 35 minutes). If something
fails, open the log path shown in the summary table.

## Outstanding risks and limitations

- Before Gate A the orchestrator ran the acceptance suite against a throw-away reference
  implementation in a scratch copy, to check the tests themselves (spec section 15). It has
  no evidence log, was deleted, and was not shown to the implementer.
- `Dense` accepts 2-D input only. The new layers work on `(batch, time, features)`, but a
  feed-forward block over such an input needs a last-axis `Dense`, which a later task must
  add. AC-10 was reworded for this before Gate A (spec section 15).
- Untested: mixed `floatx` and input dtype for the layers; activations given Python lists
  (the existing ones do not accept them either).
- The earlier acceptance suites ran only as the slow tests inside the FEAT-003 suite in the
  final cycle; the implementer ran their quick sets separately before verification.
- Known defect, not caused by this task: the REFAC-004 state leak described in
  `FEAT-001-completion.md` is still open.
- Assumptions: those of spec section 15.
- Proof assumptions: none. Prover backend: not used. Evals: none.
- Technical debt: `LayerNormalization1D` stays next to the new class, with different maths
  and no `eps` validation.
- Human approvals still required: none.

## Definition of Done

- [x] Agreed requirements are implemented
- [x] Acceptance lock intact; every MANDATORY criterion VERIFIED with evidence
- [x] Relevant suites executed and passed (none NOT_EXECUTED without justification)
- [x] Regression suite passed
- [x] Independent verification verdict PASS (CONDITIONAL PASS; its one condition, F-02, was accepted by the human)
- [x] No open CRITICAL or HIGH findings
- [x] Limitations disclosed above
- [x] Docs updated where behaviour changed
- [x] Required human approvals obtained (Gate A, three re-locks, acceptance of F-02)

## Final status

**COMPLETE AND VERIFIED**
