# Completion report: REFAC-007

Backend refactor phase 7: differentiation engines. Numbers come from the evidence logs under
`.work/REFAC-007/evidence/` or from `docs/verification/REFAC-007-verification.md`.

## Implementation summary

- FR-01 to FR-03: `ztlearn/differentiation/` with `ManualEngine`, `TapeEngine` and
  `get_engine`; each engine has `gradients(model, objective, batch_data, batch_label)` and
  `release(model)`.
- FR-04: `manual` mode gives `ManualEngine`; `auto` mode gives the active backend's
  `auto_engine()` when the backend defines one, otherwise `TapeEngine`.
- FR-05: `train_on_batch` gets gradients only through `get_engine()`; nothing under
  `ztlearn/dl/` asks for the mode or imports the tape.
- FR-06: seeded training gives the numbers recorded from `23a88c2`, bit for bit, in both modes.
- FR-07: `docs/source/differentiation.rst` and `README.rst`; `CLAUDE.md` text supplied, not
  applied.

Phase 8 (PyTorch backend) is not started.

## Changes made

Nothing is committed; the work is in the working tree on branch `refac-007-engines`, above
commit `23a88c2`.

| File / component | Change |
|---|---|
| `ztlearn/differentiation/{__init__,manual,tape}.py` (new) | engines and `get_engine` |
| `ztlearn/dl/models/trainer.py` | calls the engine; the manual branch and the tape code moved out |
| `docs/source/differentiation.rst`, `README.rst` | engines |
| `tests/unit/test_differentiation_engines.py` (new) | 9 unit tests |
| `tests/acceptance/REFAC-006/test_static.py` | one line: `ztlearn/differentiation/` added to the allowed list (approved, re-locked) |
| `docs/architecture/backend-refactor-roadmap.md` | eight phases |

Layers, activations, objectives, `ztlearn/autodiff/` and `ztlearn/backend/` are unchanged.
New dependencies: none. Version unchanged (2.0.0).

## Test results

Run by the independent verifier.

| Layer | Passed | Failed | Skipped | Not executed | Evidence |
|---|---|---|---|---|---|
| Acceptance | 95 | 0 | 0 | 0 | verifier acceptance log (verification report) |
| Unit | 354 | 0 | 0 | 0 | verification report |
| Integration | | | | all: the task has no integration tests | |
| End-to-end | | | | not applicable; not run | |
| Regression | 368 | 0 | 0 | 0 | verification report |
| Verifier gap tests | 4 | 0 | 0 | 0 | `20261212T165115Z` verification log |

The verifier's first run of its own gap tests failed (`20261212T165026Z`) because one of its
tests patched the wrong method; it corrected its test and the rerun passed. That was a
defect of the verifier's test, not of the implementation.

The orchestrator's own run: `20261212T162735Z-run-acceptance.log` (95 passed),
`20261212T163752Z-run-unit.log` (354), `20261212T163754Z-run-regression.log` (368).
`scripts/verify-feature.sh REFAC-007` prints `RESULT: INCOMPLETE` because integration is not
executed.

The acceptance suite runs, as subprocesses, the unit and regression suites,
`tests/test_conv_pool.py` and the REFAC-004, REFAC-005 and REFAC-006 acceptance suites in
the default mode, and the unit, regression and REFAC-005 suites with `ZTLEARN_DIFF=auto`.

## Acceptance criteria

| ID | Method | Observed | Status |
|---|---|---|---|
| AC-01 to AC-13 (MANDATORY) | tested | Locked acceptance suite passed | Met |
| V-01 | verifier reading | `trainer.py` has no tape code | Met |
| V-02 | verifier reading | No forbidden file changed; REFAC-006 changed by the one allowed line | Met |
| V-03 | orchestrator measurement, read by the verifier | Best-minimum ratios at most about 1.03 | Met |

## Independent verification

- Did independent verification occur? Yes, one fresh-context pass.
- Verdict: **PASS**. No CRITICAL, HIGH or MEDIUM finding.
- Finding (LOW): `plain_state` is a public static helper on `TapeEngine`; a naming matter.
- Not verified by the verifier: it did not rerun the benchmark and did not read every
  acceptance test line by line.
- Remediation cycles used: 0 / 3.
- Security review: not required (medium risk).

## Benchmark

`benchmark-interleaved.txt`: commit `23a88c2` (scratch worktree) and the current tree run
alternately, 3 rounds of 7 repeats, float32, both modes. Load average 7.7 at the start, 12.0
at the end. Best minimum times:

| Case | `23a88c2` | Current |
|---|---|---|
| CNN 8×8, `manual` | 39.1 ms | 37.5 ms |
| CNN 28×28, `manual` | 486.0 ms | 500.5 ms |
| CNN 8×8, `auto` | 45.1 ms | 45.2 ms |
| CNN 28×28, `auto` | 552.8 ms | 562.8 ms |

All within 1.03 times (target at most 1.10).

## Manual verification for the human

```bash
scripts/verify-feature.sh REFAC-007
```

Expected: every suite PASSED except integration NOT_EXECUTED. It takes about 10 minutes.

## Outstanding risks and limitations

- Noted by the orchestrator, not raised by the verifier: `get_engine` finds the backend's
  `auto_engine` by reading the backend package's private variable `_active_module`. It
  works; a public accessor on the backend package would be more robust and should be
  considered when phase 8 adds the first backend that defines `auto_engine`.
- `auto_engine` is exercised only with a test engine; no real backend defines one until
  phase 8.
- No way to force the tape on a backend that has its own engine (out of scope).
- Each phase's acceptance suite re-runs the earlier suites, so a full run now takes about 10
  minutes and will grow with phase 8.
- Not tested at engine level (covered elsewhere or by the verifier's gap tests): see
  section 15 of the spec.
- The long examples remain not executed.
- Proof assumptions: none. Evals: none.
- Human approvals still required:
  1. Apply the `CLAUDE.md` text from "Proposed CLAUDE.md text" in
     `.work/REFAC-007/implementation-report.md`.
  2. Still open: sign-off on the conditional passes of REFAC-001 to REFAC-006; deletion of
     the obsolete acceptance directories and locks of REFAC-001 to REFAC-003; where batched
     recurrent maths goes.

## Definition of Done

- [x] Agreed requirements are implemented
- [x] Acceptance lock intact; every MANDATORY criterion VERIFIED with evidence
- [x] Relevant suites executed and passed (integration NOT_EXECUTED: the task has none)
- [x] Regression suite passed
- [x] Independent verification verdict PASS
- [x] No open CRITICAL or HIGH findings
- [x] Limitations disclosed above
- [ ] Docs updated where behaviour changed: Sphinx and README yes; `CLAUDE.md` no
- [x] Required human approvals obtained (Gate B not required)

## Final status

**VERIFIED, AWAITING HUMAN ACCEPTANCE**

The verdict is PASS, but the status is not COMPLETE AND VERIFIED because one item of the
Definition of Done is open: `CLAUDE.md` still describes the library as it was before the
refactor, and only the human may edit it.
