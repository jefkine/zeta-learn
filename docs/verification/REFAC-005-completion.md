# Completion report: REFAC-005

Backend refactor phase 5: save and load. Numbers come from the evidence logs under
`.work/REFAC-005/evidence/` or from `docs/verification/REFAC-005-verification.md`.

## Implementation summary

- FR-01 to FR-03: `Sequential.save_weights` and `load_weights`; a model saved and loaded into
  a fresh model of the same architecture gives identical predictions.
- FR-04, FR-05: `Optimizer.state_dict` and `load_state_dict`; `optimizer = True` on save and
  load, so resumed training matches uninterrupted training.
- FR-06, FR-07: plain `.npz` files written and read through `B.save_arrays` and
  `B.load_arrays`; loading never unpickles.
- FR-08: `docs/source/backend.rst` and `README.rst`; `CLAUDE.md` text supplied, not applied.

Phase 6 is not started.

## Changes made

Against commit `ac4c41e`: 8 existing files changed (344 insertions, 2 deletions), plus new
files. Nothing is committed; the work is in the working tree on branch `refac-005-save-load`.

| File / component | Change |
|---|---|
| `ztlearn/backend/numpy_backend.py` | `save_arrays`, `load_arrays` (`allow_pickle = False`) |
| `ztlearn/dl/models/sequential.py` | `save_weights`, `load_weights` |
| `ztlearn/dl/layers/base.py`, `normalization.py` | `buffers`, `load_buffers`; batch normalisation exposes `running_mean`, `running_var` |
| `ztlearn/optimizers.py` | `state_dict`, `check_state_dict`, `load_state_dict`; one condition added in `step` |
| `docs/source/backend.rst`, `README.rst` | new sections |
| `tests/unit/test_save_load.py` (new) | 11 unit tests |

New dependencies: none. Version unchanged (2.0.0).

## Test results

Run by the independent verifier.

| Layer | Passed | Failed | Skipped | Not executed | Evidence |
|---|---|---|---|---|---|
| Acceptance | 201 | 0 | 1 | 0 | `20261212T141258Z-verifier-acceptance.log` |
| Unit | 321 | 0 | 0 | 0 | verification report |
| Integration | | | | all: the task has no integration tests | |
| End-to-end | | | | not applicable; not run | |
| Regression | 321 | 0 | 0 | 0 | verification report |
| Verifier gap tests | 2 | 0 | 0 | 0 | verification report |

The skipped test is the AC-13 "missing state name" case for `SGD`, which keeps no state
(spec section 15). The acceptance suite re-runs the REFAC-004 acceptance suite, the unit
suite and `tests/test_conv_pool.py` as subprocesses (AC-21).

The orchestrator's own run: `20261212T141113Z-run-acceptance.log` (201 passed, 1 skipped),
`20261212T141246Z-run-unit.log` (321 passed), `20261212T141247Z-run-regression.log`.
`scripts/verify-feature.sh REFAC-005` prints `RESULT: INCOMPLETE` because integration is not
executed.

## Acceptance criteria

| ID | Method | Observed | Status |
|---|---|---|---|
| AC-01 to AC-22 (MANDATORY) | tested | Locked acceptance suite passed | Met |
| V-01 | verifier reading | Only `BatchNormalization` has inference-relevant state outside its parameters; it is exposed through `buffers()` | Met |
| V-02 | verifier reading | One condition added in `Optimizer.step` (F-01); nothing else on the training path changed | Met with a caveat |
| V-03 | verifier reading | No existing file under `tests/unit` or `tests/acceptance/REFAC-004` changed | Met |

## Independent verification

- Did independent verification occur? Yes, one fresh-context pass.
- Verdict: **CONDITIONAL PASS**. No CRITICAL, HIGH or MEDIUM finding.
- Findings, all LOW:
  - F-01: `Optimizer.step` now also rebuilds a parameter's record when the number of work
    arrays differs from what the optimizer needs. State loaded from a dict has no work arrays,
    so resume needs it; it is still a change on the training path and needs the human's
    acceptance.
  - F-02: buffers load in the dtype of the layer's first parameter. No defect.
  - F-03: empty integration suite.
- Security check by the verifier: no `pickle`, `eval`, `exec` or `allow_pickle = True` in the
  new code; AC-18 (a file that would run code when unpickled is rejected) passes.
- Remediation cycles used: 0 / 3.
- Security review: not required (medium risk).

## Manual verification for the human

```bash
scripts/verify-feature.sh REFAC-005
```

Expected: every suite PASSED except integration NOT_EXECUTED.

## Outstanding risks and limitations

- Not saved, by design: the architecture, the loss, optimizer hyperparameters (learning rate,
  betas, decay settings) and the estimators of `ztlearn/ml`. To resume, the caller rebuilds
  the same model and optimizer and then loads.
- Loading is strict: no partial loading.
- Speed was not measured; the only training-path change is the condition of F-01, one length
  comparison per parameter per step.
- Loading a file under another backend is not tested until phase 6.
- Pre-existing, not changed: `ztlearn/datasets/cifar/cifar_10/cifar_10.py` unpickles files it
  downloads over `http`.
- The long examples remain not executed; no example uses save or load.
- Proof assumptions: none. Evals: none.
- Human approvals still required:
  1. Sign-off on this CONDITIONAL PASS, including F-01.
  2. Apply the `CLAUDE.md` text from "Proposed CLAUDE.md text" in
     `.work/REFAC-005/implementation-report.md`.
  3. Still open: sign-off on REFAC-001 to REFAC-004; deletion of the obsolete acceptance
     directories and locks of REFAC-001 to REFAC-003; where batched recurrent maths goes.

## Definition of Done

- [x] Agreed requirements are implemented
- [x] Acceptance lock intact; every MANDATORY criterion VERIFIED with evidence
- [x] Relevant suites executed and passed (integration NOT_EXECUTED: the task has none)
- [x] Regression suite passed
- [ ] Independent verification verdict PASS (or CONDITIONAL PASS with human sign-off): sign-off pending
- [x] No open CRITICAL or HIGH findings
- [x] Limitations disclosed above
- [ ] Docs updated where behaviour changed: Sphinx and README yes; `CLAUDE.md` no
- [x] Required human approvals obtained (Gate B not required)

## Final status

**VERIFIED, AWAITING HUMAN ACCEPTANCE**
