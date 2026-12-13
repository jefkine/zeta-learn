# Completion report: REFAC-009

Backend-neutral unit and regression tests. Numbers come from the evidence logs under
`.work/REFAC-009/evidence/` or from `docs/verification/REFAC-009-verification.md`.

## Implementation summary

- FR-01: `tests/unit` and `tests/regression` pass on numpy as before; all 368 test ids of
  commit `e52c32d` are still collected.
- FR-02: the same suites pass with `ZTLEARN_BACKEND=torch`, in `manual` and in `auto` mode,
  with nothing skipped. At `e52c32d` 191 of the 368 failed on torch.
- FR-03: 27 tests are numpy-only through the shared `numpy_only` fixture, listed with reasons
  in `tests/unit/NUMPY_ONLY.md`; 341 run on torch.
- FR-04: nothing weakened, with one disclosed change of form (see Findings).
- FR-05: the tests still detect injected faults on each backend.
- FR-06: no library defect was found; no file under `ztlearn/` changed.

## Changes made

Nothing is committed; the work is in the working tree on branch
`refac-009-backend-neutral-tests`, above commit `e52c32d`.

| File / component | Change |
|---|---|
| `tests/unit/conftest.py` | `numpy_only` fixture (selects numpy and float64, restores both) |
| `tests/unit/gradcheck.py`, `layer_adapter.py` | conversion helpers (`tensor`, `to_np`); helpers assign values instead of writing in place |
| 20 test files under `tests/unit/` | inputs through `B.asarray`, results through `B.to_numpy`, types compared by name; `test_r1_backend_aliasing.py` and `test_slice_c_seeds.py` unchanged |
| `tests/unit/NUMPY_ONLY.md` (new) | the 27 numpy-only tests and their reasons |
| `tests/regression/test_objectives_3d.py`, `tests/regression/data/objectives_aba47bc.py` (new) | the old module is committed (identical to `aba47bc:ztlearn/objectives.py`); the conditional skip is removed, so the test always runs |
| `tests/acceptance/REFAC-009/`, `tests/verification/REFAC-009/` | acceptance and verifier tests |

New dependencies: none.

## Test results

Run by the independent verifier.

| Layer | Passed | Failed | Skipped | Not executed | Evidence |
|---|---|---|---|---|---|
| Acceptance | 29 | 0 | 0 | 0 | `20261213T070424Z-verifier-acceptance.log` |
| Unit | 354 | 0 | 0 | 0 | `20261213T072039Z-verifier-unit.log` |
| Integration | 21 | 0 | 0 | 0 | `20261213T072041Z-verifier-integration.log` |
| End-to-end | | | | not applicable; not run | |
| Regression | 389 | 0 | 0 | 0 | `20261213T072043Z-verifier-regression.log` |
| Verifier gap tests | 2 | 0 | 0 | 0 | `20261213T071343Z-verifier-verification.log` |

The orchestrator's own run: `20261213T064741Z-run-acceptance.log` (29 passed),
`20261213T070402Z-run-unit.log` (354), `20261213T070404Z-run-integration.log` (21),
`20261213T070405Z-run-regression.log` (389); `scripts/verify-feature.sh REFAC-009` printed
`RESULT: PASSED`.

`tests/unit` and `tests/regression` in the four configurations (inside the acceptance suite,
and run directly by the verifier and by the orchestrator, without script logs): 368 passed in
each of numpy `manual`, numpy `auto`, torch `manual`, torch `auto`.

## Acceptance criteria

| ID | Method | Observed | Status |
|---|---|---|---|
| AC-01 to AC-11 (MANDATORY) | tested | Locked acceptance suite passed | Met |
| V-01 | verifier reading (sample) plus orchestrator count | see below | Met, with the limitation below |
| V-02 | verifier reading | No diff under `ztlearn/` | Met |
| V-03 (OPTIONAL) | measured | numpy 1.3 to 2.9 s, torch 3 to 17 s (limits 30 s and 60 s) | Met |

### V-01: nothing weakened

The verifier read the files that changed most and found no assertion removed and no tolerance
or expected literal changed; it did not read every line of all 24 files. The orchestrator
then compared every file of the two suites with its version at `e52c32d` by syntax tree (not
an independent check): 357 `assert` statements before and 357 after; 32 `pytest.raises` before
and after; no tolerance keyword value (`rtol`, `atol`, `abs`, `rel`, `h`, ...) removed or
changed in any file; no float literal that was present before is missing from any file.
Counting does not prove that each assertion still asserts the same thing; that rests on the
verifier's reading and on the sabotage tests (AC-08, AC-09).

## Independent verification

- Did independent verification occur? Yes, one fresh-context pass.
- Verdict: **CONDITIONAL PASS**. No CRITICAL, HIGH or MEDIUM finding.
- Findings (LOW):
  - F-1: in `test_conv_loop_bias_gradient_owns_its_data`, `grad.base is None` became
    `base is None or (not isinstance(base, np.ndarray) and B.size(base) == B.size(grad))`.
    Equivalent on numpy; on torch it accepts the tensor behind the numpy view, so it detects
    aliasing less well there than a torch-specific check would.
  - F-2: the `numpy_only` fixture also sets float64, beyond the spec text; harmless.
  - F-3: torch runs emit 4 `FutureWarning`s from tests that walk every live object; no filter
    was added.
- Limitations stated by the verifier: sampled reading of the diff; it relied on the
  acceptance suite for the sabotage and torch-blocked runs.
- Remediation cycles used: 1 / 3 (before verification, from the orchestrator's review).
- Security review: not required (medium risk).

## Corrections during delivery

1. Spec, before the lock: the conditional skip in the regression file was found by the test
   author; the spec was extended to commit the old module and remove the skip.
2. Remediation 1: the slice 2 implementer flagged that it had loosened one assertion (F-1's
   first form accepted a same-size view on numpy). The orchestrator's first proposed
   replacement (`base is grad`) was checked by the implementer, found false on torch, and not
   applied. The second form is the one in the tree; its numpy half was demonstrated by
   running (views and slices have an ndarray base and are rejected).

## Manual verification for the human

```bash
scripts/verify-feature.sh REFAC-009
ZTLEARN_BACKEND=torch .venv/bin/python -m pytest tests/unit tests/regression -q
ZTLEARN_BACKEND=torch ZTLEARN_DIFF=auto .venv/bin/python -m pytest tests/unit tests/regression -q
```

Expected: `RESULT: PASSED` (about 17 minutes); `368 passed` for each of the two torch runs.

## Outstanding risks and limitations

- `scripts/config.sh` still runs the suites on numpy only (human-owned file). The torch runs
  happen inside the REFAC-009 acceptance suite. To make them part of every run, add to the
  scripts or CI: the two torch commands above and
  `ZTLEARN_DIFF=auto .venv/bin/python -m pytest tests/unit tests/regression -q`.
- 27 tests remain numpy-only by design (tape, `TapeEngine`, numpy-backend internals).
- `tests/test_conv_pool.py` and the acceptance suites of REFAC-004 to REFAC-007 remain
  numpy-only (out of scope).
- F-1 above: the memory-ownership check is meaningful on numpy and weak on torch.
- A tape test leaves traced values alive until the next recording (observed by the
  implementer; not a torch matter; not changed).
- Proof assumptions: none. Evals: none.
- Human approvals still required: none for this task beyond accepting the conditional pass.
  Still open from before: sign-off on the earlier conditional passes.

## Definition of Done

- [x] Agreed requirements are implemented
- [x] Acceptance lock intact; every MANDATORY criterion VERIFIED with evidence
- [x] Relevant suites executed and passed
- [x] Regression suite passed
- [x] Independent verification verdict PASS or CONDITIONAL PASS (findings listed above)
- [x] No open CRITICAL or HIGH findings
- [x] Limitations disclosed above
- [x] Docs updated where behaviour changed: no behaviour changed; `NUMPY_ONLY.md` added
- [x] Required human approvals obtained (Gate A; Gate B not required)

## Final status

**VERIFIED, AWAITING HUMAN ACCEPTANCE**

The verdict is CONDITIONAL PASS: three LOW findings, and the verifier read a sample of the
diff, not every line.
