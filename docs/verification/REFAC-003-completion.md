# Completion report: REFAC-003

Backend refactor phase 3: backend module and numpy backend. Numbers come from the evidence
logs under `.work/REFAC-003/evidence/` or from `docs/verification/REFAC-003-verification.md`,
except where a line says otherwise.

## Implementation summary

- FR-01: `ztlearn/backend/` with `set_backend`, `get_backend`, selection by `ZTLEARN_BACKEND`,
  and `numpy_backend.py`.
- FR-02: the function surface of spec section 4.2, plus documented extra functions the
  library needs (for example `power`, `std`, `expand_dims`, `linalg_*`, `index_update`,
  `random_state`, `randint`).
- FR-03: convolution, max and average pooling, and embedding as backend primitives with an
  opaque cache; `Conv2D`, the pooling layers and `Embedding` call them.
- FR-04, FR-05: no file under `ztlearn/` outside the backend, the dataset loaders and
  `plot_utils.py` imports numpy or writes into an array in place.
- FR-06: numpy backend rules (dtype preserved, no `np.add.at`, slice-based convolution and
  pooling, C-contiguous primitive results, no thread setting).
- FR-07: behaviour unchanged; the REFAC-002 acceptance suite passes untouched.
- FR-08: `docs/source/backend.rst`; proposed `CLAUDE.md` text supplied, not applied.

Phases 4 to 6 are not started.

## Changes made

28 tracked files under `ztlearn/` changed against commit `cd5a1c6` (640 insertions, 893
deletions), plus new files. Nothing is committed; the work is in the working tree on branch
`refac-003-backend`.

| File / component | Change |
|---|---|
| `ztlearn/backend/__init__.py`, `numpy_backend.py`, `reference.py`, `windows.py` (new) | Backend, primitives, reference im2col, padding helpers |
| `ztlearn/utils/im2col_utils.py`, `conv_utils.py` | Re-export from the backend; no numpy |
| `ztlearn/dl/layers/**` | All maths through `B`; primitives; no in-place writes |
| `activations.py`, `objectives.py`, `optimizers.py`, `initializers.py`, `regularizers.py`, `decayers.py`, `dl/models/trainer.py` | Through `B`; Python-float hyperparameters |
| `ztlearn/ml/**`, `toolkit/optviz.py`, `utils/data_utils.py`, `sequence_utils.py`, `text_utils.py` | Through `B` |
| `docs/source/backend.rst` (new), `docs/index.rst` | Backend page |
| `tests/unit/` | New files only: `test_backend_extras.py`, `test_a1_layers.py`, `test_a2_recurrent.py`, `test_b_slice.py`, `test_c_utils_and_ml.py`, `test_r1_backend_aliasing.py` |

New dependencies: none. Version unchanged (2.0.0).

## Test results

Final run by the second independent verifier, after the remediation.

| Layer | Passed | Failed | Skipped | Not executed | Evidence |
|---|---|---|---|---|---|
| Acceptance | 514 | 0 | 0 | 0 | verifier acceptance log (`*-verifier-acceptance.log`, latest) |
| Unit | 230 | 0 | 0 | 0 | verifier unit log, same run |
| Integration | | | | all: the task has no integration tests | |
| End-to-end | | | | not applicable; not run | |
| Regression | 230 | 0 | 0 | 0 | verifier regression log, same run |
| Verifier gap tests | 9 | 0 | 0 | 0 | verifier verification log, same run |
| `tests/test_conv_pool.py` | 32 | 0 | 0 | 0 | verification report |
| REFAC-002 acceptance suite (inside AC-18) | 244 | 0 | 0 | 0 | first verifier's run; covered by the acceptance suite in the second |

The orchestrator's own run after the remediation: `20261212T103607Z-run-acceptance.log`,
`20261212T103722Z-run-verification.log`, `20261212T103723Z-run-unit.log`,
`20261212T103724Z-run-regression.log`. `scripts/verify-feature.sh REFAC-003` prints
`RESULT: INCOMPLETE` because integration is not executed.

## Acceptance criteria

| ID | Method | Observed | Status |
|---|---|---|---|
| AC-01 to AC-23 (MANDATORY) | tested | Locked acceptance suite 514 passed. Includes same-numbers-as-`cd5a1c6` within `1e-9` (AC-17), the read-only run (AC-15), the syntax scans (AC-13, AC-14) and the untouched REFAC-002 suite with its example scripts (AC-18) | Met |
| V-01 | verifier reading (grep) | No array `+=` or subscript write outside the backend | Met |
| V-02 | verifier reading | Convolution and pooling use slice copies only | Met |
| V-03 | verifier `git diff` | No change to `tests/unit` tracked files, `tests/test_conv_pool.py`, `tests/acceptance/REFAC-002` | Met |
| V-04 | verifier reading and test | Package `__getattr__` serves only names in `__all__`; no dispatcher | Met |

The verifiers did not audit each acceptance assertion individually. `backend.rst` was checked
only through the keyword test of AC-22.

## Independent verification

- Did independent verification occur? Yes, two fresh-context passes. The first report is kept
  in `.work/REFAC-003/history/verification-cycle1.md`, out of the second verifier's view.
- Verdict: **CONDITIONAL PASS** (second pass). No CRITICAL or HIGH finding.
- Pass 1 finding (LOW), remediated: `max_pool2d_forward` kept in its cache the array it
  returned. The implementer found and fixed three cases: the max-pooling output, the
  max-pooling input when unpadded, and the convolution weights view. Regression tests in
  `tests/unit/test_r1_backend_aliasing.py` (7 of 10 failed before the fix, all pass after;
  the before-fix log `.work/REFAC-003/r1-backend-before-fix.log` holds only the summary lines).
- Pass 2 findings: F-01 (LOW) speed comparison not run by the verifier, see below; F-02 (LOW)
  regularizer weights are Python floats by reading only; F-03 (LOW) `sequential.py` reads
  `parameter.value.size`, an attribute section 4.4 rule 4 does not list; F-05 (INFO) the gap
  test file already existed from pass 1 and was reused.
- Remediation cycles used: 1 / 3.
- Security review: not required (medium risk).

## Benchmark

The machine was loaded during every run (load average between 4 and 20), so medians are not
reliable. The phase 2 commit (`cd5a1c6`, from a scratch git worktree) and the current tree
were run alternately, 7 repeats each, after the remediation
(`benchmark-interleaved-after-r1.txt`):

| Round | `cd5a1c6` 8×8 median / min | Current 8×8 median / min | `cd5a1c6` 28×28 median / min | Current 28×28 median / min |
|---|---|---|---|---|
| 1 | 270.3 / 244.6 ms | 67.9 / 60.9 ms | 1,030.9 / 939.7 ms | 1,428.9 / 989.0 ms |
| 2 | 67.0 / 60.1 ms | 76.7 / 60.9 ms | 987.5 / 948.1 ms | 1,165.5 / 977.0 ms |
| 3 | 110.5 / 67.9 ms | 69.6 / 62.0 ms | 1,319.6 / 961.0 ms | 1,001.9 / 962.7 ms |

Minimum times, the figure least affected by load, are within about 5% of each other at both
sizes (28×28: 939.7 to 961.0 ms before, 962.7 to 989.0 ms after). Medians swing by more than
the 15% threshold in both directions, so the spec's median criterion is **not decided**. The
earlier single recorded runs (`benchmark-before.json` on a quiet machine, `benchmark-after.json`
under load) are not comparable with each other.

## Manual verification for the human

```bash
scripts/verify-feature.sh REFAC-003
.venv/bin/python benchmarks/cnn_batch.py --repeats 10 --warmup 2      # idle machine
git stash -u && .venv/bin/python benchmarks/cnn_batch.py --repeats 10 --warmup 2 && git stash pop   # same, on cd5a1c6
```

Expected: every suite PASSED except integration NOT_EXECUTED.

## Outstanding risks and limitations

- Speed: undecided, as above. The aliasing fix adds copies on every batch (one output copy per
  max-pooling layer, one input copy when it is unpadded, one weights copy per convolution).
- Untested functionality: the long examples remain not executed, as in REFAC-002. The 20 short
  example scripts run inside AC-18.
- Behaviour changes to confirm: `relu`, `leaky_relu` and `linear` derivatives keep the input
  float type (float64 results unchanged); `Objective.clip` renamed `clip_predictions` with
  `clip` kept as an alias; `clip_gradients` returns a new array instead of clipping in place;
  `Pool.window_slices`, `pool_forward`, `pool_backward` and some layer attributes removed;
  `ConvLoop2D` backward differs from before by about `1e-16` (summation order); `KMeans`
  copies its data once per iteration.
- Known defects not fixed: `B.sqrt` of a Python float returns a numpy float64 scalar, which
  would upcast a float32 array (the optimizers avoid it with `** 0.5`); `eucledian_norm`
  passes an argument combination numpy rejects (pre-existing); `ConvToeplitzMat` does not
  equal `Conv2D` (pre-existing).
- Design points for phase 4 and 6: `random_state` returns a numpy generator object and
  `index_update` copies its array; both are numpy-shaped and need a second look before a
  second backend exists. The hinge loss reads with an integer-array index.
- Environmental limitations: loaded machine for all timings.
- Proof assumptions: none. Evals: none.
- Human approvals still required:
  1. Sign-off on this CONDITIONAL PASS.
  2. Apply the `CLAUDE.md` text from "Proposed CLAUDE.md text" in
     `.work/REFAC-003/implementation-report-slice-c.md` (and the still-pending REFAC-002 text).
  3. Still open from REFAC-002: its sign-off, and deletion of `tests/acceptance/REFAC-001/`
     and `docs/specifications/REFAC-001.lock`.

## Definition of Done

- [x] Agreed requirements are implemented
- [x] Acceptance lock intact; every MANDATORY criterion VERIFIED with evidence
- [x] Relevant suites executed and passed (integration NOT_EXECUTED: the task has none)
- [x] Regression suite passed
- [ ] Independent verification verdict PASS (or CONDITIONAL PASS with human sign-off): sign-off pending
- [x] No open CRITICAL or HIGH findings
- [x] Limitations disclosed above
- [ ] Docs updated where behaviour changed: Sphinx yes; `CLAUDE.md` no
- [x] Required human approvals obtained (Gate B not required)

## Final status

**VERIFIED, AWAITING HUMAN ACCEPTANCE**
