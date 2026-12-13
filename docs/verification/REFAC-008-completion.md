# Completion report: REFAC-008

Backend refactor phase 8: PyTorch backend (CPU). Numbers come from the evidence logs under
`.work/REFAC-008/evidence/` or from `docs/verification/REFAC-008-verification.md`.

## Implementation summary

- FR-01: `ZTLEARN_BACKEND=torch` / `B.set_backend('torch')` select
  `ztlearn/backend/torch_backend.py`. numpy stays the default; torch is imported only when
  selected; selecting it without PyTorch installed raises `ImportError`.
- FR-02, FR-03: the torch backend has the numpy backend's function list, with numpy's values
  and result types, its own random generator, weight files and the network primitives.
- FR-04: in `manual` mode layers, activations, objectives and optimizers give numpy's results
  on torch.
- FR-05: `ztlearn/backend/torch_engine.py` gets gradients from `torch.autograd`; the tape is
  not used on torch and says so if called.
- FR-06, FR-07: training, seeding, float types, frozen layers, save and load work on torch;
  weight files load across backends.
- FR-08: numpy behaviour unchanged (phase 4 to 7 suites pass).
- FR-09: benchmark `--backend`, `setup.py` extra `torch`, docs. `CLAUDE.md` text supplied,
  not applied.

GPU support is out of scope by the human's decision of 2026-12-13.

## Changes made

Nothing is committed; the work is in the working tree on branch `refac-008-torch-backend`,
above commit `811297e`.

| File / component | Change |
|---|---|
| `ztlearn/backend/torch_backend.py`, `torch_engine.py` (new) | backend and `torch.autograd` engine; max pooling routes ties to the first maximum under autograd |
| `ztlearn/backend/__init__.py` | registers `torch`; `get_auto_engine()`; no tape dispatch on a backend with its own engine |
| `ztlearn/differentiation/__init__.py` | uses `B.get_auto_engine()` (the private read of REFAC-007 is gone) |
| `ztlearn/autodiff/tape.py` | `record()` / `gradient()` raise `RuntimeError` on a backend with its own engine |
| `ztlearn/dl/models/sequential.py` | one line: `summary()` counts through `B.size` |
| `ztlearn/utils/data_utils.py` | four normalisation helpers convert their input first |
| `ztlearn/utils/plot_utils.py` | four image helpers convert to numpy before plotting |
| `benchmarks/cnn_batch.py`, `setup.py`, `docs/source/backend.rst`, `docs/index.rst`, `README.rst` | option, extra, docs |
| `tests/integration/` (new: 2 files, conftest) | 21 torch tests |
| `tests/acceptance/REFAC-008/`, `tests/verification/REFAC-008/` | acceptance and verifier tests |

No layer, activation, objective or optimizer file changed. `numpy_backend.py` is unchanged.
No example script changed. New dependency: `torch` (optional; 2.15.0 CPU build installed in
`.venv` with the human's approval).

## Test results

Run by the independent verifier (`docs/verification/REFAC-008-verification.md`).

| Layer | Passed | Failed | Skipped | Not executed | Evidence |
|---|---|---|---|---|---|
| Acceptance | 4989 | 0 | 161 | 0 | `20261213T053340Z-verifier-acceptance.log` |
| Unit | 354 | 0 | 0 | 0 | verification report |
| Integration | 21 | 0 | 0 | 0 | verification report |
| End-to-end | | | | not applicable; not run | |
| Regression | 389 | 0 | 0 | 0 | verification report |
| Verifier gap tests | 8 | 0 | 0 | 0 | verification report |

Skips: 159 list-variant cases that have no array argument to convert (by design, spec
section 15), and 2 cases that ask for `log` or `sqrt` of a negative Python number.

The orchestrator's own run: `20261213T051611Z-run-acceptance.log` (4989 passed, 161
skipped), `20261213T053323Z-run-unit.log` (354), `20261213T053324Z-run-integration.log` (21),
`20261213T053326Z-run-regression.log` (389); `scripts/verify-feature.sh REFAC-008` printed
`RESULT: PASSED`.

The acceptance suite includes, as subprocesses, the numpy suites (unit, regression,
`tests/test_conv_pool.py`, REFAC-007 acceptance, which runs REFAC-004 to REFAC-006) and the
examples on torch: 20 short scripts in `manual` mode and 5 in `auto` mode, `digits_cnn.py`
at 97.00% or more in each.

## Acceptance criteria

| ID | Method | Observed | Status |
|---|---|---|---|
| AC-01 to AC-23 (MANDATORY) | tested | Locked acceptance suite passed | Met |
| V-01 | verifier run (sampled) plus orchestrator grouping | see below | Met, with the limitation below |
| V-02 | verifier reading | Changes outside the backend are small portability fixes; no existing test file changed | Met |
| V-03 | verifier reading and tests | No thread count, no global torch seed, no argument writes | Met |
| V-04 | orchestrator measurement | see Benchmark | Met; **not confirmed by the verifier**, which did not find the evidence file |

### V-01: the earlier unit and regression suites on torch

`tests/unit` and `tests/regression` with `ZTLEARN_BACKEND=torch`: 191 failed, 177 passed, in
`manual` and in `auto` mode, the same failing tests in both (logs `v01-torch-manual.log`,
`v01-torch-auto.log`; direct pytest runs, not `scripts/` runs).

The verifier classified a sample and found only test-side causes. After its report the
orchestrator grouped all 191 by error message (not an independent check):

| Count | Cause | Class |
|---|---|---|
| 63 | the unit tests' layer helper assigns a numpy array into a tensor | test assumes numpy |
| 41 | result type compared with a numpy type (`torch.float32 == np.float32`) | test assumes numpy |
| 31 | numpy array combined with a tensor by `@`, `-`, `*` in the test | test assumes numpy |
| 22 | numpy functions or attributes used on tensors (`np.sum`, `np.all`, `.copy`, `.base`, `.size`, `transpose`) | test assumes numpy |
| 16 | tests of ztlearn's tape, which is not used on torch (13 raise the intended `RuntimeError`, 3 pass tape variables to the backend) | test of a numpy-only feature |
| 12 | identity with a numpy array or a numpy-backend function expected (`is`) | test assumes numpy |
| 3 | tests that expect `TapeEngine` or its numbers in `auto` mode | test of a numpy-only feature |
| 3 | single cases: numpy inputs passed straight to an objective (hinge) or to `minibatches`; dtype name printed by the test with `str` | test assumes numpy |

No defect was found in this grouping. The hinge case was checked separately: with tensors as
input the derivative works; the failure comes from the test's numpy inputs. The implementer's
earlier run of the same suites did expose three defects (in `pad`, `embedding_backward` and
`min_max`), which were fixed in slice 2.

## Independent verification

- Did independent verification occur? Yes, one fresh-context pass.
- Verdict: **CONDITIONAL PASS**. No CRITICAL, HIGH or MEDIUM finding.
- Conditions: (1) the human accepts the V-01 classification or has it triaged fully; (2) the
  speed evidence is supplied (it is, below).
- Findings (LOW): F-01 V-01 classified by sampling; F-02 161 skips where the spec mentions
  159; F-03 `autodiff.record()` raises when the block is entered, `gradient(fn)` when called.
- Remediation cycles used: 1 / 3 (before verification, from the orchestrator's own run).
- Security review: not required (medium risk).

## Corrections during delivery

1. **One locked test was wrong** (`test_ac13_dropout_masks_and_running_statistics_carry_no_graph`):
   it compared running statistics recorded before they exist. Corrected with the human's
   approval and re-locked. The orchestrator's first proposed correction was itself
   incomplete (same batch twice leaves the statistics unchanged); the second uses a different
   batch. Recorded in spec section 15.
2. **Remediation 1**: the orchestrator told implementers to put torch tests in `tests/unit/`
   with `importorskip`; a carried REFAC-002 criterion forbids `skip` in that directory, so
   the REFAC-004 suite failed (`20261213T045513Z-run-acceptance.log`: 1 failed, 4988 passed).
   The two files moved to `tests/integration/`. Spec section 11 says "unit tests ... that
   skip when torch is absent"; they are integration tests instead.
3. One line in `ztlearn/dl/models/sequential.py` was changed by the slice 3 implementer
   outside its assigned files; reviewed and accepted by the orchestrator as a portability fix.

## Benchmark

`benchmark-interleaved.txt`: commit `811297e` (scratch worktree) and the current tree run
alternately, 3 rounds of 7 repeats, float32, under `-W error::RuntimeWarning`. Load average
3.9 at the start, 14.1 at the end (1-minute), up to 25 over the period. Best minimum times:

| Case | numpy `811297e` | numpy current | torch current |
|---|---|---|---|
| CNN 8×8, `manual` | 33.7 ms | 32.8 ms | 16.5 ms |
| CNN 28×28, `manual` | 472.2 ms | 463.9 ms | 204.7 ms |
| CNN 8×8, `auto` | 38.9 ms | 39.6 ms | 18.9 ms |
| CNN 28×28, `auto` | 590.9 ms | 540.3 ms | 210.9 ms |

numpy: at most 1.02 times (target at most 1.10). torch has no target. Rounds varied widely
under this load; the torch figures are indicative.

## Manual verification for the human

```bash
scripts/verify-feature.sh REFAC-008
cd examples/digits && MPLBACKEND=Agg ZTLEARN_BACKEND=torch ZTLEARN_DIFF=auto ../../.venv/bin/python digits_cnn.py
```

Expected: `RESULT: PASSED` (about 20 minutes); the example prints a `Model Accuracy` of at
least 97%.

## Outstanding risks and limitations

- **The earlier suites are not required on torch** (spec section 11, a deviation from the
  source spec agreed at Gate A). 191 of the 368 earlier unit and regression tests fail on
  torch for the reasons above. The torch backend is covered by its own conformance suite.
- On torch, components do not accept numpy arrays directly: backend functions and the trainer
  convert, but a numpy array passed straight to a layer's or objective's `forward` can fail.
  Models used through `fit`, `predict`, `evaluate` are unaffected.
- Results on torch are tensors; the sequence examples print `tensor([...])`.
- CPU only. No device API. Not run on any GPU.
- Untested differences from numpy, reported by the implementer: `reciprocal` of integer
  tensors returns floats; `exp` of booleans gives float64 where numpy gives float16.
- PyTorch prints NNPACK messages to stderr on this CPU; they are not Python warnings.
- With torch imported in the same process, three existing tests emit a torch
  `FutureWarning` (they walk every live object); harmless.
- Speed was measured on a loaded machine.
- The long examples and the notebooks remain not executed.
- Proof assumptions: none. Evals: none.
- Human approvals still required:
  1. Accept the V-01 classification (the verifier's condition 1).
  2. Apply the `CLAUDE.md` text from "Proposed CLAUDE.md text" in
     `.work/REFAC-008/implementation-report-slice3.md` (and the earlier phases' texts).
  3. Still open: sign-off on the conditional passes of REFAC-001 to REFAC-006; deletion of
     the obsolete acceptance directories and locks of REFAC-001 to REFAC-003; where batched
     recurrent maths and GPU support go.

## Definition of Done

- [x] Agreed requirements are implemented
- [x] Acceptance lock intact; every MANDATORY criterion VERIFIED with evidence (V-04 by the orchestrator's measurement, not confirmed by the verifier)
- [x] Relevant suites executed and passed
- [x] Regression suite passed
- [x] Independent verification verdict PASS or CONDITIONAL PASS (conditions listed above)
- [x] No open CRITICAL or HIGH findings
- [x] Limitations disclosed above
- [ ] Docs updated where behaviour changed: Sphinx and README yes; `CLAUDE.md` no
- [x] Required human approvals obtained (Gate B not required)

## Final status

**VERIFIED, AWAITING HUMAN ACCEPTANCE**

The verdict is CONDITIONAL PASS: the human has to accept the classification of the earlier
suites' failures on torch, and `CLAUDE.md` has not been updated.
