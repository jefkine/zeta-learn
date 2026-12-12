# Completion report: REFAC-004

Backend refactor phase 4: float type, randomness and speed. Numbers come from the evidence
logs under `.work/REFAC-004/evidence/` or from `docs/verification/REFAC-004-verification.md`,
except where a line says otherwise.

## Implementation summary

- FR-01 to FR-03: `floatx()` defaults to float32; creation and random functions, initializers
  and parameters follow it; the trainer and the gradient-trained estimators convert their data
  to it; scalar maths functions return Python floats for Python numbers.
- FR-04, FR-05: the numpy backend owns one generator, seeded by `B.seed`; no call of numpy's
  global random stream is left under `ztlearn/`; explicit seed arguments keep their values.
- FR-06: every optimizer steps in place through backend functions, with state and scratch
  arrays made on the first step.
- FR-07: recurrent layers, `SoftPlus` and the optimizer's decay build their helper objects once.
- FR-08: `minibatches` is a generator; `num_batches` added; `evaluate(verbose = True)` works.
- FR-09: `benchmarks/cnn_batch.py --floatx`, seeded with `B.seed`.
- FR-10: the REFAC-002 and REFAC-003 acceptance tests, carried under substitutions S1 to S12.
- FR-11: `docs/source/backend.rst` and `README.rst` updated; `CLAUDE.md` text supplied, not applied.

Phases 5 and 6 are not started. Batched recurrent maths is not assigned to any phase.

## Changes made

Against commit `a045fdc`: 16 files under `ztlearn/` (365 insertions, 160 deletions) and 14
files among `tests/unit`, `tests/test_conv_pool.py`, `benchmarks`, `README.rst` and
`docs/source` (112 insertions, 52 deletions), plus new files. Nothing is committed; the work is
in the working tree on branch `refac-004-float-random-speed`.

| File / component | Change |
|---|---|
| `ztlearn/backend/numpy_backend.py` | float32 default, generator and `seed`, scalar results, float32 dropout mask, new in-place-or-return functions (`idiv`, `iaddscaled`, `add_into`, `subtract_into`, `multiply_into`, `divide_into`, `square_into`, `sqrt_into`, `abs_into`, `maximum_into`) |
| `ztlearn/optimizers.py`, `decayers.py` | in-place step; one cached decay object; `Decay.value(epoch)` no longer changes the base rate |
| `ztlearn/dl/models/trainer.py` | batch conversion, float loss and accuracy, generator batches, `evaluate` |
| `ztlearn/utils/data_utils.py`, `utils/__init__.py` | `minibatches` generator, `num_batches` |
| `ztlearn/dl/layers/recurrent/*`, `activations.py`, `initializers.py`, `convolutional.py` | objects built once; `identity` follows `floatx`; `ConvLoop2D` bias gradient is an owning array |
| `ztlearn/ml/**` | data converted to `floatx` |
| `benchmarks/cnn_batch.py`, `docs/source/backend.rst`, `README.rst` | as above |
| `tests/unit/` | new: `test_backend_phase4.py`, `test_slice2_optimizers_batches.py`, `test_slice3_built_once_and_float.py`; existing files changed as described below |

No example script changed. New dependencies: none. Version unchanged (2.0.0).

## Test results

Run by the independent verifier.

| Layer | Passed | Failed | Skipped | Not executed | Evidence |
|---|---|---|---|---|---|
| Acceptance | 1,284 | 0 | 0 | 0 | `20261212T134931Z-verifier-acceptance.log` |
| Unit | 310 | 0 | 0 | 0 | verification report |
| Integration | | | | all: the task has no integration tests | |
| End-to-end | | | | not applicable; not run | |
| Regression | 310 | 0 | 0 | 0 | verification report |
| Verifier gap tests | 12 | 0 | 0 | 0 | `20261212T135318Z-verifier-verification.log` |
| `tests/test_conv_pool.py` | 32 | 0 | 0 | 0 | verifier's direct run, no log |

The orchestrator's own run: `20261212T134600Z-run-acceptance.log` (1,284 passed),
`20261212T134720Z-run-unit.log` (310 passed), `20261212T134721Z-run-regression.log`.
`scripts/verify-feature.sh REFAC-004` prints `RESULT: INCOMPLETE` because integration is not
executed.

## Acceptance criteria

| ID | Method | Observed | Status |
|---|---|---|---|
| AC-01 to AC-29 (MANDATORY) | tested | Locked acceptance suite 1,284 passed, no skips. Includes the carried suites (AC-26), the 20 short examples, and the digits CNN at 97% or more (AC-27) | Met |
| V-01 | verifier reading | Carried-suite changes are listed in `CARRIED.md` and look plausible; not compared byte for byte | Partly verified |
| V-02 | verifier reading | The float32 dropout mask makes no float64 array of its size | Met |
| V-03 | verifier reading | `Sigmoid({})` is no longer built per call; recurrent layers and the decay cache their objects | Met |
| V-04 | verifier reading | Partly verified; one finding (F-02 below), covered by a human approval | Partly verified |
| V-05 | orchestrator measurement | Made; see "Benchmark". Not reviewed by the verifier | Met (measurement made) |

The verifier did not read every acceptance test for vacuity and did not separately read the
accuracy AC-27 printed. The implementer reports four further unseeded runs of
`digits_cnn.py` at 98.82, 99.16, 99.49 and 99.16 percent
(`.work/REFAC-004/implementation-report-slice3.md`; no evidence log).

## Independent verification

- Did independent verification occur? Yes, one fresh-context pass.
- Verdict: **CONDITIONAL PASS**. No CRITICAL, HIGH or MEDIUM finding.
- Findings, all LOW:
  - F-01: Nesterov was not in the verifier's own comparison of update rules with `a045fdc`
    (the other seven optimizers match at relative `1e-10` over 6 steps). AC-16 covers it.
  - F-02: existing unit tests that asserted equality with numpy's global stream were rewritten
    to assert backend-generator behaviour, which is outside S1/S2/S5/S7. The human approved
    this for seven named tests on 2026-12-12, during implementation; the spec was not changed
    or re-locked for it. One more existing assertion was changed (`test_identity_and_constants`
    now asserts `floatx()`), which follows from S2.
  - F-03: unshuffled `minibatches` yields views of the caller's arrays, where it yielded
    copies. Not forbidden by the spec; listed under limitations.
  - F-04: empty integration suite.
- Remediation cycles used: 0 / 3.
- Security review: not required (medium risk).

## Benchmark

`benchmark-interleaved.txt`: commit `a045fdc` (scratch worktree) and the current tree run
alternately, 3 rounds of 7 repeats. The machine was loaded throughout (load average 10 at the
start, 17 at the end), so medians are unreliable; best minimum times over the three rounds:

| Case | `a045fdc` float64 | Current float64 | Current float32 |
|---|---|---|---|
| CNN 28×28 | 1,031.5 ms | 933.9 ms | 460.7 ms |
| CNN 8×8 | 60.4 ms | 64.9 ms | 33.9 ms |

- float32 at 28×28: 0.45 times `a045fdc` (target at most 0.85): met.
- float64 at 28×28: 0.91 times; at 8×8: 1.07 times (target at most 1.10): met on best
  minimum, but the 8×8 rounds ranged from 64.9 to 75.3 ms against 60.4 to 96.2 ms, so a small
  slowdown at 8×8 in float64 is neither shown nor excluded.

## Manual verification for the human

```bash
scripts/verify-feature.sh REFAC-004
.venv/bin/python benchmarks/cnn_batch.py --repeats 10 --warmup 2                    # idle machine
.venv/bin/python benchmarks/cnn_batch.py --floatx float64 --repeats 10 --warmup 2
```

Expected: every suite PASSED except integration NOT_EXECUTED.

## Outstanding risks and limitations

- Deliberate behaviour changes (spec section 5): float32 default; `np.random.seed` no longer
  controls the library and a given seed gives different numbers than before; the optimizer
  step writes into `p.value`; `minibatches` is a generator.
- Behaviour changes not written in the spec:
  - `LogisticRegression.predict` returns its rounded 0/1 values in `floatx` instead of `int64`.
  - Unshuffled `minibatches` yields views of the caller's arrays (F-03); writing into a batch
    would change the dataset. Library code does not write into batches.
  - `Decay.value(epoch)` no longer changes the base learning rate.
- Untested functionality: the long examples (GAN, autoencoder, MNIST, fashion, CIFAR, text)
  remain not executed. The notebooks were not touched. The GAN scripts draw their own noise
  with `np.random`, which `B.seed` does not control.
- Speed: measured on a loaded machine; see above.
- Earlier suites: `tests/acceptance/REFAC-002/` and `REFAC-003/` and their locks are now
  obsolete, like REFAC-001's; `scripts/verify-all.sh` fails on them until the human deletes them.
- Known defects left alone: `eucledian_norm`, `ConvToeplitzMat` (see REFAC-003 report).
- Proof assumptions: none. Evals: none.
- Human approvals still required:
  1. Sign-off on this CONDITIONAL PASS.
  2. Apply the `CLAUDE.md` text from "Proposed CLAUDE.md text" in
     `.work/REFAC-004/implementation-report-slice3.md`.
  3. Delete the obsolete acceptance directories and locks of REFAC-001 to REFAC-003.
  4. Decide where batched recurrent maths goes.
  5. Still open: sign-off on REFAC-001 to REFAC-003.

## Definition of Done

- [x] Agreed requirements are implemented
- [x] Acceptance lock intact; every MANDATORY criterion VERIFIED with evidence (V-01 and V-04 partly, by reading)
- [x] Relevant suites executed and passed (integration NOT_EXECUTED: the task has none)
- [x] Regression suite passed
- [ ] Independent verification verdict PASS (or CONDITIONAL PASS with human sign-off): sign-off pending
- [x] No open CRITICAL or HIGH findings
- [x] Limitations disclosed above
- [ ] Docs updated where behaviour changed: Sphinx and README yes; `CLAUDE.md` no
- [x] Required human approvals obtained (Gate B not required)

## Final status

**VERIFIED, AWAITING HUMAN ACCEPTANCE**
