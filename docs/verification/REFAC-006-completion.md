# Completion report: REFAC-006

Backend refactor phase 6: automatic differentiation. Numbers come from the evidence logs
under `.work/REFAC-006/evidence/` or from `docs/verification/REFAC-006-verification.md`,
except where a line says otherwise.

## Implementation summary

- FR-01: the differentiation mode, `manual` (default) or `auto`, chosen with `ZTLEARN_DIFF`
  or `B.set_differentiation`.
- FR-02, FR-03: `ztlearn/autodiff/` with `Variable`, `record`, `backward`, `gradient`; in
  `auto` mode the backend's functions record on traced values, with every rule in one table.
- FR-04 to FR-06: in `auto` mode `train_on_batch` takes all gradients from the tape and calls
  no hand-written backward; every layer, activation and objective agrees between the modes;
  a layer without `backward` trains in `auto` mode.
- FR-07, FR-08: `manual` mode uses the backend's own functions unwrapped; inference records
  nothing and no traced value survives a batch.
- FR-09, FR-10: suites and short examples run in `auto` mode; benchmark `--diff`; docs page
  `docs/source/differentiation.rst`; `CLAUDE.md` text supplied, not applied.

Phase 7 (PyTorch backend) is not started.

## Changes made

Nothing is committed; the work is in the working tree on branch `refac-006-autodiff`, above
commit `aba47bc`.

| File / component | Change |
|---|---|
| `ztlearn/autodiff/{__init__,variable,tape,rules,dispatch}.py` (new) | the tape and the rule table |
| `ztlearn/backend/__init__.py` | mode selection; wrapped functions in `auto` mode only |
| `ztlearn/backend/numpy_backend.py` | `index_add`, `detach` |
| `ztlearn/dl/models/trainer.py` | the `auto` branch of `train_on_batch` |
| `ztlearn/dl/layers/base.py` | `Layer.backward` no longer abstract; raises `NotImplementedError` naming the class |
| `ztlearn/dl/layers/normalization.py` | running statistics detached from the record |
| `ztlearn/objectives.py` | losses sum over every non-batch axis (3-D fix) |
| `benchmarks/cnn_batch.py`, `docs/source/differentiation.rst`, `docs/source/backend.rst`, `docs/index.rst`, `README.rst` | option and docs |
| `tests/unit/test_autodiff_engine.py`, `test_autodiff_layers.py` (new), `tests/regression/test_objectives_3d.py` (new) | unit and regression tests |
| `docs/architecture/backend-refactor-roadmap.md` | seven phases |

No example script changed. New dependencies: none. Version unchanged (2.0.0).

## Test results

Run by the independent verifier.

| Layer | Passed | Failed | Skipped | Not executed | Evidence |
|---|---|---|---|---|---|
| Acceptance | 569 | 0 | 0 | 0 | `20261212T153512Z-verifier-acceptance.log` |
| Unit | 345 | 0 | 0 | 0 | verification report |
| Integration | | | | all: the task has no integration tests | |
| End-to-end | | | | not applicable; not run | |
| Regression | 359 | 0 | 0 | 0 | verification report |
| Verifier gap tests | 8 | 0 | 0 | 0 | verification report |
| REFAC-004 acceptance suite with `ZTLEARN_DIFF=auto` (V-03) | 1,284 | 0 | 0 | 0 | verifier's direct run, no log |

The orchestrator's own run: `20261212T152703Z-run-acceptance.log` (569 passed),
`20261212T153253Z-run-unit.log` (345), `20261212T153255Z-run-regression.log` (359), and
`refac004-under-auto.log` (REFAC-004 non-slow tests in `auto` mode: 1,248 passed, 36
deselected; a direct run). `scripts/verify-feature.sh REFAC-006` prints `RESULT: INCOMPLETE`
because integration is not executed.

The acceptance suite runs, as subprocesses: in the default mode the unit suite,
`tests/test_conv_pool.py` and the REFAC-004 and REFAC-005 acceptance suites (AC-23); with
`ZTLEARN_DIFF=auto` the unit suite, `tests/test_conv_pool.py` and the REFAC-005 suite
(AC-24), the 20 short examples and the digits CNN at 97% or more (AC-25).

## Acceptance criteria

| ID | Method | Observed | Status |
|---|---|---|---|
| AC-01 to AC-27 (MANDATORY) | tested | Locked acceptance suite passed | Met |
| AC-28 (OPTIONAL) | tested | Passed inside the suite | Met |
| V-01 | verifier reading | All rules in one registry in `ztlearn/autodiff/rules.py` | Met |
| V-02 | verifier reading | No existing test under `tests/unit`, REFAC-004 or REFAC-005 changed; forward changes are batch normalisation (detach), the objectives (sum axes) and the base `backward` | Met |
| V-03 | verifier run | REFAC-004 in `auto` mode: 1,284 passed, 0 failed | Met |
| V-04 | orchestrator measurement | See "Benchmark"; not seen by the verifier | Met (measurement made) |
| V-05 | verifier reading | No batch-normalisation function in the backend, no such rule in the table | Met |

The implementer reports the digits CNN at 99.33% in both modes
(`slice3-digits-cnn.log`, a direct run).

## Independent verification

- Did independent verification occur? Yes, one fresh-context pass, after the amendment.
- Verdict: **CONDITIONAL PASS**. No CRITICAL, HIGH or MEDIUM finding.
- Findings, all LOW:
  1. `index_add` and `detach` were added to the backend; additive, not listed in the spec.
  2. `BatchNormalization` calls `B.detach`: it does not read the mode, but the layer now
     knows that tracing exists.
  3. Empty integration suite.
- Remediation cycles after verification: 0 / 3.
- Security review: not required (medium risk).

## Changes of the specification after the first lock

All approved by the human on 2026-12-12 and re-locked twice; recorded in section 15 of the spec.

1. The first implementation made batch normalisation a backend primitive in order to pass a
   comparison with an absolute tolerance of `1e-12` after an optimizer step. The tolerance was
   wrong: rounding noise in a gradient that is zero in theory is amplified by the Adam family
   to about `5e-11`. The tolerance for comparisons after a step (parameters in AC-14 and
   AC-19, optimizer state in AC-14) is now `1e-9` absolute; the primitive was removed; V-05
   was added. The orchestrator's first correction missed two call sites, which cost a second
   re-lock. The per-layer gradient comparison (AC-13) keeps `1e-12`.
2. AC-12 was extended to 3-D predictions after the comparison of the modes showed that the
   objectives' loss value disagreed with their own derivative for 3-D predictions.

## Bug fixed in this task

For 3-D predictions the loss of `mse`, `huber`, `kld`, `hld`, `bce` and `cce` summed over the
time axis only, a factor of 1/classes against the derivative. Regression tests
`tests/regression/test_objectives_3d.py`: 11 failed before the fix
(`regression-3d-objectives-before.log`), 14 pass after (`regression-3d-objectives-after.log`).
Derivatives are unchanged; 2-D values are unchanged; the hinge loss is 2-D only and untouched.

## Benchmark

`benchmark-interleaved.txt`: commit `aba47bc` (scratch worktree) and the current tree run
alternately, 3 rounds of 7 repeats, float32. The machine was loaded (load average 6.5 at the
start, 15.5 at the end); best minimum times over the three rounds:

| Case | `aba47bc` | Current `manual` | Current `auto` |
|---|---|---|---|
| CNN 8×8 | 36.5 ms | 38.7 ms | 43.2 ms |
| CNN 28×28 | 449.1 ms | 473.8 ms | 552.2 ms |

- `manual`: 1.06 and 1.05 times `aba47bc` (target at most 1.10): met on best minimum; given
  the noise, a small slowdown is neither shown nor excluded.
- `auto`: 1.12 and 1.17 times current `manual`. No target. Recurrent models were not
  benchmarked; the implementer saw the GRU, LSTM and RNN examples take 12.5 s, 7.4 s and
  3.2 s in `auto` mode and did not time them in `manual` mode.

## Manual verification for the human

```bash
scripts/verify-feature.sh REFAC-006
ZTLEARN_DIFF=auto .venv/bin/python -m pytest tests/unit tests/acceptance/REFAC-004 -q
cd examples/digits && ZTLEARN_DIFF=auto MPLBACKEND=Agg ../../.venv/bin/python digits_cnn.py
```

Expected: every suite PASSED except integration NOT_EXECUTED; the example prints an accuracy
of at least 97%.

## Outstanding risks and limitations

- Behaviour change in `manual` mode: the reported loss for models with 3-D outputs (recurrent
  models) is larger by the number of classes for six objectives. Training is unchanged.
- Limits of the tape: first derivatives only; `pad` is differentiable for constant padding
  only and `astype` to float types only; the gradient of `index_update` is not exact when an
  index repeats; a float-valued backend function without a rule raises on a traced value.
  Not specified and not tested: a traced condition in `B.where`, `backward` given a plain
  array, a `Variable` built from an integer array.
- The standalone tape (`record`, `gradient`) works only in `auto` mode.
- The estimators of `ztlearn/ml` use hand-written gradients in both modes.
- Speed in `auto` mode is measured for the CNN only.
- The long examples remain not executed; notebooks not touched.
- Proof assumptions: none. Evals: none.
- Human approvals still required:
  1. Sign-off on this CONDITIONAL PASS.
  2. Apply the `CLAUDE.md` text from "Proposed CLAUDE.md text" in
     `.work/REFAC-006/implementation-report-slice3.md` (check it against the amendment: it
     was written before batch normalisation was traced again).
  3. Still open: sign-off on REFAC-001 to REFAC-005; deletion of the obsolete acceptance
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
