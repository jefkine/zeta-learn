# Completion report: FEAT-001

Composite layers and Residual. Every number below comes from an evidence log under
`.work/FEAT-001/evidence/` or from `docs/verification/FEAT-001-verification.md`.

## Implementation summary

A layer can now contain layers, and two containers use that.

- FR-01 to FR-03: `Layer.build_sublayer`, `sublayers`, `iter_layers`; sublayers are named
  `<parent.name>/<short_name>`; `parameters()` and the `trainable` setter cover descendants.
- FR-04, FR-05: `Stack` (a chain) and `Residual` (`x + chain(x)`), with hand-written
  `backward`; an `activation` argument on a child is expanded to an `Activation` child.
- FR-06: the model's `init_method` reaches nested layers.
- FR-07: `Sequential.all_layers()`; `save_weights` / `load_weights` cover nested parameters,
  buffers and optimizer state.
- FR-08: `release` of the tape engine and of the torch engine walks nested layers.
- FR-09: flat models are unchanged, bit-for-bit against values recorded from `1682a61`.
- FR-10: the layers page of the docs describes sublayers, `Stack` and `Residual`.

## Changes made

| File / component | Change |
|---|---|
| `ztlearn/dl/layers/base.py` | sublayer registration, naming and errors; recursive `parameters()` and `trainable`; `build` forgets earlier sublayers and leaves nothing registered when it fails |
| `ztlearn/dl/layers/containers.py` (new) | `Stack`, `Residual` |
| `ztlearn/dl/layers/__init__.py` | exports `Stack`, `Residual` |
| `ztlearn/dl/models/sequential.py` | `all_layers()`; initialiser passed to sublayers; save and load walk nested layers |
| `ztlearn/differentiation/tape.py`, `ztlearn/backend/torch_engine.py` | `release` walks nested layers from `model.layers` |
| `docs/source/ztlearn.dl.layers.rst`, `CLAUDE.md` | sublayers and containers described |
| `tests/unit/test_feat001_containers.py`, `tests/integration/test_feat001_containers_torch.py` (new) | implementer's tests |
| `tests/acceptance/REFAC-004/test_float_type.py` | two added cases (`Stack`, `Residual`); human approved, re-locked (spec section 15, correction 1) |
| `tests/acceptance/REFAC-006/a6common.py` | two added configurations and their import; human approved, re-locked (correction 3) |

New dependencies: none. No backend function was added.

## Test results

Final runs, by the independent verifier (`EVIDENCE_TAG=verifier`).

| Layer | Passed | Failed | Skipped | Not executed | Evidence |
|---|---|---|---|---|---|
| Acceptance (incl. 9 slow) | 185 | 0 | 0 | 0 | `20261213T133659Z-verifier-acceptance.log` |
| Unit | 415 | 0 | 0 | 0 | `20261213T135426Z-verifier-unit.log` |
| Integration | 23 | 0 | 0 | 0 | `20261213T135428Z-verifier-integration.log` |
| End-to-end | | | | not applicable | |
| Regression | 429 | 0 | 0 | 0 | `20261213T135430Z-verifier-regression.log` |
| Verifier gap tests | 10 | 0 | 0 | 0 | `20261213T135425Z-verifier-verification.log` |

The orchestrator's own full acceptance run before verification: 185 passed
(`20261213T131548Z-run-acceptance.log`).

## Acceptance criteria

| ID | Method | Expected | Observed | Evidence | Status |
|---|---|---|---|---|---|
| AC-01 to AC-16 | tested | spec section 10 | all tests passed | `20261213T133659Z-verifier-acceptance.log` | VERIFIED |
| V-01 | orchestrator measurement | new / base at most 1.05 | cnn 8x8 1.020, cnn 28x28 1.007, rnn 0.898, gru 0.987, lstm 0.964 (best minimum of 5 alternating runs) | `.work/FEAT-001/evidence/v01/*.json` | VERIFIED from the files; not re-measured by the verifier |
| V-02 | verifier reading | changes confined to section 6 plus the two approved test files | as expected | verification report | VERIFIED |
| V-03 (optional) | verifier reading | docstrings with equations and reference | present | verification report | VERIFIED |

No criterion is `formal` or `eval`.

## Independent verification

- Did independent verification occur? Yes, by a fresh-context agent given only
  `.work/FEAT-001/verifier-brief.md`.
- Verdict: **PASS**. No CRITICAL, HIGH or MEDIUM findings.
- LOW findings: V-01 was judged from the orchestrator's files and not re-measured; the three
  long examples were not run (the spec allows this).
- Remediation cycles used: 0 / 3 after verification. Before verification, the implementer's
  full acceptance run failed twice on `test_ac16_refac010_passes`; both causes were
  contradictions between locked suites, resolved by the approved corrections below, not by
  code changes to make a test pass.
- Security review: not required (medium risk).

### Corrections after Gate A (all human approved, all re-locked)

1. REFAC-004 `test_float_type.py`: a guard requires a float32 case for every exported layer
   class; cases for `Stack` and `Residual` added.
2. FEAT-001 `test_structure.py`: one assertion required new sublayer objects on a second
   build, which the spec does not ask for and which forced a deep copy of the caller's
   layers. Removed, and replaced by a test that the same instances are kept. The implementer
   then removed the deep copy.
3. REFAC-006 `a6common.py`: a guard requires a configuration for every exported layer class
   with its own `backward`; configurations for `Stack` and `Residual` added. The REFAC-006
   test that runs layers through the tape uses its own fixed list of 17 cases, so these two
   rows satisfy the guard but are not exercised there; FEAT-001's AC-03 and AC-04 check the
   containers' gradients.

## Manual verification for the human

```bash
scripts/verify-feature.sh FEAT-001
```

Expected output: `RESULT: PASSED`, with every suite PASSED (about 20 minutes). If something
fails, open the log path shown in the summary table.

## Outstanding risks and limitations

- Untested functionality: the three long examples; the speed measurement was not repeated by
  the verifier.
- Environmental limitations: none.
- Known defects (not caused by this task, reproduced on an untouched checkout of `1682a61`):
  running `tests/acceptance/REFAC-004` and an `auto`-mode CNN test in one pytest process
  fails with `'Variable' object has no attribute 'copy'` in `max_pool2d_forward`
  (`.work/FEAT-001/evidence/20261213T131227Z-run-acceptance.log`). Some REFAC-004 test
  leaves state behind. Each suite passes in its own process, which is how the scripts run
  them. The polluting test is not identified; it needs its own bug task.
- Assumptions: those of spec section 15.
- Proof assumptions: none. Prover backend: not used. Evals: none.
- Technical debt: `summary()` shows a composite as one row. Every later task that exports a
  layer class must add its case to the REFAC-004 and REFAC-006 tables and re-lock them.
- Human approvals still required: none (medium risk, no Gate B). Nothing is committed.

## Definition of Done

- [x] Agreed requirements are implemented
- [x] Acceptance lock intact; every MANDATORY criterion VERIFIED with evidence
- [x] Relevant suites executed and passed (none NOT_EXECUTED without justification)
- [x] Regression suite passed
- [x] Independent verification verdict PASS
- [x] No open CRITICAL or HIGH findings
- [x] Limitations disclosed above
- [x] Docs updated where behaviour changed
- [x] Required human approvals obtained (Gate A and three re-locks; Gate B not required)

## Final status

**COMPLETE AND VERIFIED**
