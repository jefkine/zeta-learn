# Completion report: FEAT-002

Seven backend functions for the language-model layers. Every number below comes from an
evidence log under `.work/FEAT-002/evidence/` or from
`docs/verification/FEAT-002-verification.md`.

## Implementation summary

Both backends gained the same seven functions, with numpy's result types as the rule.

- `sin(x)`, `cos(x)`, `erf(x)`: elementwise, following the existing float rule.
- `tril(x, k = 0)`: lower triangle of the last two axes.
- `cumsum(x, axis = None)`: numpy's dtype rule.
- `take_along_axis(x, indices, axis)`: numpy semantics, including negative indices,
  broadcasting and the error types.
- `argsort(x, axis = -1, descending = False)`: int64, stable, lower index first among ties in
  both directions.
- The numpy tape has a rule for the first six (in `RULES`); `argsort` is in `INFO`.
- Each backend's `__all__` went from 112 to 119 names, existing order kept.

## Changes made

| File / component | Change |
|---|---|
| `ztlearn/backend/numpy_backend.py` | the seven functions; `erf` uses `scipy.special` |
| `ztlearn/backend/torch_backend.py` | the seven functions |
| `ztlearn/autodiff/rules.py` | six rules, `argsort` in `INFO`; the `take_along_axis` gradient scatters through `B.index_add` |
| `docs/source/backend.rst` | signatures and descriptions |
| `tests/unit/test_feat002_backend_functions.py`, `tests/integration/test_feat002_torch_functions.py` (new) | implementer's tests |
| `tests/unit/NUMPY_ONLY.md` | one row added; **outside the spec's section 6 list** (see below) |
| `tests/acceptance/REFAC-008/test_functions.py` | conformance cases for the seven functions added; planned in spec section 7, human re-locked |
| `tests/acceptance/REFAC-010/test_static_docs.py`, `tests/acceptance/FEAT-001/test_static_docs.py` | the `__all__` comparison now ignores names added later; planned in spec section 7, human re-locked |

New dependencies: none (`scipy` was already required).

## Test results

Final runs, by the independent verifier (`EVIDENCE_TAG=verifier`).

| Layer | Passed | Failed | Skipped | Not executed | Evidence |
|---|---|---|---|---|---|
| Acceptance (incl. 6 slow) | 3331 | 0 | 0 | 0 | `20261214T025739Z-verifier-acceptance.log` |
| Unit | 436 | 0 | 0 | 0 | `20261214T033639Z-verifier-unit.log` |
| Integration | 29 | 0 | 0 | 0 | `20261214T033643Z-verifier-integration.log` |
| End-to-end | | | | not applicable | |
| Regression | 450 | 0 | 0 | 0 | `20261214T033645Z-verifier-regression.log` |
| Verifier gap tests | 25 | 0 | 0 | 0 | `20261214T025838Z-verifier-verification.log` |

The implementer's own full acceptance run before verification: 3331 passed
(`20261213T151639Z-run-acceptance.log`).

## Acceptance criteria

| ID | Method | Expected | Observed | Evidence | Status |
|---|---|---|---|---|---|
| AC-01 to AC-15 | tested | spec section 10 | all tests passed | `20261214T025739Z-verifier-acceptance.log` | VERIFIED |
| V-01 | orchestrator measurement | new / base (`cf4503e`) at most 1.05 | cnn 8x8 0.997, cnn 28x28 1.005, rnn 1.020, gru 1.013, lstm 1.030 (best minimum of 5 alternating runs) | `.work/FEAT-002/evidence/v01/*.json` | VERIFIED from the files; not re-measured by the verifier |
| V-02 | verifier reading | changes confined to section 6 and section 7 | as expected, plus the `NUMPY_ONLY.md` row, judged justified | verification report | VERIFIED |

No criterion is `formal` or `eval`.

## Independent verification

- Did independent verification occur? Yes, by a fresh-context agent given only
  `.work/FEAT-002/verifier-brief.md`.
- Verdict: **PASS**. No CRITICAL, HIGH or MEDIUM findings.
- LOW notes: `take_along_axis` with mismatched non-axis sizes is unspecified and was not
  tested; no stale count statement was found in `CLAUDE.md`.
- Remediation cycles used: 0 / 3 after verification.
- Security review: not required (medium risk).

### The file outside the spec's list

The implementer's first full acceptance run printed `1 failed, 3330 passed`
(`20261213T143741Z-run-acceptance.log`). Locked REFAC-009 `test_ac05` requires every unit
test that uses the `numpy_only` fixture to be listed in `tests/unit/NUMPY_ONLY.md`, and the
new unit test of the tape rules uses it. The implementer added the one row. The spec missed
this guard. No test and no criterion changed; the verifier judged the row justified.

## Manual verification for the human

```bash
scripts/verify-feature.sh FEAT-002
```

Expected output: `RESULT: PASSED`, with every suite PASSED (20 to 40 minutes). If something
fails, open the log path shown in the summary table.

## Outstanding risks and limitations

- Not verified: the speed measurement was not repeated by the verifier. The rnn and lstm
  ratios are 2 to 3 percent inside the limit, which is within run-to-run noise.
- Unspecified and untested behaviour: NaN order in `argsort`; 0-d input to `argsort` and
  `cumsum`; float or bool indices and mismatched non-axis sizes in `take_along_axis`.
- Evidence gap: the implementer's quick runs of REFAC-009 and REFAC-010 got the same log
  name (one-second timestamps), so the REFAC-009 log was overwritten. The orchestrator
  re-ran it: 7 passed, 22 deselected (`20261214T025613Z-run-acceptance.log`).
- Environmental limitations: the machine was suspended during the implementer's final run,
  so that run's wall time says nothing.
- `numpy_backend` now imports `scipy.special` when it loads.
- The verifier brief names `1682a61` as the diff base; the verifier used `cf4503e`, the
  correct base.
- Known defect, not caused by this task: the REFAC-004 state leak described in
  `FEAT-001-completion.md` is still open. Each suite was run in its own process.
- Assumptions: those of spec section 15.
- Proof assumptions: none. Prover backend: not used. Evals: none.
- Technical debt: a new unit test that uses `numpy_only` needs a row in
  `tests/unit/NUMPY_ONLY.md`; later specs must list that file.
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
