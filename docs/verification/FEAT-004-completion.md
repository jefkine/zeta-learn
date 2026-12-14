# Completion report: FEAT-004

Sparse categorical cross-entropy on logits with integer labels. Every number below comes
from an evidence log under `.work/FEAT-004/evidence/` or from
`docs/verification/FEAT-004-verification.md` (cycle 2) and
`docs/verification/FEAT-004-verification-cycle1.md`.

## Implementation summary

- FR-01 to FR-04: objective `sparse_categorical_crossentropy` / `scce` (class
  `SparseCategoricalCrossEntropy`): logits `(N, C)` or `(N, T, C)`, integer labels `(N,)` or
  `(N, T)`; loss from a max-shifted log-sum-exp, summed over the non-batch axes and averaged
  over the batch; hand-written derivative `(softmax - onehot) / N`; accuracy.
- FR-05: `Trainer` converts the label batch to the objective's `label_dtype` when it has one
  (`'int64'` here), to the float type otherwise. `Trainer` names no objective.
- FR-06: the objective converts its labels to int64 itself and validates them.
- FR-07: docs and docstring.
- FR-08: the 15 existing objective names give bit-identical results; no backend function
  added.

## Changes made

| File / component | Change |
|---|---|
| `ztlearn/objectives.py` | `SparseCategoricalCrossEntropy`; two registry names; `ObjectiveFunction.label_dtype` |
| `ztlearn/dl/models/trainer.py` | label conversion in `train_on_batch` and `test_on_batch` reads `label_dtype` |
| `docs/source/ztlearn.rst` | prose on the new objective |
| `CLAUDE.md` (not in git) | sentences on labels and objectives updated |
| `tests/unit/test_objective_gradients.py` | one generator and one `CASES` row added (spec section 6); the previous last row gained a comma |
| `tests/unit/test_feat004_sparse_crossentropy.py`, `tests/integration/test_feat004_torch.py` (new) | implementer's tests |
| `tests/acceptance/REFAC-004/test_float_type.py`, `REFAC-006/test_components.py`, `REFAC-008/test_components.py` | two lines inserted in each `objective_names()`, leaving the two new names out; spec section 7, human re-locked |

New dependencies: none. Nothing under `ztlearn/backend/`, `ztlearn/autodiff/` or
`ztlearn/differentiation/` changed.

## Test results

Final runs, by the second independent verifier (`EVIDENCE_TAG=verifier2`), after the
remediation.

| Layer | Passed | Failed | Skipped | Not executed | Evidence |
|---|---|---|---|---|---|
| Acceptance (incl. 9 slow) | 2072 | 0 | 0 | 0 | `20261214T080859Z-verifier2-acceptance.log` |
| Unit | 530 | 0 | 0 | 0 | `20261214T083041Z-verifier2-unit.log` |
| Integration | 35 | 0 | 0 | 0 | `20261214T083044Z-verifier2-integration.log` |
| End-to-end | | | | not applicable | |
| Regression (last of four configurations) | 544 | 0 | 0 | 0 | `20261214T083046Z-verifier2-regression.log` |
| Verifiers' gap tests (both cycles) | 48 | 0 | 0 | 0 | `20261214T083132Z-verifier2-verification.log` |

Earlier runs: the implementer's full acceptance run, 2072 passed
(`20261214T070247Z-run-acceptance.log`); the first verifier's, 2072 passed
(`20261214T073548Z-verifier-acceptance.log`). Each verifier's first run of its own gap tests
had one failure caused by an error in its own test, corrected in the test
(`20261214T073544Z-verifier-verification.log`, `20261214T083038Z-verifier2-verification.log`).

## Acceptance criteria

| ID | Method | Expected | Observed | Evidence | Status |
|---|---|---|---|---|---|
| AC-01 to AC-17 | tested | spec section 10 | all tests passed | `20261214T080859Z-verifier2-acceptance.log` | VERIFIED |
| V-01 | measurement, repeated by the verifiers | new / base (`30df9ec`) at most 1.05 | three sets, all within the limit; see below | `v01/`, `tests/verification/FEAT-004/v01-verifier/`, `v01-verifier2/` | VERIFIED, with a noise caveat (F-02) |
| V-02 | verifier reading | changes confined to sections 6 and 7 | as expected | verification report | VERIFIED |
| V-03 (optional) | verifier reading | equations, logits statement, reduction | present | verification report | VERIFIED |

V-01 ratios (best minimum new / best minimum base, 10 alternating rounds each):

| Benchmark | Orchestrator | First verifier | Second verifier |
|---|---|---|---|
| cnn 8x8 | 1.017 | 1.046 | 1.003 |
| cnn 28x28 | 1.014 | 1.004 | 1.040 |
| rnn | 1.008 | 1.004 | 1.010 |
| gru | 0.983 | 1.048 | 0.993 |
| lstm | 0.973 | 0.959 | 1.041 |

Load average (1 minute): orchestrator 1.45 before, 3.33 after; first verifier 1.85 to 4.32;
second verifier 0.79 before, 4.51 after (the 4-thread benchmark itself raises it, and other
processes were running). The first two sets were taken before the whitespace fix of the
remediation. No benchmark is slower in all three sets, and the largest ratio moves between
benchmarks from set to set.

No criterion is `formal` or `eval`.

## Independent verification

- Did independent verification occur? Yes, twice, each by a fresh-context agent given only
  `.work/FEAT-004/verifier-brief.md` (the second could also read the first one's report).
- Verdict, cycle 1: CONDITIONAL PASS, one LOW finding (F-01).
- Verdict, cycle 2: **PASS**. No CRITICAL, HIGH or MEDIUM findings. F-01 closed.
- Remediation cycles used: 1 / 3.
- Security review: not required (medium risk).

Findings:

- **F-01 (LOW, cycle 1, closed).** `objectives.py` held whitespace-only changes to three
  unrelated continuation lines. Restored byte for byte; relative to `30df9ec` the two
  library files now remove exactly three lines, all required by the task.
- **F-02 (LOW, open as a caveat).** None of the three speed sets was taken on a truly idle
  machine, and the noise between sets (0.96 to 1.048 for unchanged code paths) is larger
  than the margin to the limit. All 15 ratios are within 1.05. The benchmarks never call the
  new objective; the only change on their path is one attribute lookup per batch.
- **F-03 (LOW, observation).** `derivative` takes the row maximum without `B.detach`, unlike
  `loss`. Harmless: `derivative` is the manual path and is never traced.

## Manual verification for the human

```bash
scripts/verify-feature.sh FEAT-004
```

Expected output: `RESULT: PASSED`, with every suite PASSED (about 25 minutes). If something
fails, open the log path shown in the summary table.

## Outstanding risks and limitations

- Speed: see F-02. A measurement on an idle machine was not obtained.
- Behaviour the spec leaves open, as implemented and untested by the locked suite: a float
  label that is not a whole number is truncated toward zero (1.7 becomes 1; -0.5 becomes 0
  and is accepted); a wrong label shape is reported before an out-of-range label.
- The loss of a sequence model is the sum over time steps (the library's rule), `T` times
  the per-token mean; per-token loss and perplexity are left to the model task.
- The three earlier suites' objective tests no longer see the whole registry: the two new
  names are left out of them, and the old `return` line stays below the new one as
  unreachable code, because FEAT-003's locked tests forbid altering a line of those files.
  FEAT-004's own criteria carry the equivalent checks.
- Before Gate A the orchestrator ran the acceptance suite against a throw-away reference
  implementation in a scratch copy (spec section 15). It has no evidence log, was deleted,
  and was not shown to the implementer.
- Not executed: the examples; GPU.
- Known defect, not caused by this task: the REFAC-004 state leak described in
  `FEAT-001-completion.md` is still open.
- Assumptions: those of spec section 15.
- Proof assumptions: none. Prover backend: not used. Evals: none.
- Technical debt: `categorical_crossentropy` takes probabilities and the new objective takes
  logits, under similar names.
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
