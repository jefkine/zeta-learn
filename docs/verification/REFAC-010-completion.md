# Completion report: REFAC-010

Faster recurrent layers: batched maths and cheaper sigmoid. Numbers come from the evidence
logs under `.work/REFAC-010/evidence/` or from `docs/verification/REFAC-010-verification.md`.

## Implementation summary

- FR-01: `Sigmoid` is computed as `where(x >= 0, 1, e) / (1 + e)` with `e = exp(-|x|)`
  (written with `where`), from existing backend functions. It is more accurate than the old
  form and about 3 times cheaper per call.
- FR-02: the backward passes of `RNN`, `GRU` and `LSTM` take activation derivatives from the
  outputs the forward pass stored (`derivative_from_output` on `Sigmoid` and `TanH`,
  `ActivationFunction.elementwise_derivative`).
- FR-03: `LSTM` uses one matrix product per step for its four gates (was four), `GRU` two
  (was three); output projections and all weight and bias gradients are single products over
  the stacked (batch x time) arrays.
- FR-04: `RNN.backward` makes one pass per truncation depth for all output steps at once.
  Truncation keeps its meaning, with exact zeros beyond it.
- FR-05: results agree with those of `e2a2e47` to rounding, on both backends and in both
  modes.
- FR-06: `benchmarks/rnn_batch.py`.
- FR-07: "Threads and speed" section in `docs/source/backend.rst`.

## Changes made

Nothing is committed; the work is in the working tree on branch `refac-010-recurrent-speed`,
above commit `e2a2e47`.

| File / component | Change |
|---|---|
| `ztlearn/activations.py` | new sigmoid form; `derivative_from_output` (Sigmoid, TanH); `ActivationFunction.derivative_from_output`, `is_elementwise`, `elementwise_derivative` |
| `ztlearn/dl/layers/recurrent/rnn.py`, `gru.py`, `lstm.py` | forward and backward rewritten as above; every parameter gradient owns its data |
| `benchmarks/rnn_batch.py` (new) | recurrent benchmark |
| `docs/source/backend.rst`, `README.rst` | threads and speed; benchmarks |
| `tests/unit/test_refac010_sigmoid.py`, `test_refac010_recurrent.py` (new) | 42 unit tests |
| `tests/acceptance/REFAC-007/test_recorded.py` | LSTM comparison within 1e-9; MLP and CNN still bit-for-bit; data file unchanged (approved, re-locked) |
| `tests/acceptance/REFAC-010/`, `tests/verification/REFAC-010/` | acceptance and verifier tests |

`ztlearn/backend/` is unchanged; no backend function was added. New dependencies: none.

## Test results

Run by the independent verifier.

| Layer | Passed | Failed | Skipped | Not executed | Evidence |
|---|---|---|---|---|---|
| Acceptance | 198 | 0 | 0 | 0 | `20261213T091752Z-verifier-acceptance.log` |
| Unit | passed; count not read by the verifier | | | | verification report |
| Integration | passed; count not read by the verifier | | | | verification report |
| End-to-end | | | | not applicable; not run | |
| Regression | 431 | 0 | 0 | 0 | `20261213T094448Z-verifier-regression.log` |
| Verifier gap tests | 3 (sigmoid) plus a 72-configuration differential run | 0 | 0 | 0 | `20261213T094443Z-verifier-verification.log` |

The orchestrator's own run: `20261213T085923Z-run-acceptance.log` (198 passed),
`20261213T091732Z-run-unit.log` (396), `20261213T091734Z-run-integration.log` (21),
`20261213T091736Z-run-regression.log` (431); `scripts/verify-feature.sh REFAC-010` printed
`RESULT: PASSED`.

The acceptance suite includes `tests/unit` and `tests/regression` in the four configurations,
the three `examples/sequences/` scripts, and `tests/acceptance/REFAC-009`, which runs
REFAC-008 and through it REFAC-004 to REFAC-007.

## Acceptance criteria

| ID | Method | Observed | Status |
|---|---|---|---|
| AC-01 to AC-17 (MANDATORY) | tested | Locked acceptance suite passed | Met |
| V-01 | orchestrator measurement | see Benchmark | Met; **not confirmed by the verifier** |
| V-02 | verifier reading | Changes within the allowed files; only the one REFAC-007 test file changed among existing tests | Met |
| V-03 (OPTIONAL) | verifier reading | No finding raised about readability | Met |

## Independent verification

- Did independent verification occur? Yes, one fresh-context pass.
- Verdict: **CONDITIONAL PASS**: every MANDATORY criterion verified except V-01, which the
  verifier did not measure.
- The verifier's own differential run compared the new layers with an extracted `e2a2e47`
  tree on 72 configurations outside the recorded data (RNN with tanh, relu, sigmoid and
  softmax and truncations 1 to 40; GRU and LSTM with and without relu; edge sizes): outputs,
  input gradients and parameter gradients agreed within 1e-9 relative plus 1e-11 absolute.
- Findings:
  - F-01 (LOW): `.github/CODEOWNERS` and `.github/workflows/verify.yml` are untracked files
    outside the task's list. They belong to the delivery harness, predate this work and are
    not part of this task's commit; the human had chosen to leave them untracked.
  - F-02 (LOW): the private per-gate attributes of `GRU` and `LSTM` were merged into `gates`,
    `gates_in`, `pre_acts`; allowed by the spec; no reader found outside the layers.
  - F-03 (INFO): `auto` mode does not truncate RNN backpropagation (below).
- Limitations stated by the verifier: torch and `auto` equivalence rest on the locked
  acceptance tests; it did not read the acceptance tests line by line.
- Remediation cycles used: 1 / 3 (before verification, from the orchestrator's own run).
- Security review: not required (medium risk).

## Corrections during delivery

1. **A sigmoid criterion was wrong** (orchestrator's error): it demanded 4e-16 relative
   agreement with the old formula, which is itself inaccurate for negative inputs (worst
   relative error against 50-digit arithmetic 3.5e-15; the new form 3.0e-16). Corrected with
   the human's approval to compare with the exact value, at the same tolerance; re-locked.
2. **Two spec corrections before the lock**, from the test author: the RNN scaling check
   moved to 48 steps (at 24 the old code already met it); underflow is allowed in the
   no-warning check.
3. **Remediation 1**, from the orchestrator's full run (`20261213T083451Z-run-acceptance.log`,
   1 failed): (a) per-gate gradients of GRU and LSTM were views of one fused array, which
   broke the locked read-only-run test of REFAC-004; they are now owning copies, with a new
   unit test shown failing first (`remediation1-owning-before.log`); (b) the body of
   `TanH.derivative` had been rewritten, which removed the line the locked REFAC-009 sabotage
   test replaces; it is restored to its original text.

## Benchmark

`benchmark-interleaved.txt`: commit `e2a2e47` (scratch worktree, same benchmark file) and the
tree before remediation 1, alternating, 3 rounds of 15 repeats, float32, 4 threads
(`OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4`); 128 samples, 30 steps, 30 inputs, 64 units.
Load average 2.6 at the start, 5.1 at the end. Best minimum times:

| Case (numpy, `manual`) | `e2a2e47` | Now | Ratio | Target |
|---|---|---|---|---|
| RNN, truncation 5 | 11.7 ms | 4.9 ms | 0.42 | at most 1.00 |
| RNN, truncation 30 | 27.4 ms | 9.0 ms | 0.33 | at most 0.60 |
| GRU | 18.1 ms | 9.2 ms | 0.51 | at most 0.70 |
| LSTM | 25.1 ms | 10.7 ms | 0.43 | at most 0.65 |

Other configurations (limit 1.05), ratios RNN / GRU / LSTM: numpy `auto` 0.86 / 0.84 / 0.71;
torch `manual` 0.29 / 0.70 / 0.55; torch `auto` 0.86 / 0.96 / 0.94. `cnn_batch.py` on numpy:
1.00 (28x28), 0.97 (8x8).

After remediation 1 (the owning copies) the implementer's single run gave best minimums of
4.9, 9.3 and 10.5 ms for RNN, GRU and LSTM (`remediation1-bench.log`): no measurable cost.
The interleaved measurement was not repeated after the remediation.

## Manual verification for the human

```bash
scripts/verify-feature.sh REFAC-010
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 .venv/bin/python benchmarks/rnn_batch.py
```

Expected: `RESULT: PASSED` (about 20 to 27 minutes); three lines of timings near 5, 9 and
11 ms on this machine.

## Outstanding risks and limitations

- **Known difference between the modes, found in this task and not changed by it:** `RNN`
  truncates backpropagation only in `manual` mode. In `auto` mode the gradient is the full
  one. Measured at `e2a2e47` with 8 steps and truncation 2: parameter gradients differ by up
  to 2.9e-4. With the default truncation of 5 on longer sequences an RNN therefore trains
  slightly differently in the two modes. GRU and LSTM have no truncation and are unaffected.
- Results of recurrent models and of anything using the sigmoid differ from before by
  rounding (the reason for the tolerance in REFAC-007's recorded-number test).
- The private per-step attributes of `GRU` and `LSTM` changed names.
- `GRU` and `LSTM` with a softmax gate or cell activation cannot be trained in `manual` mode
  (`NotImplementedError`), exactly as at `e2a2e47`.
- The forward pass still loops over time steps in Python.
- Proof assumptions: none. Evals: none.
- Human approvals still required: none beyond accepting the conditional pass. A decision is
  open on whether `auto` mode should truncate RNN backpropagation.

## Definition of Done

- [x] Agreed requirements are implemented
- [x] Acceptance lock intact; every MANDATORY criterion VERIFIED with evidence (V-01 by the orchestrator's measurement, not confirmed by the verifier)
- [x] Relevant suites executed and passed
- [x] Regression suite passed
- [x] Independent verification verdict PASS or CONDITIONAL PASS (condition listed above)
- [x] No open CRITICAL or HIGH findings
- [x] Limitations disclosed above
- [ ] Docs updated where behaviour changed: Sphinx and README yes; `CLAUDE.md` (local, untracked) not updated with the benchmark and recurrent notes
- [x] Required human approvals obtained (Gate A and re-locks; Gate B not required)

## Final status

**VERIFIED, AWAITING HUMAN ACCEPTANCE**

The verdict is CONDITIONAL PASS because the speed criterion rests on the orchestrator's
measurement, which the verifier did not repeat.
