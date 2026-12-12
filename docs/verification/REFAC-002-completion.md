# Completion report: REFAC-002

Backend refactor phase 2: parameters, one optimizer step, defect fixes. Numbers come from the
evidence logs under `.work/REFAC-002/evidence/` or from
`docs/verification/REFAC-002-verification.md`, except where a line says otherwise.

## Implementation summary

- FR-01, FR-02, FR-03: `Parameter` (`ztlearn/parameter.py`); every layer follows `build`,
  `forward`, `backward`, `parameters`; `backward` sets gradients only. Old method names removed.
- FR-04: `Optimizer.step` with state and step count per parameter name;
  `OptimizationFunction.resolve`.
- FR-05: `Sequential` names layers, lists parameters, builds objective and optimizer once in
  `compile`; the trainer runs forward, backward, one step, then clears gradients.
- FR-06: mean gradient convention; `objective.forward` is the scalar mean loss.
- FR-07, FR-08: the 8 known bugs and the 32 unlisted failures pinned by REFAC-001 are fixed;
  the unit suite has no expected-failure marker left.
- FR-09: `Regression` and subclasses, `Perceptron`, `GbOptimization` use `Parameter` and `step`.
- FR-10: examples, README, Sphinx docs updated; version 2.0.0. `CLAUDE.md` is **not** updated
  (see "Human approvals still required").
- FR-11: unit suite 137 passed.

Phases 3 to 6 are not started.

## Changes made

62 tracked files changed against commit `7707026` (1,250 insertions, 1,661 deletions), plus new
files. Nothing is committed; the work is in the working tree on branch `refac-002-parameters`.

| File / component | Change |
|---|---|
| `ztlearn/parameter.py` (new), `dl/layers/base.py` | `Parameter`, `Layer` base with build helpers |
| `dl/layers/core.py`, `convolutional.py`, `pooling.py`, `normalization.py`, `embedding.py`, `recurrent/*.py` | New contract and the fixes of spec section 4.3 |
| `dl/models/sequential.py`, `trainer.py` | Naming, `layer_prefix`, `parameters`, compile-once, training step |
| `optimizers.py`, `activations.py`, `objectives.py`, `initializers.py` | Spec sections 4.4 to 4.6, 4.8 |
| `ml/**`, `toolkit/optviz.py`, `utils/data_utils.py`, `ml/clustering/kmeans.py` | `Parameter` and `step`; local seeded generators instead of `np.random.seed` |
| `examples/**` (25 scripts), `README.rst`, `docs/source`, `docs/writeups`, `__version__.py` | New contract, retuning, model changes below |
| `tests/unit/**`, `tests/test_conv_pool.py`, `benchmarks/cnn_batch.py` | Spec section 4.10 |

New dependencies: none.

## Test results

Final run by the independent verifier.

| Layer | Passed | Failed | Skipped | Not executed | Evidence |
|---|---|---|---|---|---|
| Acceptance | 244 | 0 | 0 | 0 | `20261212T092759Z-verifier-acceptance.log` |
| Unit | 137 | 0 | 0 | 0 | verifier unit log, same run |
| Integration | | | | all: the task has no integration tests | |
| End-to-end | | | | not applicable; not run | |
| Regression | 137 | 0 | 0 | 0 | verifier regression log, same run |
| Verifier gap tests | 9 | 0 | 0 | 0 | `20261212T093132Z-verifier-verification.log` |
| `tests/test_conv_pool.py` | 32 | 0 | 0 | 0 | verification report |

`scripts/verify-feature.sh REFAC-002` prints `RESULT: INCOMPLETE` because integration is not
executed (`20261212T092622Z-run-acceptance.log` and the logs of that run).

## Acceptance criteria

| ID | Method | Observed | Status |
|---|---|---|---|
| AC-01 to AC-34 (MANDATORY) | tested | Locked acceptance suite 244 passed, including the 20 example scripts (AC-32) and digits CNN at 0.97 or better (AC-33) | Met |
| V-01 | verifier reading | Expected literals unchanged; only renames, the four halved gradients, removed markers, added assertions | Met |
| V-02 | verifier reading | `LSTM` read in full: standard equations, state carried. `RNN` and `GRU` not read line by line | Partly verified |
| V-03 | orchestrator check only | Verifier could not read the implementation reports. The orchestrator matched each tuning change in the example diff to a recorded reason in `.work/REFAC-002/implementation-report-slice-c.md` and `...-r1-sequences.md`. This is not independent verification | **Not independently verified** |
| V-04 | verifier reading | `digits_gan.py` diff read; `digits_gan.py`, `digits_rnn.py` compiled. Not every long example was read | Partly verified |

One acceptance test was corrected after the first lock, with human approval and a re-lock
(spec section 15): `test_ac19_digits_cnn_batchnorm_parameter_counts` now accepts the total with
or without a thousands separator. No criterion changed.

## Independent verification

- Did independent verification occur? Yes, one fresh-context pass on the final tree.
- Verdict: **CONDITIONAL PASS**. No CRITICAL or HIGH finding.
- Findings: F-01 (LOW) the GAN scripts change loss from `cce` to `bce`, not listed in the spec
  and not run; F-02 (LOW) integration not executed by design; F-03 (LOW) stray untracked
  `CLAUDE.md.vd-bak` in the repository root (not from this task).
- Remediation before verification, cycle 1: `seq_gru.py` and `seq_lstm.py` had dropped to
  61.82% and 64.53% (orchestrator runs). Cause: `Sequential.add` appended a `tanh` activation
  layer after recurrent layers built with `activation = 'tanh'`, so the added softmax saw
  outputs bounded to [-1, 1]. Fix: recurrent layers apply `tanh` internally when no activation
  is given; the two scripts drop `activation = 'tanh'`; `seq_gru.py` epochs 100 to 200.
- Remediation cycles used: 1 / 3.
- Security review: not required (medium risk).

## Example results

Single runs by the orchestrator before the sequence fix, except the sequence rows, which are
the implementer's 5-run means after the fix (terminal output, no evidence log).

| Example | At `7707026` | Now |
|---|---|---|
| `seq_gru.py` | 94.15% | mean 94.2% (90.9% to 100%), with twice the epochs |
| `seq_lstm.py` | 88.85% | mean 95.1% (92.1% to 99.0%) |
| `seq_rnn.py` | 100% | 100% |
| `digits_cnn.py` | 99.16% | 98.82% |
| `digits_mlp.py` | 97.96% | 96.48% |
| `digits_perceptron.py` | 95.56% | 94.63% |
| `iris_mlp.py` | 95.56% | 95.56% |
| `iris_perceptron.py` | 97.78% | 97.78% |
| `iris_logistic_regression.py` | 100% | 100% |
| `pima_indians_logistic_regression.py` | 67.53% | 70.78% |
| `boston_elastic_regression.py` (MSE) | 16.44 | 22.53 |
| `boston_linear_regression.py` (MSE) | 23.09 | 24.02 |
| `boston_polynomial_regression.py` (MSE) | 16.65 | 19.46 |

Changes to examples beyond renames: `sgd` and `sgd_momentum` learning rates raised (boston
0.001 to 0.3; iris logistic 0.01 to 0.7; iris perceptron 0.001 to 0.1; digits perceptron 0.01
to 1.0); `seq_lstm` adagrad 0.01 to 0.3; final activation set to `softmax` in the iris,
digits, mnist, fashion_mnist and sentiment MLPs; softmax layer added to `seq_gru` and
`seq_lstm`; five autoencoders moved to `binary_crossentropy`; six GAN and DCGAN scripts moved
to `bce`; 11 stacked-model scripts given `layer_prefix`.

## Benchmark

Recorded on a loaded machine (load average about 9 to 10) in the same session, 10 repeats.

| Model | Before, median / min | After, median / min | Evidence |
|---|---|---|---|
| CNN 8×8 | 73.8 ms / 57.9 ms | 74.2 ms / 63.1 ms | `benchmark-before.json`, `benchmark-after.json` |
| CNN 28×28 | 1,507.1 ms / 943.4 ms | 1,641.1 ms / 1,019.4 ms | same |

The 28×28 median is 8.9% higher, under the 15% reporting threshold of the spec. The source
spec's baseline (60 ms; 915 to 1,040 ms) has not been reproduced on an idle machine.

## Manual verification for the human

```bash
scripts/verify-feature.sh REFAC-002
cd examples/digits && MPLBACKEND=Agg ../../.venv/bin/python digits_cnn.py
cd examples/sequences && MPLBACKEND=Agg ../../.venv/bin/python seq_gru.py
.venv/bin/python benchmarks/cnn_batch.py --repeats 10 --warmup 2    # idle machine
```

Expected: every suite PASSED except integration NOT_EXECUTED.

## Outstanding risks and limitations

- Untested functionality: the long examples were not executed: autoencoders, GAN and DCGAN,
  everything under `mnist/`, `fashion_mnist/`, `cifar_10/`, `cifar_100/`, `text/`, and
  `clusters/kmeans_cluestering.py` (needs `sklearn`). Several of these had their loss or output
  activation changed without a run. The mnist, fashion_mnist and cifar perceptron scripts were
  not retuned and probably need a larger learning rate; the cifar perceptrons still pair a
  `relu` output with cross-entropy. `digits_rnn.py`, `digits_gru.py`, `digits_lstm.py` were run
  once by an implementer (95.41%, 97.14%, 97.41%; no evidence log).
- `examples/notebooks/*.ipynb` still use the removed method names.
- Known regressions: boston elastic and polynomial MSE are higher than before;
  `seq_gru.py` needs 200 epochs to match its old accuracy on average.
- Choices made beyond the spec text, for the human to confirm: `test_on_batch` also raises
  before `compile`; `compile` keeps a strong reference from an optimizer instance to its model;
  `step` checks gradient shapes of frozen parameters too; `Sequential.__slots__` removed;
  recurrent layers no longer apply a softmax at inference and no longer clip gradients;
  recurrent layers with `activation = None` use `tanh` internally and append no activation
  layer; a frozen `BatchNormalization` uses its running statistics even in training mode;
  estimator `weights` attributes are `Parameter` objects; a seeded `train_test_split` no longer
  reseeds numpy's global generator; optimizer state in estimators resets at each `fit`.
- `BinaryCrossEntropy.accuracy` computes an error-like quantity, so GAN accuracy printouts are
  not comparable with earlier runs. Not changed in this task.
- Environmental limitations: benchmark taken under load.
- Proof assumptions: none. Evals: none.
- Human approvals still required:
  1. Sign-off on the CONDITIONAL PASS.
  2. Delete `tests/acceptance/REFAC-001/` and `docs/specifications/REFAC-001.lock`
     (obsolete after this task; `scripts/verify-all.sh` fails on them until then).
  3. Apply the replacement text for `CLAUDE.md` from the section "Proposed CLAUDE.md text" of
     `.work/REFAC-002/implementation-report-slice-c.md`. Agents may not edit `CLAUDE.md`.

## Definition of Done

- [x] Agreed requirements are implemented
- [x] Acceptance lock intact; every MANDATORY criterion VERIFIED with evidence (AC-01 to AC-34)
- [x] Relevant suites executed and passed (integration NOT_EXECUTED: the task has none)
- [x] Regression suite passed
- [ ] Independent verification verdict PASS (or CONDITIONAL PASS with human sign-off): sign-off pending; V-03 not independently verified, V-02 and V-04 partly
- [x] No open CRITICAL or HIGH findings
- [x] Limitations disclosed above
- [ ] Docs updated where behaviour changed: README and Sphinx yes; `CLAUDE.md` and notebooks no
- [x] Required human approvals obtained (Gate B not required)

## Final status

**VERIFIED, AWAITING HUMAN ACCEPTANCE**
