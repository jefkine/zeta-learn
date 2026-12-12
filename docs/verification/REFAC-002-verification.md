# Verification report: REFAC-002

Verdict: **CONDITIONAL PASS**

Verifier: independent-verifier. It saw only the brief. It did not read the implementation reports.

## Evidence
- Acceptance lock: `scripts/check-acceptance-lock.sh REFAC-002` printed "lock OK (12 files)".
- Acceptance suite, including the `slow` AC-32 and AC-33 tests: 244 passed in 63.7s. Log: `.work/REFAC-002/evidence/20261212T092759Z-verifier-acceptance.log`.
- Unit suite: 137 passed. Log: `20261212T092903Z-verifier-unit.log`.
- Regression suite (unit + regression): 137 passed. Log: `20261212T092904Z-verifier-regression.log`.
- Integration suite: NOT_EXECUTED, because no test files exist (none planned).
- `pytest tests/test_conv_pool.py`: 32 passed (run by hand, not through a script).
- `pytest tests/unit -q -rA`: no SKIPPED, XFAIL or XPASS lines. `grep` finds no `xfail` or `skip` under `tests/unit/`.
- Verifier gap tests: `tests/verification/REFAC-002/test_gaps.py`, 9 passed. Log: `20261212T093132Z-verifier-verification.log`.
- Benchmark medians, before and after (`benchmark-before.json`, `benchmark-after.json`): cnn_8x8 73.8 ms to 74.2 ms (+0.5%); cnn_28x28 1507 ms to 1641 ms (+8.9%). Both are under the 15% threshold.

## Per-criterion table
| Criterion | Result | Basis |
|---|---|---|
| AC-01 to AC-34 | VERIFIED (tested) | Locked acceptance suite passed, 244 tests. I read the assertions and found no vacuous ones. The sabotage plugins cover AC-27. |
| AC-07, AC-08, AC-09, AC-10, AC-21, AC-22, AC-20 | Also checked by my gap tests | Three Adam steps give 0.9, 0.8, 0.7. A frozen parameter that is unfrozen later restarts at t = 1. A failed `step` leaves values and state untouched. `compile` rejects a shared optimizer instance, duplicate names and `train_on_batch` before compile. `train_on_batch` with SGD matches the numeric gradient of the mean loss, and every `grad` is then None. `model.trainable = False` then `True` behaves as specified. `resolve(None)` and `resolve({})` give `SGD`, and an unknown name raises. |
| AC-31 | VERIFIED | `grep` finds no removed names in `ztlearn`, `examples`, README, docs or benchmarks. `foward_pass` appears only at the alias definition in `sequential.py:132`. Layers do not import optimizers. No `random.seed(` under `ztlearn`. |
| AC-30 | VERIFIED | `VERSION = (2, 0, 0)`. |
| V-01 | VERIFIED | The diff of `tests/unit` and `tests/test_conv_pool.py` against 7707026 shows expected literals unchanged. The only edits are renames, the four halved gradients as spec 4.10 allows, the removal of xfail markers, and added assertions. |
| V-02 | VERIFIED for LSTM | I read it in full. It uses the standard equations, carries `h` and `c` between steps, and special-cases no inputs. RNN and GRU were not read line by line. Their finite-difference and hidden-state tests (AC-17) passed. |
| V-03 | UNVERIFIED | The required list of learning-rate and epoch changes is in the hidden implementation reports. The diff shows these changes: sgd and sgd_momentum lr raised from 0.001, 0.01 and 0.1 to 0.3, 0.7, 1.0 and 0.1; adagrad lr 0.01 to 0.3; one example's epochs 100 to 200. The orchestrator must check that every one has a reason. |
| V-04 | PARTIAL | I compiled `digits_rnn.py` and `digits_gan.py`, and read the `digits_gan.py` diff (prefixes, loss changed to `bce`). I did not read all long examples. Those scripts are NOT EXECUTED. AC-31 does require that every example compiles. |

## Findings
- **F-01 (LOW)**: `examples/digits/digits_gan.py` changes the loss from `cce` to `bce`. Spec section 6 allows only learning-rate changes. This is plausibly right for a single-sigmoid output under the new CCE definition, but it was not listed as a spec item. The orchestrator should confirm it is intended and recorded. The script was not run.
- **F-02 (LOW)**: Integration suite NOT_EXECUTED (no tests). `verify-feature.sh` therefore reports INCOMPLETE, not PASS. This is by design.
- **F-03 (LOW)**: `CLAUDE.md.vd-bak` is an untracked stray file in the repository root. Remove or ignore it.
- **F-04 (INFO)**: The AC-19 correction (thousands separator) was approved by the human before the re-lock. The lock holds.

## Not executed
- Long examples: autoencoders, GAN and DCGAN, mnist, fashion_mnist, cifar, text, rnn/gru/lstm for digits, kmeans (no sklearn).
- e2e. Nagini and evals are not applicable (no formal or eval criteria).
- The verifier did not re-run the AC-32 scripts separately. They were covered by the acceptance suite run.

## Notes
- Retirement of the REFAC-001 acceptance tests and lock is still pending the human, as the spec states.
- The CLAUDE.md update is still pending the human.
