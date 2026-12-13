# REFAC-010: Faster recurrent layers: batched maths and cheaper sigmoid

| Field | Value |
|---|---|
| Task ID | REFAC-010 |
| Risk class | medium |
| Created | 2026-12-13 |
| Status | DRAFT |
| Source | `../notes/backend-refactor-spec.md`, "Still required in the refactor": batched recurrent maths (not assigned to a phase); human decision of 2026-12-13: "go with the full version" |
| Builds on | commit `e2a2e47` (`master`) |

## 1. Problem statement

The recurrent layers are batched over samples but slow per time step. Profiling at `e2a2e47`
(one training batch, 128 samples, 30 steps, 64 hidden units, 4 threads): RNN 11.4 ms with
truncation 5 and 32.6 ms with truncation 30; GRU 20.1 ms; LSTM 27.2 ms. The time goes to:

- the sigmoid, computed as `exp(-logaddexp(0, -x))` (121 µs per call here, against about
  19 µs for a direct form), and computed again in the backward pass for every gate although
  the layer already stored its value;
- `RNN.backward`, a nested loop over output steps and truncation depth;
- separate matrix products per gate and per time step where one product would do.

This task makes those layers faster without changing what they compute. Results may differ
from before only by floating-point rounding.

## 2. Functional requirements

| ID | Requirement |
|---|---|
| FR-01 | `Sigmoid` is computed by a cheaper form that is stable for all inputs and agrees with the old form to rounding. |
| FR-02 | The backward passes of `GRU` and `LSTM` (and `RNN`) do not recompute an activation value that the forward pass stored. |
| FR-03 | `LSTM` and `GRU` compute the gate pre-activations of a time step with fewer matrix products; products that do not depend on the recurrence (output projections, weight gradients) are computed for all time steps at once. |
| FR-04 | `RNN.backward` no longer loops over every (output step, earlier step) pair in Python: the work per truncation depth is done for all output steps at once. Truncated backpropagation through time keeps its meaning: the gradient of the output at step t flows back through at most `bptt_truncate` earlier steps. |
| FR-05 | Forward outputs, input gradients, parameter gradients and training results of the three layers agree with those at `e2a2e47` to rounding, on numpy and on torch, in `manual` and in `auto` mode. |
| FR-06 | `benchmarks/rnn_batch.py` times one training batch of a recurrent model. |
| FR-07 | `docs/source/backend.rst` (or a page linked from the index) says that the libraries' thread count affects speed and how to set it (`OMP_NUM_THREADS`). |

Out of scope: new backend functions (the two backends' `__all__` stay as they are, because
the locked REFAC-008 conformance table covers exactly the present list); removing the Python
loop over time steps of the forward pass (the recurrence is sequential); other activations;
GPU; the long examples.

## 3. Non-functional requirements

- **Speed** (measured by the orchestrator with `benchmarks/rnn_batch.py`, numpy backend,
  `manual` mode, float32, `OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4`, alternating with a
  scratch checkout of `e2a2e47` running the same benchmark file, 3 rounds of 15 repeats, best
  minimum times; 128 samples, 30 steps, 30 inputs, 64 hidden units): time now divided by time
  at `e2a2e47` is at most **0.65 for LSTM, 0.70 for GRU, 0.60 for RNN with truncation 30**,
  and at most 1.00 for RNN with truncation 5. `auto` mode and the torch backend are measured
  and reported, each at most 1.05 times its time at `e2a2e47`.
- `benchmarks/cnn_batch.py` on numpy: at most 1.05 times its time at `e2a2e47`.
- **Compatibility.** No public name, argument or shape changes. Version stays 2.0.0.
- **Warnings.** No floating-point warning from `Sigmoid` for any finite input.

## 4. Public interface

### 4.1 Sigmoid

`ActivationFunction('sigmoid').forward(x)` for float64 `x`:

- agrees with `exp(-logaddexp(0, -x))` within `1e-15` absolute for every finite `x`, and is
  within `4e-16` relative of the exact value `1 / (1 + exp(-x))` for `|x| <= 700`;
- is exactly `0.5` at `0`; lies in `[0, 1]`; is non-decreasing on a sorted grid; gives no
  warning (checked with numpy's error state set to raise) for inputs from `-1e4` to `1e4`;
- keeps the input's float type (float32 in, float32 out) and its shape; on torch it returns a
  tensor.
- `backward(x, grad)` is `grad * s * (1 - s)` as before, within the same tolerance.
- It is written with existing backend functions only, so it is traced by the tape and by
  `torch.autograd` as any other activation.

Everything else that uses the sigmoid (`binary_crossentropy` paths, `LogisticRegression`,
gates) keeps its behaviour to rounding.

### 4.2 Recurrent layers

Constructor arguments, parameter names and shapes, `output_shape`, `forward(inputs,
training)` and `backward(grad)` signatures are unchanged. After `backward`, each parameter's
`grad` has the value's shape and dtype; a frozen layer sets no parameter gradient and returns
the same input gradient as a trainable one.

A layer may keep any private attributes it needs; the attributes holding per-step values that
existing tests or the tape engine read keep their names and meaning if a locked test reads
them (the implementer checks and reports).

Activations may gain a way to compute the derivative from the already computed output (for
example `derivative_from_output(output)`); `ActivationFunction.backward(input_signal, grad)`
keeps working unchanged.

### 4.3 Benchmark

`benchmarks/rnn_batch.py [--layer {rnn,gru,lstm,all}] [--truncate N] [--steps T]
[--inputs D] [--units H] [--batch-size N] [--repeats R] [--warmup W]
[--floatx {float32,float64}] [--diff {manual,auto}] [--backend {numpy,torch}] [--json PATH]`.
Defaults: all layers, truncation 5, 30 steps, 30 inputs, 64 units, batch 128, float32,
`manual`, numpy. It prints one line per layer, `<layer>: median X ms, min Y ms`, builds the
model `layer -> Flatten -> Dense(10, softmax)` with `categorical_crossentropy` and `adam`,
seeds the backend, and writes the same fields as `cnn_batch.py` to the JSON, plus `layer` and
`truncate`. `--truncate` applies to RNN only. It uses only public API that also exists at
`e2a2e47`, so the same file can time the old tree. An unknown choice exits with status 2.

## 5. Inputs, outputs and state changes

No file format change. Saved weights of recurrent models load as before.

## 6. Architectural constraints

- Files that may change: `ztlearn/dl/layers/recurrent/*.py`, `ztlearn/activations.py`,
  `benchmarks/rnn_batch.py` (new), `docs/source/**`, `README.rst`, new unit tests. Other
  library files only if a recurrent layer cannot be written otherwise, each listed with its
  reason.
- `ztlearn/backend/**` does not change; neither backend's `__all__` changes.
- The backend rules stay: no numpy import and no in-place write outside the backend; no
  branch on the backend or on the differentiation mode in the layers.
- The layers must still be traceable as written: `auto` mode on numpy (tape) and on torch.
- Teaching value: each layer's docstring keeps the equations, and the batched code is
  commented where it differs from the per-step equations.
- Code style of `CLAUDE.md`.

## 7. Change to one locked test of REFAC-007

`tests/acceptance/REFAC-007/test_recorded.py` compares five training steps of an MLP, a CNN
and an LSTM, in both modes, bit-for-bit with numbers recorded from commit `23a88c2`. The LSTM
numbers cannot stay bit-for-bit once the sigmoid and the order of the sums change.

The human asked on 2026-12-13 to regenerate the recorded numbers. This spec does something
stricter instead, and the human's lock of both tasks is the approval of it: **the recorded
file is kept as it is**, and the comparison for a model that contains a recurrent layer or a
sigmoid becomes "within `1e-9` relative plus `1e-9` absolute" (the tolerance REFAC-006 uses
for results after Adam steps, which amplify rounding differences). Models without them (the
MLP and the CNN, if they use neither) stay bit-for-bit. Reason: numbers regenerated from the
new code would be compared with the code that produced them and would prove nothing; the old
numbers with a tolerance show that the new code still computes what the old code did.

REFAC-007 needs a re-lock for this one file.

## 8. Edge cases and failure paths

- One time step; batch of one; `bptt_truncate` of 1, of exactly the number of steps, and
  larger than it; hidden size different from the input size.
- Frozen layers; a recurrent layer that is not the first layer (its input gradient is used).
- float32 and float64.
- Sigmoid inputs: 0, ±tiny, ±40, ±750, ±1e4, mixed-sign arrays, 0-d and empty arrays.
- `auto` mode: the forward code must not rely on values that the tape cannot trace.

## 9. Error handling requirements

As before. The benchmark runs under `-W error::RuntimeWarning` on both backends.

## 10. Acceptance criteria

Tests are in `tests/acceptance/REFAC-010/`. "Reference values" are produced by the test
author **before the implementation**, by a generator script run on the tree of `e2a2e47`,
stored as hexadecimal floats in `tests/acceptance/REFAC-010/recorded_e2a2e47.json`, and
generated twice with identical output. Unless stated: float64, numpy backend, `manual` mode,
weights set from a seeded numpy generator (not from the backend's seeded draws alone, so that
the torch runs can use the same weights).

Configurations C: `RNN` with `bptt_truncate` 1, 5, 8 (= steps) and 20; `GRU`; `LSTM`; each
with (batch 3, steps 8, inputs 5, units 7), and each also with (batch 1, steps 1, inputs 4,
units 6).

| ID | Criterion | Level | Test type |
|---|---|---|---|
| AC-01 | Sigmoid values (4.1): against the old formula evaluated by the test in numpy on a grid from -750 to 750 and on random arrays: within `1e-15` absolute; and within `4e-16` relative of the exact value (computed by the test with the `decimal` module) for `|x| <= 700`; exactly 0.5 at 0; in [0, 1]; non-decreasing on a sorted grid of 10,001 points from -40 to 40. | MANDATORY | acceptance |
| AC-02 | Sigmoid robustness: no warning with numpy's error state set to raise for divide, overflow and invalid (underflow to zero is allowed: `exp(-1e4)` underflows in any form) for inputs from `-1e4` to `1e4` and for the edge inputs of section 8; float32 input gives float32 output; shapes kept, including 0-d and empty; a Python float gives the value for that number. `backward(x, g)` equals `g * s * (1 - s)` within `1e-15` absolute. On torch the same values within `1e-12`, results are tensors, and `torch.autograd` through `forward` agrees with `backward` within `1e-12`. | MANDATORY | acceptance |
| AC-03 | For each configuration of C: the forward output, the input gradient for a fixed upstream gradient, and every parameter gradient agree with the reference values within `1e-10` relative plus `1e-12` absolute. Parameter names, order, shapes and dtypes are those of the reference. | MANDATORY | acceptance |
| AC-04 | Finite differences, float64: for `GRU`, `LSTM`, and `RNN` with `bptt_truncate` at least the number of steps, the input gradient and every parameter gradient of `sum(forward(x) * R)` (R fixed random) agree with central differences within `1e-6`. | MANDATORY | acceptance |
| AC-05 | Truncation keeps its meaning: for `RNN` with 8 steps and upstream gradient non-zero only at step t, the input gradient is zero at every step earlier than `t - bptt_truncate` and non-zero at step `t - bptt_truncate` (when that step exists), for truncation 1, 3 and 5 and several t. A `bptt_truncate` larger than the number of steps gives the same gradients as one equal to it. | MANDATORY | acceptance |
| AC-06 | Frozen and stacked: a frozen layer of each kind leaves every `parameter.grad` as `None` and returns the same input gradient as the trainable layer (within `1e-12`); in a two-layer recurrent model the first layer's parameter gradients agree with the reference values within `1e-10` relative plus `1e-12` absolute. | MANDATORY | acceptance |
| AC-07 | Modes and backends, for each configuration of C in which the truncation does not cut anything (GRU, LSTM, and RNN with `bptt_truncate` at least the number of steps; see section 15): parameter gradients from the engine in `auto` mode on numpy agree with `manual` within `1e-9` relative plus `1e-12` absolute; on torch, `manual` and `auto` gradients agree with numpy `manual` within the same tolerance (same weights). In `auto` mode on either backend, training runs with every layer `backward` replaced by a function that raises. | MANDATORY | acceptance |
| AC-08 | Training equivalence: for a model `layer -> Flatten -> Dense(softmax)` of each kind (RNN with 5 steps and truncation 5, so that nothing is cut), 5 `train_on_batch` calls with `adam` from the stored weights: losses and final parameters agree with the reference values within `1e-9` relative plus `1e-9` absolute, in `manual` and in `auto` mode on numpy, and in both modes on torch. | MANDATORY | acceptance |
| AC-09 | float32: for each layer kind, 3 training batches leave every parameter float32, with finite loss, on both backends. | MANDATORY | acceptance |
| AC-10 | No recomputation (FR-02): during `backward` of `GRU` and of `LSTM` (8 steps), with the activation classes' `activation` methods wrapped by counters, the number of sigmoid and tanh `activation` calls made inside `backward` is 0. During one `forward`, the number of sigmoid evaluations is at most 2 per time step for `GRU` and at most 3 per time step for `LSTM` (it may be lower if gates are evaluated together). | MANDATORY | acceptance |
| AC-11 | `RNN.backward` scaling (FR-04): with 48 steps, the number of outermost calls of any method of the activation object during `backward` with `bptt_truncate = 48` is at most 4 times the number with `bptt_truncate = 1` plus 30 (at `e2a2e47`: 1176 against 141, bound 594). The same bound is also checked with 24 steps, where the old code already meets it (300 against 69). | MANDATORY | acceptance |
| AC-12 | Static: `ztlearn/backend/` is unchanged against `e2a2e47` in its two `__all__` lists (compared with a stored copy of the lists); no numpy import and no `get_backend` / `get_differentiation` call in `ztlearn/dl/layers/recurrent/` or `ztlearn/activations.py`; each of the three layer files still has the class docstring with its equations (the docstring mentions `h_t` or the gate names). | MANDATORY | acceptance |
| AC-13 | Benchmark (4.3): `benchmarks/rnn_batch.py --steps 6 --units 8 --inputs 5 --batch-size 4 --repeats 2 --warmup 1 --json <path>` exits 0 under `-W error::RuntimeWarning`, prints one line per layer in the stated format, and writes the JSON with `layer`, `truncate`, `backend`, `diff` fields; the same with `--backend torch`, with `--diff auto`, and with `--layer lstm`; `--layer nope` exits 2. | MANDATORY | acceptance |
| AC-14 | Docs (FR-07): the backend page or a page linked from the index mentions `OMP_NUM_THREADS` and threads. | MANDATORY | acceptance |
| AC-15 | Suites (`slow`): `tests/unit` and `tests/regression` pass in the four configurations (numpy and torch, `manual` and `auto`) with every result PASSED; `tests/integration` and `tests/test_conv_pool.py` pass. | MANDATORY | acceptance |
| AC-16 | Earlier suites (`slow`): `tests/acceptance/REFAC-009` passes in the default configuration (it runs REFAC-008, which runs REFAC-004 to REFAC-007, with the one change of section 7). The three scripts under `examples/sequences/` exit 0 on numpy (run from their directory, `MPLBACKEND=Agg`, one at a time). | MANDATORY | acceptance |
| AC-17 | `tests/acceptance/REFAC-007/test_recorded.py` after its change (section 7): passes; the MLP and CNN comparisons are still exact if those models contain no recurrent layer and no sigmoid; the recorded data file is byte-identical to the committed one. | MANDATORY | acceptance |
| V-01 | Speed targets of section 3, with the evidence file. | MANDATORY | orchestrator measurement |
| V-02 | The changes are confined to the files of section 6; every other changed library file is listed with its reason; no existing test file other than `tests/acceptance/REFAC-007/test_recorded.py` changed. | MANDATORY | verifier reading |
| V-03 | The layer code remains readable as teaching code: docstring equations kept, batched steps commented (verifier's judgement, reported as a finding if not). | OPTIONAL | verifier reading |

## 11. Testing strategy

- **Acceptance**: three independent checks of the same maths: values recorded from the old
  code before the change (AC-03, AC-06, AC-08), finite differences (AC-04), and the other
  mode and backend (AC-07). AC-05 pins the meaning of truncation, which finite differences
  cannot check. AC-10 and AC-11 check that the intended savings are real, by counting calls.
- **Unit**: implementers add unit tests for the sigmoid and for each layer's batched steps.
- **Regression**: all earlier suites (AC-15, AC-16).
- **Not tested automatically**: V-01 to V-03; the long examples.

## 12. Security and privacy

None.

## 13. Risk assessment *(high risk only)*

Not high risk.

## 14. Rollback / recovery plan *(high risk only)*

Not high risk. One commit on its own branch.

## 15. Assumptions and open questions

- Assumption (human decision of 2026-12-13): the full version; results may change by
  rounding.
- Assumption: no new backend function. The sigmoid is written with existing ones (for
  example from `exp(-abs(x))`), because adding a function would break the locked REFAC-008
  rule that every backend function has a conformance case.
- Assumption: the REFAC-007 recorded numbers are kept and compared with a tolerance, not
  regenerated (section 7). This differs from the human's wording and is approved by the lock.
- Assumption: the speed targets are estimates from profiling; if one cannot be met, the
  implementer reports the measured ratio and the reason, and the human decides.
- Assumption: the forward loop over time steps stays.
- **Known difference between the modes, found while writing the tests (not changed by this
  task):** `RNN` truncates backpropagation only in its hand-written `backward`. In `auto`
  mode the gradient comes from the forward pass, which has no truncation, so it is the full
  gradient. Measured at `e2a2e47` with 8 steps: truncation 2 gives parameter gradients that
  differ between `manual` and `auto` by up to 2.9e-4; truncation 8 gives agreement to 3e-17.
  The acceptance tests therefore compare the modes only where nothing is cut. Making `auto`
  mode truncate is a separate decision for the human.
- Interpretations made by the acceptance tests (recorded before Gate A):
  - Reference values: 12 configurations of C, 3 two-layer stacks and 3 training runs, in
    `recorded_e2a2e47.json`, generated twice with identical output on the unchanged tree;
    weights, inputs and upstream gradients from seeded numpy generators.
  - REFAC-007's MLP (Dense, BatchNormalization, Dropout, Dense with relu and softmax) and CNN
    have no recurrent layer and no sigmoid: they stay bit-for-bit. Only the LSTM comparison
    is tolerant. AC-17 also checks, on perturbed copies, that the MLP and CNN comparisons
    fail on a one-ulp change and that the LSTM one accepts 1e-11 and rejects 1e-6.
  - AC-05: "zero" is at most 1e-14, "non-zero" above 1e-12; a hand-computed gradient for
    truncation 1 is checked too.
  - AC-10 counts `activation` calls of the sigmoid and tanh classes; AC-11 wraps the public
    functions of the activation object and counts outermost calls only.
  - AC-13: JSON fields may be at the top level or in the `results` entries; `truncate` is
    checked for RNN runs only.
  - AC-15 runs `tests/integration` and `tests/test_conv_pool.py` in the default configuration.
  - Existing unit tests the implementation must keep passing unchanged: exact zero beyond the
    truncation in `test_a2_recurrent.py`; the counts of activation objects built in
    `test_slice3_built_once_and_float.py`; the static check of the three layer files.
  - No locked earlier test other than REFAC-007's `test_recorded.py` was found to compare
    sigmoid or recurrent results with fixed values; the search was not exhaustive.
- Correction after Gate A (human approved 2026-12-13, re-locked): the sigmoid criterion
  first asked for `4e-16` relative agreement with the old formula for `x >= -30`. The old
  formula is itself inaccurate for negative inputs (worst relative error against 50-digit
  arithmetic: 1.8e-15 on [-30, -4], 3.5e-15 on [-700, -30]); the new one is within 3.0e-16 on
  the whole range. The criterion demanded the old rounding error. It now compares with the
  exact value, at the same `4e-16`; the `1e-15` absolute agreement with the old formula is
  kept. Three tests of `test_sigmoid.py` changed through their shared assertion.
- Proof assumption: none. No criterion is `formal` or `eval`.

## 16. Approvals

| Gate | By | Date | Notes |
|---|---|---|---|
| A: spec + acceptance tests locked | | | via `scripts/lock-acceptance.sh`; includes section 7 (re-lock of REFAC-007) |
| B: human acceptance (if required) | | | Not required (medium risk) |

## 17. Traceability (filled during delivery)

| Req | AC | Implementation files | Tests | Evidence log | Verdict |
|---|---|---|---|---|---|
| FR-01 | AC-01, AC-02 | | | | |
| FR-02 | AC-10 | | | | |
| FR-03 | AC-03, AC-10, V-01 | | | | |
| FR-04 | AC-05, AC-11, V-01 | | | | |
| FR-05 | AC-03 to AC-09, AC-15 to AC-17 | | | | |
| FR-06 | AC-13 | | | | |
| FR-07 | AC-14 | | | | |
