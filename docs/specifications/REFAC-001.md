# REFAC-001: Backend refactor phase 1: safety net (gradient tests, optimizer tests, benchmark)

| Field | Value |
|---|---|
| Task ID | REFAC-001 |
| Risk class | medium |
| Created | 2026-12-12 |
| Status | DRAFT |
| Source | `../notes/backend-refactor-spec.md` (Dec 12, 2026), "Migration plan", phase 1 |
| Roadmap | `docs/architecture/backend-refactor-roadmap.md` |

## 1. Problem statement

The backend refactor rewrites every layer, the optimizers and the trainer of `ztlearn`. Today
the only tests are the 32 in `tests/test_conv_pool.py` (im2col, `Conv2D`, pooling, dropout), so
a rewrite could change the maths of any other layer, activation, objective or optimizer
without anything failing. There is also no script that reproduces the speed baseline the
refactor must not regress.

Phase 1 builds that safety net and nothing else: numerical gradient tests, optimizer step
tests, tests that pin the eight known bugs, and a benchmark script. **No file under
`ztlearn/` changes in this task.**

## 2. Functional requirements

| ID | Requirement |
|---|---|
| FR-01 | A reusable finite-difference gradient checker exists for the tests. |
| FR-02 | Every layer with a backward pass has a finite-difference test of its input gradient, and of each of its parameter gradients. |
| FR-03 | Every registered activation and every objective class has a finite-difference test of its derivative. |
| FR-04 | Every registered optimizer has a test of three consecutive steps against hand-computed values, applied the way layers apply updates today, so that it fails when state is lost between steps. |
| FR-05 | Each of the eight known bugs in the source spec has a named test that asserts the *correct* behaviour. |
| FR-06 | A test that fails because of a library defect is marked as a strict expected failure with a reason; the suite as a whole passes. |
| FR-07 | `benchmarks/cnn_batch.py` times one training batch of the digits CNN at 8×8 and 28×28 input and reports the result. |
| FR-08 | `setup.py` requires Python 3.9 or later (open decision 5 of the source spec, assumed "raise to 3.9"). |
| FR-09 | Library behaviour is unchanged: no tracked file under `ztlearn/` is modified, and the existing 32 tests still pass. |

## 3. Non-functional requirements

- **Run time.** `pytest tests/unit` finishes in under 120 seconds on the development machine.
  Gradient tests use small shapes (for example batch 2 to 4, spatial size at most 6).
- **Determinism.** Every test seeds its own random data. Running `pytest tests/unit` twice
  gives the same outcome for every test.
- **Portability to phase 2.** Phase 2 removes `prep_layer`, `pass_forward` and
  `pass_backward`. Layer tests therefore reach layers only through one adapter module
  (section 4.2), so that phase 2 changes the adapter and not each test.
- **Dependencies.** No new runtime dependency. Tests use numpy and pytest only.
- **Benchmark numbers are recorded, not asserted.** Wall time depends on the machine, so no
  test fails on a timing. The measured numbers go into the completion report next to the
  baseline (60 ms at 8×8; 915 to 1,040 ms at 28×28).

## 4. Public interface

### 4.1 Gradient checker: `tests/unit/gradcheck.py`

A plain module that imports only numpy and the standard library, has no import-time side
effects, and can be loaded from its file path with `importlib.util.spec_from_file_location`.

```python
def numerical_gradient(func, x, eps = 1e-6):
    """Central-difference gradient of the scalar-valued func() with respect to x.

    func takes no arguments and reads x (a float64 numpy array) from its closure.
    Each element x[i] is set to x[i] + eps, then x[i] - eps, then restored to its exact
    original value. Returns a float64 array with the shape of x whose element i is
    (func_plus - func_minus) / (2 * eps). x is unchanged on return.
    Raises TypeError if x is not a float64 numpy array.
    """

def assert_gradients_close(analytic, numeric, atol = 1e-5):
    """Raise AssertionError unless analytic and numeric have the same shape and
    max(abs(analytic - numeric)) <= atol. A NaN or infinity in either array also raises
    AssertionError. The message includes the maximum absolute difference."""
```

### 4.2 Layer adapter: `tests/unit/layer_adapter.py`

The only test module that names `prep_layer`, `pass_forward`, `pass_backward` or a layer's
weight attributes. Its functions are free for the implementer to design, but it must offer at
least: build a layer for a given per-sample input shape and initializer; run a forward pass;
run a backward pass and return the input gradient; list a layer's parameter arrays by name;
return the gradient the layer computed for each parameter.

Layers apply the optimizer inside `pass_backward` today, so a parameter gradient is recovered
from the update itself: with plain `sgd`, a constant learning rate `lr` (decay disabled) and
weights `W`, the gradient is `(W_before - W_after) / lr`.

### 4.3 Test modules and test IDs

Acceptance tests check for these node IDs with `pytest --collect-only -q tests/unit`. The text
in brackets is the parametrize ID.

| File under `tests/unit/` | Test function | Required parametrize IDs |
|---|---|---|
| `test_layer_gradients.py` | `test_input_gradient` | `Activation`, `Dense`, `Dropout`, `Flatten`, `Reshape`, `UpSampling2D`, `MaxPooling2D`, `AveragePool2D`, `Conv2D`, `ConvLoop2D`, `BatchNormalization`, `LayerNormalization1D`, `RNN`, `GRU`, `LSTM` |
| `test_layer_gradients.py` | `test_parameter_gradient` | One per parameter array, as `<LayerClass>-<attribute name>`. Required exactly: `Dense-weights`, `Dense-bias`, `Conv2D-weights`, `Conv2D-bias`. Required at least one ID with each prefix: `ConvLoop2D-`, `Embedding-`, `BatchNormalization-`, `LayerNormalization1D-`, `RNN-`, `GRU-`, `LSTM-`. |
| `test_activation_gradients.py` | `test_derivative` | Every key of `ActivationFunction._functions`: `elu`, `selu`, `relu`, `tanh`, `linear`, `identity`, `sigmoid`, `softmax`, `softplus`, `leaky_relu`, `elliot_sigmoid` |
| `test_objective_gradients.py` | `test_derivative` | Every objective class: `MeanSquaredError`, `HellingerDistance`, `HingeLoss`, `BinaryCrossEntropy`, `CategoricalCrossEntropy`, `KLDivergence`, `HuberLoss` |
| `test_optimizer_steps.py` | `test_three_steps` | Every key of `OptimizationFunction._optimizers`: `sgd`, `adam`, `adamax`, `adagrad`, `rmsprop`, `adadelta`, `sgd_momentum`, `nestrov` |
| `test_known_bugs.py` | the eight functions in section 4.4 | none |

Exemptions, each stated in a comment in the test file: `ConvToeplitzMat` has no backward pass
and gets no gradient test; `Embedding` takes integer indices, so it has parameter-gradient
tests but no input-gradient test; the abstract `Layer` and `Conv`/`Pool` bases are not tested
directly.

### 4.4 Known-bug tests: `tests/unit/test_known_bugs.py`

Each test asserts the behaviour the source spec calls correct. "Run" bugs were reproduced
before this task; "Read" bugs were found by reading code.

| Test function | Asserts | Evidence |
|---|---|---|
| `test_bug_optimizer_state_lost` | With `adam`, three updates of one weight array through `OptimizationFunction(spec).update(...)` (a fresh wrapper per update, as layers do) equal three steps of published Adam with `m`, `v` carried over. | Run |
| `test_bug_sgd_momentum_kwarg_ignored` | `SGDMomentum(momentum = 0.9).momentum == 0.9`. | Run |
| `test_bug_conv2d_input_shape_overwritten` | After one forward pass on a batch, `Conv2D.input_shape` is still the per-sample shape and `output_shape` is unchanged. | Run |
| `test_bug_batchnorm_per_pixel_parameters` | `BatchNormalization` built on a `(C, H, W)` input has `2 * C` parameters. | Read |
| `test_bug_backward_uses_updated_weights` | For a trainable `Dense` layer with `sgd` and a learning rate of at least 0.1, the input gradient returned by the backward pass equals `grad @ W_before.T`, where `W_before` is a copy of the weights taken before the backward pass. | Read |
| `test_bug_dropout_inference_scaling` | `Dropout(0.5)` in inference mode returns its input unchanged. | Read |
| `test_bug_upsampling2d_backward_drops_gradient` | `UpSampling2D` backward returns, for each input element, the sum of the upstream gradient over that element's block. | Read |
| `test_bug_initializer_discards_seed` | Two layers built after seeding the library's random source with the same seed have identical weights, for a random initializer. | Read |

### 4.5 Expected-failure markers

- Form: `@pytest.mark.xfail(strict = True, reason = '<TAG>: <one sentence>')`, or
  `pytest.param(..., marks = pytest.mark.xfail(strict = True, reason = ...))` for one
  parametrize case. `strict = True` is required: when phase 2 fixes the bug the test turns
  into a failure until the marker is removed.
- `<TAG>` is `KNOWN-BUG` for a failure caused by one of the eight bugs in section 4.4, and
  `UNLISTED` for a failure caused by any other library defect the tests uncover.
- A marker is allowed only on a test that was run and seen to fail. A known-bug test whose bug
  does not reproduce carries no marker, passes, and is reported as "not reproduced".
- No `skip`, no non-strict `xfail`, no `xfail` without a reason, no `raises`-less blanket
  `try/except` around an assertion.
- Every marked test is listed in `tests/unit/KNOWN_FAILURES.md`: node ID, tag, the observed
  and the expected value, and the library file and line that causes it.

### 4.6 Benchmark: `benchmarks/cnn_batch.py`

```text
.venv/bin/python benchmarks/cnn_batch.py [--size {8,28,all}] [--repeats N] [--warmup N]
                                         [--batch-size N] [--json PATH]

  --size        input height and width; default all (8 then 28)
  --repeats     timed batches per size; default 5; must be >= 1
  --warmup      untimed batches before timing; default 1; must be >= 0
  --batch-size  default 128; must be >= 1
  --json        also write the results to PATH as JSON
```

- The model is the one in `examples/digits/digits_cnn.py` with `input_shape = (1, S, S)`:
  Conv2D(32, 3×3, relu, same) → Dropout(0.25) → BatchNormalization → Conv2D(64, 3×3, relu,
  same) → MaxPooling2D(2×2) → Dropout(0.25) → BatchNormalization → Flatten → Dense(256, relu)
  → Dropout(0.5) → BatchNormalization → Dense(10, softmax); `init_method = 'he_uniform'`,
  loss `categorical_crossentropy`, optimizer `Adam(lr = 0.001)`.
- One timed unit is one `model.train_on_batch` call on synthetic float64 data with one-hot
  labels over 10 classes, generated from a fixed seed. No dataset is read or downloaded.
- It runs from any working directory, opens no plot window, and writes no file except `PATH`.
- Standard output: one line per size containing the model name, the median and the minimum
  time in milliseconds. Exit code 0.
- JSON written to `PATH`:

```json
{
  "numpy_version": "2.5.5",
  "cpu_count": 16,
  "results": [
    {"model": "cnn_8x8", "input_size": 8, "batch_size": 128, "dtype": "float64",
     "optimizer": "adam", "repeats": 5, "warmup": 1, "median_ms": 60.1, "min_ms": 58.7,
     "times_ms": [60.1, 58.7, 61.0, 60.4, 59.9]}
  ]
}
```

  `model` is `cnn_8x8` or `cnn_28x28`. `times_ms` has `repeats` entries, all greater than 0;
  `median_ms` and `min_ms` are the median and minimum of `times_ms`.
- An invalid argument (`--size 16`, `--repeats 0`, `--batch-size 0`, `--warmup -1`) exits
  with code 2 and a usage message on standard error, and writes no JSON file.

### 4.7 `setup.py`

`REQUIRES_PYTHON = '>=3.9'`. The classifier `Programming Language :: Python :: 3.6` is
replaced by `Programming Language :: Python :: 3.9`. Nothing else in `setup.py` changes.

## 5. Inputs, outputs and state changes

| Input | Expected output / state change |
|---|---|
| `.venv/bin/python -m pytest tests/unit -q` | Exit code 0. No failed, no error, no skipped, no XPASS. Some tests xfailed. |
| `.venv/bin/python -m pytest tests/test_conv_pool.py -q` | `32 passed`. |
| `.venv/bin/python -m pytest tests/unit --collect-only -q` | Lists every node ID required by section 4.3 and 4.4. |
| `numerical_gradient` on `sum(x ** 2)` | `2 * x` within `1e-7`; `x` bit-identical afterwards. |
| `assert_gradients_close(g, g * 1.01)` with entries of magnitude 1 | `AssertionError`. |
| `benchmarks/cnn_batch.py --size 8 --repeats 2 --warmup 1 --json out.json` | Exit code 0; `out.json` matches section 4.6 with one result. |
| `benchmarks/cnn_batch.py --size 16` | Exit code 2; no JSON written. |
| `git status --porcelain -- ztlearn` | No modified, added or deleted tracked file. |

## 6. Architectural constraints

- Nothing under `ztlearn/` is edited, including to make a test easier to write. If a test
  cannot be written without a library change, the implementer stops and reports.
- Gradient tests run in float64, with the tolerance from the source spec: `1e-5` absolute.
- The scalar used for finite differences is `sum(output * R)` for a fixed random array `R`,
  so the upstream gradient passed to the backward pass is `R`. This exercises every output
  element with a different weight.
- Inputs avoid non-differentiable points: at least `1e-3` away from the kink of `relu`,
  `leaky_relu`, `elu`, `selu`, hinge and Huber; no ties inside a max-pooling window.
- Layers with a random draw (`Dropout`) are tested with the draw held fixed across the
  finite-difference evaluations. `BatchNormalization` is tested in training mode.
- The input-gradient test of a parametric layer checks the gradient maths, not the update
  order: it runs with the layer frozen (`trainable = False`) or a learning rate of 0. The
  update-order bug has its own test in section 4.4.
- Expected values in `test_three_steps` are literals worked out by hand from the published
  update rule, with the derivation in a comment. They are not produced by calling library
  code or by a second implementation inside the test. Learning-rate decay is disabled
  (`decay_lr = False`) so the learning rate is the constant given.
- Objective tests differentiate the mean loss the trainer reports, with respect to the
  predictions. Where the library's convention deliberately differs from the plain derivative
  (for example `CategoricalCrossEntropy.derivative` returning `predictions - targets`, which
  is the gradient with respect to the logits of a preceding softmax), the test states the
  convention it checks in a comment and checks that composition. A scale convention (sum
  versus mean over the batch) is handled the same way: stated, then tested as stated.
- Tests follow the repository style (column-aligned `=`, spaces around `=` in keyword
  arguments) and the numpy 2 rules in `CLAUDE.md`.
- `pytest.ini` uses `--import-mode=importlib`, which does not put test directories on
  `sys.path`. Shared helpers are made importable from a `tests/unit/conftest.py`.

## 7. Affected components and dependencies

| Component | Change | Risk of side effects |
|---|---|---|
| `tests/unit/` (new files) | Gradient checker, layer adapter, five test modules, `conftest.py`, `KNOWN_FAILURES.md` | None on the library. A wrong test gives false confidence in later phases; mitigated by AC-09 to AC-12. |
| `benchmarks/cnn_batch.py` (new) | Benchmark script | None; imports the library, changes nothing. |
| `setup.py` | `python_requires` and one classifier | Installs on Python 3.5 to 3.8 are refused. numpy 2 already refuses them. |
| `ztlearn/**` | None | Enforced by AC-14. |
| `tests/test_conv_pool.py` | None | Enforced by AC-15. |

## 8. Edge cases and failure paths

- Invalid input: `numerical_gradient` given a float32 or integer array raises `TypeError`
  (a float32 array would give finite-difference noise above the tolerance and a misleading
  failure). `assert_gradients_close` with mismatched shapes or a NaN raises `AssertionError`.
  Invalid benchmark arguments exit with code 2.
- Missing data: none is read. The benchmark and the tests generate their data.
- Permissions: an unwritable `--json` path makes the benchmark exit non-zero with the
  operating system's error; it is not caught.
- Dependency failure / timeout: not applicable; no network.
- Duplicates / concurrency: tests share no state. Each seeds its own data and builds its own
  layer, so they pass in any order (`pytest -p no:randomly` is not required).
- A "Read" bug that does not reproduce: the test stays, unmarked and passing, and the
  completion report says the bug was not reproduced.
- A defect outside the known-bug list: marked `UNLISTED` per section 4.5 and reported to the
  human in the completion report. It is not fixed in this task.

## 9. Error handling requirements

A failing gradient check reports the layer or function, the parameter, and the maximum
absolute difference. No test catches an exception in order to pass. The benchmark does not
catch errors from the library: a crash in a training batch is a non-zero exit with the
traceback.

## 10. Acceptance criteria

| ID | Criterion (Given / When / Then) | Level | Test type | Test(s) |
|---|---|---|---|---|
| AC-01 | Given `tests/unit/gradcheck.py` loaded from its path, when `numerical_gradient` is called for `sum(x ** 2)`, `sum(sin(x))` and `sum(A * x)` on float64 arrays of 1, 2 and 4 dimensions, then the result equals the exact gradient within `1e-7`, has the shape of `x`, and `x` is bit-identical afterwards. A float32 or integer `x` raises `TypeError`. | MANDATORY | acceptance | `tests/acceptance/REFAC-001/` |
| AC-02 | Given two arrays, when `assert_gradients_close` is called, then it returns without error if the maximum absolute difference is at most `atol`, and raises `AssertionError` if it is larger, if the shapes differ, or if either array contains NaN or infinity. The default `atol` is `1e-5`. | MANDATORY | acceptance | `tests/acceptance/REFAC-001/` |
| AC-03 | When `pytest tests/unit --collect-only -q` runs, then it exits 0 and lists `test_layer_gradients.py::test_input_gradient[X]` for each of the 15 layer IDs in section 4.3. | MANDATORY | acceptance | `tests/acceptance/REFAC-001/` |
| AC-04 | When the same collection runs, then it lists `test_parameter_gradient[Dense-weights]`, `[Dense-bias]`, `[Conv2D-weights]`, `[Conv2D-bias]`, and at least one ID with each of the seven prefixes in section 4.3. | MANDATORY | acceptance | `tests/acceptance/REFAC-001/` |
| AC-05 | When the same collection runs, then it lists `test_activation_gradients.py::test_derivative[K]` for every key `K` of `ActivationFunction._functions`, and `test_objective_gradients.py::test_derivative[C]` for the name `C` of every distinct class in `ObjectiveFunction._functions`. | MANDATORY | acceptance | `tests/acceptance/REFAC-001/` |
| AC-06 | When the same collection runs, then it lists `test_optimizer_steps.py::test_three_steps[K]` for every key `K` of `OptimizationFunction._optimizers`. | MANDATORY | acceptance | `tests/acceptance/REFAC-001/` |
| AC-07 | When the same collection runs, then it lists the eight `test_known_bugs.py::test_bug_*` functions named in section 4.4. | MANDATORY | acceptance | `tests/acceptance/REFAC-001/` |
| AC-08 | When `pytest tests/unit -q -rA` runs, then it exits 0 and reports zero failed, zero errors, zero skipped and zero XPASS; at least one test passed; `test_bug_optimizer_state_lost`, `test_bug_sgd_momentum_kwarg_ignored` and `test_bug_conv2d_input_shape_overwritten` are reported XFAIL; and every XFAIL reason starts with `KNOWN-BUG:` or `UNLISTED:`. | MANDATORY | acceptance | `tests/acceptance/REFAC-001/` |
| AC-09 | Given a pytest plugin that multiplies the input gradient returned by `Dense.pass_backward` by 1.01, when `pytest tests/unit/test_layer_gradients.py` runs with it, then `test_input_gradient[Dense]` is reported FAILED. With a plugin that multiplies the weight gradient `Dense` hands to its optimizer by 1.01, `test_parameter_gradient[Dense-weights]` is reported FAILED. | MANDATORY | acceptance | `tests/acceptance/REFAC-001/` |
| AC-10 | Given a plugin that multiplies the value returned by `TanH.derivative` by 1.01, when `pytest tests/unit/test_activation_gradients.py` runs with it, then `test_derivative[tanh]` is reported FAILED. | MANDATORY | acceptance | `tests/acceptance/REFAC-001/` |
| AC-11 | Given a plugin that multiplies the value returned by `MeanSquaredError.derivative` by 1.01, when `pytest tests/unit/test_objective_gradients.py` runs with it, then `test_derivative[MeanSquaredError]` is reported FAILED. | MANDATORY | acceptance | `tests/acceptance/REFAC-001/` |
| AC-12 | Given a plugin that makes `SGD.update` apply twice the learning rate, when `pytest tests/unit/test_optimizer_steps.py` runs with it, then `test_three_steps[sgd]` is reported FAILED. Without any plugin, `test_three_steps[sgd]` is reported PASSED. | MANDATORY | acceptance | `tests/acceptance/REFAC-001/` |
| AC-13 | When `benchmarks/cnn_batch.py --size 8 --repeats 2 --warmup 1 --json PATH` runs from a working directory outside the repository, then it exits 0, prints a line containing `cnn_8x8`, and `PATH` holds JSON matching section 4.6: one result with `input_size` 8, `batch_size` 128, `dtype` `float64`, `optimizer` `adam`, two positive `times_ms`, and `median_ms`, `min_ms` consistent with them. `--size 16`, `--repeats 0`, `--batch-size 0` and `--warmup -1` each exit 2 and write no file. | MANDATORY | acceptance | `tests/acceptance/REFAC-001/` |
| AC-14 | When `git status --porcelain -- ztlearn` runs, then no tracked file under `ztlearn/` is modified, added, deleted or renamed. | MANDATORY | acceptance | `tests/acceptance/REFAC-001/` |
| AC-15 | When `pytest tests/test_conv_pool.py -q` runs, then it reports `32 passed` and exits 0. | MANDATORY | acceptance | `tests/acceptance/REFAC-001/` |
| AC-16 | `setup.py` contains `REQUIRES_PYTHON = '>=3.9'` (any spacing around `=`), no longer contains `3.5.0` or the `Python :: 3.6` classifier, and contains the `Python :: 3.9` classifier. | MANDATORY | acceptance | `tests/acceptance/REFAC-001/` |
| AC-17 | `tests/unit/KNOWN_FAILURES.md` exists, and names the node ID of every test that AC-08's run reports XFAIL. | MANDATORY | acceptance | `tests/acceptance/REFAC-001/` |
| AC-18 | Outside `tests/unit/layer_adapter.py`, no file in `tests/unit/` contains the strings `pass_forward`, `pass_backward` or `prep_layer`. | MANDATORY | acceptance | `tests/acceptance/REFAC-001/` |
| AC-19 | When `benchmarks/cnn_batch.py --size 28 --repeats 1 --warmup 0 --json PATH` runs, then it exits 0 and `PATH` holds one result with `model` `cnn_28x28`. | OPTIONAL | acceptance | `tests/acceptance/REFAC-001/` (marked `slow`) |
| AC-20 | `pytest tests/unit` completes in under 120 seconds. | OPTIONAL | acceptance | `tests/acceptance/REFAC-001/` |

Criteria the independent verifier judges by reading, because no test can decide them:

- V-01 (MANDATORY): the expected values in `test_three_steps` are hand-derived literals with
  the derivation shown, for all eight optimizers.
- V-02 (MANDATORY): `test_parameter_gradient` has one case for *every* parameter array of
  every parametric layer (compare the IDs with the arrays each layer allocates in
  `prep_layer`).
- V-03 (MANDATORY): every xfail marker corresponds to a real library defect, located in
  `KNOWN_FAILURES.md`, and not to a mistake in the test.

## 11. Testing strategy

- **Acceptance tests** (`tests/acceptance/REFAC-001/`) treat the unit suite as the product.
  They load the gradient checker directly (AC-01, AC-02), run pytest in a subprocess and
  parse collection and result output (AC-03 to AC-08, AC-15, AC-17), run it again with small
  sabotage plugins loaded with `-p` to prove the suite detects a 1% gradient error and a
  wrong step size (AC-09 to AC-12), run the benchmark as a subprocess (AC-13, AC-19), and
  inspect files and git state (AC-14, AC-16, AC-18).
- Sabotage plugins live in `tests/acceptance/REFAC-001/` and are put on `PYTHONPATH` for the
  subprocess only. They patch library classes in memory; they never write to `ztlearn/`.
- **Unit tests** (`tests/unit/`) are this task's deliverable, written by the implementer.
- **Integration, regression, e2e:** none in this task. The regression suite command also
  runs `tests/unit`, so it repeats the unit result.
- **Not tested automatically:** V-01 to V-03 above (verifier reads the code); the benchmark
  numbers against the baseline (orchestrator runs `benchmarks/cnn_batch.py --json` and
  records the output in the completion report); "every script in `examples/` runs", which
  holds trivially because AC-14 shows the library is unchanged.

## 12. Security and privacy

N/A. The task adds tests and a local benchmark. It handles no credentials, personal data or
network input, and changes no shipped library code.

## 13. Risk assessment *(high risk only)*

Not high risk.

## 14. Rollback / recovery plan *(high risk only)*

Not high risk. Reverting the commit removes the new files and restores `setup.py`.

## 15. Assumptions and open questions

- Assumption: the six phases of the source spec are delivered as six tasks, REFAC-001 to
  REFAC-006, each with its own spec, Gate A and verification. This task is phase 1 only.
- Assumption: open decision 5 of the source spec is taken as written ("raise to 3.9").
- Assumption: gradient and optimizer tests live in `tests/unit/`, which is where the
  repository's runners (`scripts/test-unit.sh`) look. `tests/test_conv_pool.py` stays where
  it is, because the source spec refers to it by that path.
- Assumption: the source spec's test "a backward pass leaves every parameter value unchanged"
  belongs to phase 2. Under the current contract a backward pass updates parameters by
  design, so in phase 1 only the bug it causes is pinned (`test_bug_backward_uses_updated_weights`).
- Assumption: the tests "save then load gives identical predictions", "two runs with the same
  `B.seed` give identical losses" and "the suite runs once per backend" belong to phases 5, 4
  and 6, where those features are added.
- Assumption: defects outside the known-bug list are pinned with an `UNLISTED` strict xfail
  and reported, not fixed, because phase 1 may not change library behaviour. Two candidates
  were seen while reading and are not yet reproduced: `Softmax.derivative` returns only the
  diagonal of the Jacobian (`s * (1 - s)`), and `Linear.derivative` returns `np.eye(rows,
  cols)` where an array of ones is expected. Locking this spec approves that handling.
- Assumption: `Embedding` has no input-gradient test, since its input is integer indices.
- Interpretation made by the acceptance tests (recorded before Gate A): for AC-09 the
  weight-gradient sabotage scales the gradients in every optimizer `update` call made inside
  `Dense.pass_backward`, bias included. `test_input_gradient[Dense]`,
  `test_parameter_gradient[Dense-weights]`, `test_derivative[tanh]`,
  `test_derivative[MeanSquaredError]` and `test_three_steps[sgd]` must therefore carry no
  xfail marker, or the sabotage would show as XFAIL instead of FAILED.
- Interpretation: AC-17 accepts a node ID in `KNOWN_FAILURES.md` either as the full path or
  relative to `tests/unit/`.
- Interpretation: AC-14 also counts a new untracked file under `ztlearn/` as a violation,
  except `__pycache__`. AC-13 also requires that the benchmark leaves no file other than the
  JSON in its working directory and prints usage to standard error on a bad argument.
- Proof assumption: none. No criterion is `formal`.
- Open question (not blocking): whether `UNLISTED` defects are fixed in phase 2 alongside the
  known bugs. Decided when the phase 2 spec is written, once the list exists.

## 16. Approvals

| Gate | By | Date | Notes |
|---|---|---|---|
| A: spec + acceptance tests locked | | | via `scripts/lock-acceptance.sh` |
| B: human acceptance (if required) | | | Not required (medium risk) |

## 17. Traceability (filled during delivery)

| Req | AC | Implementation files | Tests | Evidence log | Verdict |
|---|---|---|---|---|---|
| FR-01 | AC-01, AC-02 | | | | |
| FR-02 | AC-03, AC-04, AC-09, AC-18, V-02 | | | | |
| FR-03 | AC-05, AC-10, AC-11 | | | | |
| FR-04 | AC-06, AC-12, V-01 | | | | |
| FR-05 | AC-07 | | | | |
| FR-06 | AC-08, AC-17, V-03 | | | | |
| FR-07 | AC-13, AC-19 | | | | |
| FR-08 | AC-16 | | | | |
| FR-09 | AC-14, AC-15 | | | | |
