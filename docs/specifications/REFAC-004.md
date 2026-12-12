# REFAC-004: Backend refactor phase 4: float type, randomness and speed

| Field | Value |
|---|---|
| Task ID | REFAC-004 |
| Risk class | medium |
| Created | 2026-12-12 |
| Status | DRAFT |
| Source | `../notes/backend-refactor-spec.md` (Dec 12, 2026): "Float type", "Randomness", "Optimizer", "Data", "Still required in the refactor", migration phase 4 |
| Builds on | REFAC-003 (commit `a045fdc`, branch `refac-003-backend`) |
| Roadmap | `docs/architecture/backend-refactor-roadmap.md` |

## 1. Problem statement

After REFAC-003 all array maths goes through the backend, but the library still behaves as it
did on numpy alone:

- The default float type is float64, so every matrix product costs about twice what it would
  in float32.
- Random draws come from numpy's global generator. The library is seeded with
  `np.random.seed`, which no other backend can honour.
- `Optimizer.step` builds a new array for every parameter and every piece of state on every
  step (about 190 ms of a 965 ms 28×28 CNN batch in the source spec's measurement).
- The recurrent layers build their activation objects on every forward and backward call, and
  the optimizer builds a decay object on every step.
- `minibatches` builds the list of all batches first, which is a second copy of the dataset.

Phase 4 changes these five things. It is the first phase after phase 2 that changes results:
numbers differ in the low digits because of float32, and seeded runs give different (but now
reproducible) numbers because the generator changes.

## 2. Functional requirements

| ID | Requirement |
|---|---|
| FR-01 | `B.floatx()` is `'float32'` by default. Creation and random functions use it when no dtype is given. Parameters are created in it. |
| FR-02 | The trainer converts every batch of inputs and labels to `B.floatx()`. With the default setting a model never holds or returns a float64 array. |
| FR-03 | Backend functions, activations, objectives, layers and optimizers keep the float type of their inputs. Elementwise backend functions given a Python number return a Python float. |
| FR-04 | The backend owns one random generator. `B.seed(n)` seeds it and is the only way to seed the library. Every library draw comes from it. No library code reads or advances numpy's global generator. |
| FR-05 | Functions with their own seed argument (`shuffle_data`, `train_test_split`, `kfold_split`, `KMeans(random_state=)`) keep giving the values they give at `a045fdc` when the seed is given, and draw from the backend generator when it is `None`. |
| FR-06 | `Optimizer.step` updates values and state through the backend's in-place-or-return functions and, on the numpy backend, allocates no array the size of a parameter after its first steps. |
| FR-07 | Activation, objective, initializer, regularizer and decay objects are built once per layer, model, optimizer or estimator, and not on each batch. |
| FR-08 | `minibatches` is a generator that makes each batch when it is asked for. `num_batches` returns the batch count. `fit` and `evaluate` use them. |
| FR-09 | `benchmarks/cnn_batch.py` can run in either float type and seeds through `B.seed`. |
| FR-10 | Everything the REFAC-002 and REFAC-003 acceptance suites assert, other than the items this task changes on purpose, still holds (section 11, "Earlier suites"). |
| FR-11 | The Sphinx docs describe the float type, seeding and the in-place functions. Replacement text for `CLAUDE.md` is supplied, not applied. |

Out of scope: batched recurrent maths (the source spec lists it under "Still required" but
assigns it to no phase; see section 15), save and load (phase 5), a second backend (phase 6),
`ZTLEARN_FLOATX` or any other new environment variable, the notebooks, the long examples.

## 3. Non-functional requirements

- **Speed.** Not asserted by tests, because timings on a shared machine swing by more than the
  effect. The orchestrator measures `benchmarks/cnn_batch.py` on this tree and on a scratch
  checkout of `a045fdc`, alternately, at least 3 rounds of 7 repeats, and reports minimum and
  median times. Targets, reported as findings if missed:
  - 28×28, float32 on this tree against float64 at `a045fdc`: minimum time at most 0.85 times.
  - 28×28 and 8×8, float64 on this tree (`--floatx float64`) against `a045fdc`: minimum time
    at most 1.10 times.
- **Compatibility.** Public names of 2.0.0 stay. The version stays 2.0.0. Deliberate behaviour
  changes are listed in section 5.
- **Dependencies.** None added.
- **Accuracy.** `examples/digits/digits_cnn.py` reaches at least 97% test accuracy (AC-27).

## 4. Public interface

### 4.1 Float type

```python
B.floatx()                 # 'float32' in a fresh process
B.set_floatx('float64')    # call before building any model; affects arrays created afterwards
```

- `zeros`, `ones`, `empty`, `full`, `eye`, `normal`, `uniform` and `dropout_mask` return
  `floatx()` when `dtype` is `None`; an explicit `dtype` wins. `zeros_like`, `ones_like`,
  `asarray` and `arange` keep the behaviour of REFAC-003.
- Every initializer in `InitializeWeights._methods` returns `floatx()` arrays, including
  `identity` (which is hard-coded to float32 today).
- `sqrt`, `exp`, `log`, `square`, `abs`, `tanh` and `sign` given a Python `int` or `float`
  return a Python `float` (`type(result) is float`). Given an array they keep its dtype.
- `Trainer.train_on_batch`, `test_on_batch` and `predict` convert the inputs (and the labels,
  where there are labels) with `B.asarray(x, dtype = B.floatx())` before use. The caller's
  arrays are not changed. `fit` and `evaluate` go through these. `train_on_batch` and
  `test_on_batch` return `(loss, acc)` with both `isinstance(..., float)`.
- `Regression` and its subclasses, and `Perceptron`, convert the data given to `fit` and
  `predict` the same way. `KMeans`, `KNN` and `PCA` keep working in the type of their data.
- Mixing float types (changing `floatx` after a model is built, or calling a layer directly
  with an input of another float type) is not supported and not specified.

### 4.2 Randomness

```python
B.seed(n)     # n: int >= 0, or None to reseed from the operating system
```

- `B.seed(True)`, `B.seed(1.5)`, `B.seed('1')` raise `TypeError`. `B.seed(-1)` raises
  `ValueError`. Returns `None`. `seed` is in `B.__all__`.
- In a fresh process the generator is seeded from the operating system.
- `normal`, `uniform`, `dropout_mask`, `permutation` and `randint` draw from the generator.
  After `B.seed(n)` the same calls in the same order give the same values, in the same
  process and in another process.
- `np.random.seed` has no effect on any library draw, and no library call changes
  `np.random.get_state()`.
- `B.random_state(seed)`: with a seed it is unchanged from REFAC-003 (its own legacy numpy
  generator, so `shuffle_data(x, y, random_seed = s)` reorders with
  `np.random.RandomState(s).permutation(len(x))`); with `None` it draws from the backend
  generator.
- The generator class is the backend's choice. Values for a given seed are not part of the
  contract across library versions or backends.
- Under `ztlearn/` (every file, the backend and datasets included) there is no call of
  `np.random.seed` and no call of a global-stream function (`np.random.normal`, `uniform`,
  `random`, `rand`, `randn`, `randint`, `permutation`, `shuffle`, `choice`, `binomial`,
  `random_sample`). `np.random.default_rng`, `Generator`, `RandomState(...)` and methods of
  generator objects are allowed inside `ztlearn/backend/`.

### 4.3 Optimizer step

```python
optimizer.step(parameters, epoch_num = 0)    # signature unchanged
```

- The update rules, per-parameter state, step count, skipping of frozen parameters and of
  parameters without a gradient, and the `ValueError` raised before anything is changed for
  duplicate names or a gradient of the wrong shape, are as in REFAC-002.
- New: on the numpy backend the step writes into the existing value and state arrays.
  `p.value` after a step may be the same array object as before, so a caller that wants the
  old values takes `B.copy(p.value)` first. Callers must not rely on either aliasing or its
  absence.
- The step does not change `p.grad`, and keeps no reference to it: writing into a gradient
  array after the step does not change any later step.
- The step keeps the dtype of each value.
- The in-place-or-return family may grow beyond `iadd`, `isub`, `imul` (for example a
  scaled add or a "compute into this scratch array" function). Each addition is a function of
  the backend, is listed in `__all__` and in `docs/source/backend.rst`, returns its result,
  and is used by callers only by rebinding the result. Code outside the backend still passes
  no `out=` argument and writes into no array itself.
- `Optimizer.update_rule` is internal and may change or go.

### 4.4 Objects built once

After `compile` and one training batch, further calls of `train_on_batch`, `test_on_batch` and
`predict` construct no `ActivationFunction`, `ObjectiveFunction`, `InitializeWeights`,
`RegularizationFunction` or `DecayFunction`, whatever the `epoch_num`. The number of such
objects an estimator's `fit` constructs does not depend on its number of epochs. The
constructors of these five classes keep accepting the arguments they accept today.

### 4.5 Batches

```python
from ztlearn.utils import minibatches, num_batches

minibatches(input_data, input_label, batch_size, shuffle)   # generator of (data, label) pairs
num_batches(num_samples, batch_size)                        # -> int, ceil(num_samples / batch_size)
```

- `minibatches(...)` returns a generator (`inspect.isgenerator`). Without `shuffle` the
  batches are consecutive slices in order. With `shuffle` every sample appears exactly once,
  data and label rows stay paired, and the order comes from one `B.permutation` draw per
  call of `minibatches`. The last batch is short when the sizes do not divide.
- `num_batches(0, b) == 0`, and `minibatches` over zero samples yields nothing.
- `batch_size` that is not an `int >= 1` raises `ValueError`, from `num_batches` at the call
  and from `minibatches` no later than the first `next`. Data and labels of different lengths
  keep raising as they do today.
- `evaluate` returns `valid_batches == num_batches(len(test_data), batch_size)` and one loss
  and one accuracy per batch. `evaluate(..., verbose = True)` prints one line per batch with
  that batch's loss and accuracy (it raises `TypeError` today).

### 4.6 Benchmark

`benchmarks/cnn_batch.py` gains `--floatx {float32,float64}` (default `float32`), sets it
before building the model, seeds with `B.seed`, and writes the float type actually used in the
`dtype` field of its JSON. Other options are unchanged.

## 5. Inputs, outputs and state changes

Deliberate behaviour changes against `a045fdc`:

| Change | Effect on a user |
|---|---|
| float32 default | Results differ from float64 in about the 6th significant digit; parameters and predictions are float32 |
| Backend generator | `np.random.seed` no longer controls initial weights, dropout or shuffling; `B.seed` does. A given seed gives different numbers from before |
| In-place optimizer step | A reference to `p.value` taken before a step sees the new values after it |
| `minibatches` is a generator | `len(minibatches(...))` and indexing no longer work; use `num_batches` or `list(...)` |
| Loss and accuracy are Python floats | None expected |
| `evaluate(verbose = True)` | Works |

New process state: the backend's generator (module level in the numpy backend). `floatx`
already exists.

## 6. Architectural constraints

- All rules of REFAC-003 section 4.4 stay: no numpy import outside the backend, datasets and
  `plot_utils.py`; no in-place write and no `out=` outside the backend; hyperparameters are
  Python floats.
- The numpy backend rules of REFAC-003 stay (dtype preserved, no `np.add.at`, slices only in
  convolution and pooling, C-contiguous results, no thread setting).
- The dropout mask is drawn in the float type asked for; for float32 no float64 array of the
  mask's size is made.
- Code style of `CLAUDE.md` (aligned `=`, spaces around `=` in keyword arguments).

## 7. Affected components and dependencies

| Component | Change |
|---|---|
| `ztlearn/backend/numpy_backend.py`, `__init__.py` | float32 default, generator and `seed`, scalar results, in-place additions, float32 dropout mask |
| `ztlearn/optimizers.py`, `decayers.py` | in-place step; decay object built once |
| `ztlearn/dl/models/trainer.py`, `sequential.py` | batch conversion, generator batches, float results, `evaluate` |
| `ztlearn/dl/layers/recurrent/*`, other layers, `activations.py`, `initializers.py` | objects built once; float type kept |
| `ztlearn/utils/data_utils.py`, `utils/__init__.py`, `sequence_utils.py` | `minibatches`, `num_batches`, draws |
| `ztlearn/ml/**` | conversion to `floatx`; draws |
| `benchmarks/cnn_batch.py`, `examples/**` (only where a script stops working), `docs/source/backend.rst`, `README.rst` | as needed |
| `tests/unit/**`, `tests/test_conv_pool.py` | see section 11 |

Existing tests that cover these: `tests/unit` (230 tests), `tests/test_conv_pool.py` (32),
the REFAC-002 (244) and REFAC-003 (514) acceptance suites.

## 8. Edge cases and failure paths

- Integer inputs to a model (token ids for `Embedding`) are converted to `floatx` by the
  trainer and back to integers by the layer. This is exact for ids below 2**24 in float32.
- `B.seed(0)` is a valid seed and differs from `B.seed(None)`.
- A parameter whose gradient is `None`, or which is frozen: value and state untouched, no
  scratch array needed.
- A parameter that first receives a gradient at a later step starts its own state and count
  then (as in REFAC-002).
- One sample, `batch_size` larger than the data: one short batch.
- `set_floatx('float64')` then a full training run: float64 throughout (the gradient tests
  depend on it).
- Labels given as integers or booleans: converted to `floatx`.

## 9. Error handling requirements

Errors named in section 4 are raised before any state changes. No warning is suppressed; the
benchmark and the acceptance runs must work with `-W error::RuntimeWarning`.

## 10. Acceptance criteria

All tests are in `tests/acceptance/REFAC-004/`. "Each optimizer" means each class in
`OptimizationFunction._optimizers`; "each layer type" means each layer class exported by
`ztlearn.dl.layers`; "each activation / objective / initializer" means each name in the
matching registry. Tests that set `floatx` or seed restore the previous state afterwards.

| ID | Criterion | Level | Test type |
|---|---|---|---|
| AC-01 | In a fresh process `B.floatx() == 'float32'`. `zeros`, `ones`, `empty`, `full`, `eye`, `normal`, `uniform`, `dropout_mask` with no dtype return float32; after `set_floatx('float64')` they return float64; an explicit dtype wins under both settings. | MANDATORY | acceptance |
| AC-02 | For each of `sqrt`, `exp`, `log`, `square`, `abs`, `tanh`, `sign` and Python arguments `2.0` and `2`: `type(result) is float` and the value equals the `math` result within `1e-12`. `B.sqrt(2.0) * a` is float32 for a float32 array `a`. | MANDATORY | acceptance |
| AC-03 | Each activation (forward and backward) and each objective (`backward`) given float32 arrays returns float32 arrays; given float64 arrays, float64. | MANDATORY | acceptance |
| AC-04 | Each initializer returns `floatx()` arrays under both settings. | MANDATORY | acceptance |
| AC-05 | Under float32, each layer type built through `Sequential`: every parameter value is float32; `forward` on a float32 input returns float32; after `backward` every parameter gradient and the returned input gradient are float32. | MANDATORY | acceptance |
| AC-06 | Under float32, a model given float64 inputs and labels (and, separately, integer labels): after 3 `train_on_batch` calls with each optimizer every parameter value is float32; `predict` returns float32; loss and accuracy are `float` and finite; the caller's arrays are bit-for-bit unchanged and keep their dtype. Holds for an MLP with dropout and batch normalisation, a CNN, and an RNN, GRU and LSTM model. | MANDATORY | acceptance |
| AC-07 | After `set_floatx('float64')`, the same models have float64 parameters and predictions. | MANDATORY | acceptance |
| AC-08 | Under float32 with float64 data, `LinearRegression`, `PolynomialRegression`, `ElasticNetRegression` (whatever names `ztlearn.ml.regression` exports), `LogisticRegression` and `Perceptron`: `fit` then `predict` returns a finite float32 array. | MANDATORY | acceptance |
| AC-09 | After `B.seed(n)`, a fixed sequence of `normal`, `uniform`, `dropout_mask`, `permutation`, `randint` calls gives identical values on a second run after `B.seed(n)`, in the same process and in a second process; a different seed gives different values. | MANDATORY | acceptance |
| AC-10 | Calling `np.random.seed(...)` between two backend draws does not change the backend's sequence. `np.random.get_state()` is identical before and after: building each model of AC-06, a `fit` with shuffling and dropout, `shuffle_data`, `train_test_split`, `KMeans.fit`, and `gen_mult_sequence_xtyt`. | MANDATORY | acceptance |
| AC-11 | `B.seed` argument checks of section 4.2; `'seed' in B.__all__`; `B.seed(None)` works. | MANDATORY | acceptance |
| AC-12 | Two fresh processes that draw `B.normal(size = 8)` without seeding print different values. | MANDATORY | acceptance |
| AC-13 | `B.seed(s)`, build a model, `fit` for 3 epochs with shuffling: the list of training losses is identical (`==`) on a second run in the same process and in a second process, and differs for another seed. Holds for the MLP with dropout, the CNN and the LSTM model of AC-06. | MANDATORY | acceptance |
| AC-14 | Syntax-tree scan of every `.py` under `ztlearn/`: no call matching the forbidden list of section 4.2. | MANDATORY | acceptance |
| AC-15 | `shuffle_data(x, y, random_seed = s)` returns `x[i], y[i]` with `i = np.random.RandomState(s).permutation(len(x))`; `train_test_split(..., random_seed = s)` splits that order; neither depends on `B.seed`. With `random_seed = None`, `shuffle_data`, `train_test_split` and `KMeans(random_state = None).fit` give identical results after the same `B.seed`. `KMeans(random_state = s)` gives the same labels whatever `B.seed` was. | MANDATORY | acceptance |
| AC-16 | Under float32, 3 steps of each optimizer on a float32 parameter give a float32 value within relative `1e-4` of the same 3 steps run in float64 on the same numbers. | MANDATORY | acceptance |
| AC-17 | For each optimizer, a model-free parameter of 2,000,000 float32 elements (8 MB) with a gradient: during the 3rd and during the 4th `step`, the peak of `tracemalloc` rises by less than 1 MB above its level at the start of that step. | MANDATORY | acceptance |
| AC-18 | For each optimizer: `step` leaves the gradient array bit-for-bit unchanged; and a run in which, after each step, the old gradient array is overwritten in place with other numbers before a new gradient array is assigned, gives the same values after 3 steps as a run without the overwriting. | MANDATORY | acceptance |
| AC-19 | For each optimizer, after 2 good steps: a `step` with two parameters of the same name, and a `step` with a gradient of the wrong shape, raise `ValueError` and leave every value equal to a copy taken before the call. | MANDATORY | acceptance |
| AC-20 | With the constructors of the five classes of section 4.4 counted: for the MLP (with batch normalisation, dropout, and a regularized layer if `Dense` accepts a regularizer), the CNN, and the RNN, GRU and LSTM models, compiled with an optimizer whose decay is on, after one warm batch the calls `train_on_batch` ×3 with `epoch_num` 1, 2, 3, `test_on_batch` and `predict` construct none. | MANDATORY | acceptance |
| AC-21 | For `LinearRegression`, `LogisticRegression` and `Perceptron`, the number of constructions of those five classes during `fit` is the same for 5 epochs and for 50. | MANDATORY | acceptance |
| AC-22 | `minibatches` contract of section 4.5: generator; order without shuffle; pairing and exactly-once with shuffle; short last batch; batch count equals `num_batches`; zero samples; `ValueError` for `batch_size` of `0`, `-1`, `2.5`. `num_batches` values for (10, 3), (9, 3), (1, 5), (0, 4). `num_batches` is importable from `ztlearn.utils` and is in its `__all__`. | MANDATORY | acceptance |
| AC-23 | Data of shape (50,000, 200) float32 (40 MB) with labels: iterating `minibatches(..., 100, True)` to the end while keeping no batch raises the `tracemalloc` peak by less than 4 MB above its level before the call. | MANDATORY | acceptance |
| AC-24 | `evaluate` on 10 samples with `batch_size = 4` returns `valid_batches == 3`, 3 losses and 3 accuracies; with `verbose = True` it does not raise and prints 3 lines. `fit` with a batch size that does not divide the data trains on every sample (checked by the number of `train_on_batch` calls and their batch sizes). | MANDATORY | acceptance |
| AC-25 | `benchmarks/cnn_batch.py --size 8 --repeats 2 --warmup 1 --json <path>` exits 0 under `-W error::RuntimeWarning` and writes `dtype` `float32`; with `--floatx float64`, `float64`; `--floatx float16` exits 2. The script contains no `np.random.seed`. | MANDATORY | acceptance |
| AC-26 | The carried suites pass: `tests/acceptance/REFAC-004/carried_refac002/` and `carried_refac003/` (section 11). | MANDATORY | acceptance |
| AC-27 | `examples/digits/digits_cnn.py`, run from its directory with `MPLBACKEND=Agg`, exits 0 and its printed `Model Accuracy` is at least 97.00%. Marked `slow`. | MANDATORY | acceptance |
| AC-28 | `tests/test_conv_pool.py` passes. `ztlearn.__version__` is `2.0.0`. | MANDATORY | acceptance |
| AC-29 | `docs/source/backend.rst` contains `seed`, `float32`, `set_floatx`, and the name of every function in the in-place-or-return group of `B.__all__`; it no longer says the default is `float64`. | MANDATORY | acceptance |
| V-01 | The carried suites differ from the originals only by the substitutions of section 11, and `CARRIED.md` lists every test dropped or changed with its reason. | MANDATORY | verifier reading |
| V-02 | The dropout mask for float32 is drawn without a float64 array of the mask's size. | MANDATORY | verifier reading |
| V-03 | No concrete activation, objective, regularizer, initializer or decay class is constructed on each batch by a route that AC-20 does not count (for example `Sigmoid({})` inside another activation's method). | MANDATORY | verifier reading |
| V-04 | Changes to existing files under `tests/unit/` and to `tests/test_conv_pool.py` are limited to the substitutions of section 11; no expected value is changed for any other reason. | MANDATORY | verifier reading |
| V-05 | The speed measurement of section 3 was made and is reported with its evidence file. | MANDATORY | orchestrator measurement |

## 11. Testing strategy

- **Acceptance**: as in section 10. Memory criteria use `tracemalloc`, which numpy reports its
  array allocations to. Subprocess tests are marked `slow`; nothing deselects `slow`.
- **Unit**: implementers add unit tests for each new backend function and each optimizer's
  in-place rule against hand-computed values in float64.
- **Regression**: the unit suite.
- **Not tested automatically**: V-01 to V-05; the long examples (not executed, as before).

### Earlier suites

The REFAC-002 and REFAC-003 acceptance suites cannot pass after this task: they seed with
`np.random.seed`, assert that `floatx()` is `'float64'`, compare with numbers recorded in
float64 from numpy's global stream, and use float64 tolerances. They are **retired as locked
suites by this task**, with the human's approval given by locking this spec, and their content
is carried into this task's suite so the coverage is not lost.

The acceptance-test author copies them to `tests/acceptance/REFAC-004/carried_refac002/` and
`carried_refac003/` and may make only these substitutions (S10 to S12 were added after the author reported three
tests that S1 to S9 did not cover):

| # | Substitution | Reason |
|---|---|---|
| S1 | `np.random.seed(n)` meant to control a library draw becomes `B.seed(n)`. Test inputs drawn with numpy stay as they are. | FR-04 |
| S2 | A fixture sets `B.set_floatx('float64')` for every carried test and restores the setting. Tolerances stay. | Those tolerances were written for float64; float32 is covered by AC-01 to AC-08, AC-16 |
| S3 | Drop assertions that the default `floatx()` is `'float64'`. | Replaced by AC-01 |
| S4 | Drop tests whose expected values come from numpy's global stream or from the `cd5a1c6` recordings (REFAC-003 AC-08 comparisons with `np.random`, AC-17 recorded numbers, the recording script and data file). | The stream changes by design; replaced by AC-09, AC-13 |
| S5 | Where a test keeps a reference to a parameter value across `step` and expects the old numbers, take `B.copy` first. Drop assertions that `step` returns a new array object. | Section 4.3 |
| S6 | Drop REFAC-003's tests that run the REFAC-002 suite or other earlier suites. | Those suites are retired |
| S7 | Where a test uses `len(...)` or indexing on the result of `minibatches`, wrap it in `list(...)`. | Section 4.5 |
| S8 | In REFAC-003's read-only run, the backend's in-place-or-return functions may write into their first argument. | Section 4.3 |
| S9 | Import paths and helper module names changed for the new directory. | Mechanical |
| S10 | Drop REFAC-003's `test_ac08_no_seed_function_yet`, which asserts the backend has no `seed`. | Contradicts FR-04; replaced by AC-11 |
| S11 | REFAC-003's `test_ac21_float32_dense_model_stays_float32` runs with `floatx` set to `'float32'` instead of the S2 fixture's float64. | Under S2 it would mix float types, which section 4.1 leaves unspecified |
| S12 | Drop the assertions that the benchmark's JSON `dtype` is `'float64'` (REFAC-002 AC-29, REFAC-003 AC-23). | Replaced by AC-25 |

The author records every dropped or changed test in `tests/acceptance/REFAC-004/CARRIED.md`
with the substitution number. A carried test that cannot be made valid by S1 to S12 is reported
to the orchestrator and decided by the human; it is not changed or dropped silently.

After the lock, the human deletes `tests/acceptance/REFAC-002/`, `tests/acceptance/REFAC-003/`
and their `.lock` files (and the already obsolete REFAC-001 ones), or leaves them and accepts
that `scripts/verify-all.sh` fails on them. Agents do not delete them.

The same substitutions S1, S2, S5 and S7 justify the implementers' changes to existing
`tests/unit/` files (and to `tests/test_conv_pool.py` if it needs S2). `tests/verification/`
files of earlier tasks are left as they are and are not run for this task.

## 12. Security and privacy

N/A: a numerical library change with no authentication, personal data, network or file-format
change. The random generator is for simulation, not for security.

## 13. Risk assessment *(high risk only)*

Not high risk.

## 14. Rollback / recovery plan *(high risk only)*

Not high risk. The work is one commit on its own branch above `a045fdc`.

## 15. Assumptions and open questions

- Assumption (source spec open decision 2, taken as written): float32 is the default.
- Assumption: the earlier acceptance suites are retired and carried as described in
  section 11. **This needs the human's explicit agreement at Gate A.**
- Assumption: explicit seed arguments keep their 2.0.0 values (FR-05), so the train and test
  splits of the examples, which pass `random_seed`, do not change.
- Assumption: batched recurrent maths is not part of this phase. The source spec's migration
  line for phase 4 does not name it and gives no measurement for it. It stays unassigned on
  the roadmap until the human places it.
- Assumption: the "allocates nothing after the first step" rule applies to every optimizer,
  measured from the 3rd step so that state and scratch arrays made on the first two steps do
  not count.
- Assumption: the example scripts keep drawing their own noise with `np.random` where they do
  today (the GAN scripts); they are user code, not library code. They are changed only if they
  stop running.
- Assumption: the version stays 2.0.0, as in REFAC-003.
- Assumption: `evaluate(verbose = True)` raising `TypeError` is fixed here because the
  function is rewritten for the generator; a regression test is part of AC-24.
- Known and left alone: `eucledian_norm` and `ConvToeplitzMat` defects listed in the
  REFAC-003 completion report.
- Interpretations made by the acceptance tests (recorded before Gate A):
  - `B.__all__` means `ztlearn.backend.numpy_backend.__all__`; the package itself is checked
    with `hasattr`.
  - The in-place-or-return group is the names listed under the `# in-place-or-return` comment
    in that `__all__`, up to the next blank line. The implementer keeps that comment and the
    blank line.
  - AC-03 feeds float32 and float64 inputs under both `floatx` settings.
  - AC-16 uses relative `1e-4` plus absolute `1e-6`, and also checks that a step keeps a
    value's dtype when it differs from `floatx`.
  - AC-17 measures each step from a peak reset just before it.
  - AC-20's warm batch uses `epoch_num = 0`. `Dense` takes no regularizer, so that part is
    skipped by a signature check that turns it on if one is added.
  - AC-22: lengths that differ raise `AssertionError` as today; the shuffle draw may happen at
    the first `next`; `num_batches` rejects strings and `None` with `ValueError`.
  - AC-24 counts printed lines that contain "loss" and the 4-decimal loss and accuracy of
    each batch.
  - AC-25 checks "seeds with `B.seed`" by a text match on `B.seed(` or `backend.seed(`.
  - AC-26 has no test that starts pytest: the carried directories are collected with the
    rest of `tests/acceptance/REFAC-004/`, and a guard test checks they and `CARRIED.md` exist.
  - AC-29's "no longer says the default is float64" is a set of text patterns.
  - AC-06 also covers boolean labels, `evaluate` and `predict`; AC-07 uses `sgd` and `adam`.
  - AC-05 checks `ConvToeplitzMat` forward only (it has no backward pass).
  - REFAC-002's test that the library does not reseed numpy's global generator keeps its
    `np.random.seed` (S1 does not apply: it controls no library draw).
- Proof assumption: none. No criterion is `formal` or `eval`.

## 16. Approvals

| Gate | By | Date | Notes |
|---|---|---|---|
| A: spec + acceptance tests locked | | | via `scripts/lock-acceptance.sh`; includes agreement to retire the REFAC-002 and REFAC-003 suites as in section 11 |
| B: human acceptance (if required) | | | Not required (medium risk) |

## 17. Traceability (filled during delivery)

| Req | AC | Implementation files | Tests | Evidence log | Verdict |
|---|---|---|---|---|---|
| FR-01 | AC-01, AC-04, AC-05 | | | | |
| FR-02 | AC-06, AC-07, AC-08 | | | | |
| FR-03 | AC-02, AC-03, AC-16 | | | | |
| FR-04 | AC-09 to AC-14 | | | | |
| FR-05 | AC-15 | | | | |
| FR-06 | AC-16 to AC-19 | | | | |
| FR-07 | AC-20, AC-21, V-03 | | | | |
| FR-08 | AC-22 to AC-24 | | | | |
| FR-09 | AC-25, V-05 | | | | |
| FR-10 | AC-26, AC-27, AC-28, V-01, V-04 | | | | |
| FR-11 | AC-29 | | | | |
