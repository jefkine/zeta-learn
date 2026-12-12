# REFAC-002: Backend refactor phase 2: parameters, one optimizer step, defect fixes

| Field | Value |
|---|---|
| Task ID | REFAC-002 |
| Risk class | medium |
| Created | 2026-12-12 |
| Status | DRAFT |
| Source | `../notes/backend-refactor-spec.md` (Dec 12, 2026), "Parameters, layers and optimizers", "Model, trainer and data", migration phase 2 |
| Builds on | REFAC-001 (commit `7707026`, branch `refac-001-safety-net`) |
| Roadmap | `docs/architecture/backend-refactor-roadmap.md` |

## 1. Problem statement

Every layer computes gradients, updates its own weights and returns the input gradient, all in
`pass_backward`. Optimizer state is thrown away after each update, weights are loose
attributes with different names per layer, and the REFAC-001 safety net pins 46 failing tests:
14 from the eight known bugs and 32 from defects outside that list
(`tests/unit/KNOWN_FAILURES.md`).

Phase 2 separates the three jobs. Weights become `Parameter` objects, `backward` only computes
gradients, and one `optimizer.step` runs per batch with state kept per parameter. In the same
task every defect pinned by the safety net is fixed, as decided by the human on 2026-12-12
("fix the unlisted defects in phase 2 too"). The array maths stays direct numpy; the backend
module is phase 3.

## 2. Functional requirements

| ID | Requirement |
|---|---|
| FR-01 | `Parameter` holds a value, a gradient, a name and a trainable flag. |
| FR-02 | Every layer follows one contract: `build`, `forward`, `backward`, `parameters`, with `output_shape`, `trainable` and `name` implemented once in the base class. The old method names are removed. |
| FR-03 | `backward` sets parameter gradients and returns the input gradient. It never changes a parameter value and never calls an optimizer. |
| FR-04 | `Optimizer.step(parameters, epoch_num)` updates every trainable parameter that has a gradient, with state and step count kept per parameter name inside the optimizer. |
| FR-05 | `Sequential` keeps its public methods; `compile` builds the objective and the optimizer once; the training step is forward, backward, one optimizer step. |
| FR-06 | Gradients follow the mean convention: `objective.backward` is the gradient of the scalar mean loss that `objective.forward` returns, and no optimizer divides by a batch size. |
| FR-07 | The eight known bugs of the source spec are fixed. |
| FR-08 | The defects recorded as `UNLISTED` in `tests/unit/KNOWN_FAILURES.md` are fixed. |
| FR-09 | `Regression`, its subclasses, `Perceptron` and `GbOptimization` use `Parameter` and `optimizer.step`; their `fit`, `predict` and `run` interfaces are unchanged. |
| FR-10 | Examples, README, Sphinx docs and `CLAUDE.md` guidance text match the new contract; the version is 2.0.0. |
| FR-11 | The unit suite of REFAC-001 passes with no expected-failure marker left. |

## 3. Non-functional requirements

- **Speed.** `benchmarks/cnn_batch.py` is recorded before and after on the same machine in the
  same session. No timing is asserted by a test. A median more than 15% slower than the
  "before" run at either size is reported to the human as a finding.
- **Compatibility.** This is a breaking release (2.0.0). The names removed are listed in
  section 4.9. Everything the scripts in `examples/` use keeps working, after the edits to
  those scripts that this task makes.
- **Dependencies.** No new dependency. The library does not import `sklearn`.
- **Numerics.** float64 arrays throughout, as today. float32 is phase 4.

## 4. Public interface

### 4.1 `Parameter` (`ztlearn/parameter.py`, re-exported from `ztlearn.dl.layers`)

```python
class Parameter:
    def __init__(self, value, name, trainable = True):
        self.value     = value      # numpy array
        self.grad      = None       # set by Layer.backward; same shape as value
        self.name      = name       # str, e.g. 'dense_2/weights'
        self.trainable = trainable  # bool
```

### 4.2 `Layer` (`ztlearn/dl/layers/base.py`)

```python
class Layer:
    name                # str, settable. Default: the class name in lower case ('dense', 'conv2d').
    input_shape         # per-sample shape (tuple), or None before build. Never changed by forward.
    output_shape        # per-sample shape (tuple). Valid after build.
    trainable           # bool, default True. Setting it sets .trainable on each of the layer's parameters.
    weight_initializer  # initializer name (str). Settable. Used by build.
    layer_activation    # activation name passed to the constructor, or None.
    layer_name          # display name used by summary(), unchanged from today.

    def build(self, input_shape = None): ...
    def forward(self, inputs, training = False): ...
    def backward(self, grad): ...
    def parameters(self): ...
```

- Constructors keep their current arguments and defaults.
- `build(input_shape)` stores the per-sample input shape and creates the layer's parameters.
  With `input_shape = None` it uses the shape given to the constructor. If neither exists it
  raises `ValueError`. Parameter names are `'<layer.name>/<short name>'`, read from
  `layer.name` at build time.
- `forward(inputs, training)` takes a batch `(N,) + input_shape` and returns a batch
  `(N,) + output_shape`.
- `backward(grad)` takes the gradient of a scalar with respect to the last `forward` output
  and returns its gradient with respect to the last `forward` input. For each parameter of a
  trainable layer it sets `p.grad`, the gradient of the same scalar with respect to `p.value`,
  with the shape of `p.value`. A frozen layer still returns the input gradient and may leave
  `p.grad` as it was.
- `backward` leaves every `p.value` bit-identical.
- `parameters()` returns the layer's `Parameter` objects in the order of the table below; an
  empty list for layers without parameters. The same objects are returned on every call.
- Each parameter is also reachable as the attribute of its short name, and that attribute is
  the `Parameter` (for example `dense.weights.value`).

| Layer | Short names, in order |
|---|---|
| `Dense`, `Conv2D`, `ConvLoop2D` | `weights`, `bias` |
| `Embedding` | `weights` |
| `BatchNormalization`, `LayerNormalization1D` | `gamma`, `beta` |
| `RNN` | `W_input`, `W_output`, `W_recur`, `b_input`, `b_output` |
| `GRU` | `W_update`, `W_reset`, `W_cell`, `W_final`, `b_update`, `b_reset`, `b_cell`, `b_final` |
| `LSTM` | `W_input`, `W_forget`, `W_output`, `W_cell`, `W_final`, `b_input`, `b_forget`, `b_output`, `b_cell`, `b_final` |
| `Activation`, `Dropout`, `Flatten`, `Reshape`, `UpSampling2D`, `MaxPooling2D`, `AveragePool2D` | none |

`GRU` loses `W_states` and `b_states`: it allocates them today and never uses them.
`ConvToeplitzMat` keeps its forward pass under the new names; its `backward` raises
`NotImplementedError`. The value returned by `Embedding.backward` is unspecified (its input is
integer indices) and nothing uses it.

### 4.3 Layer behaviour fixed in this task

| Layer | Required behaviour |
|---|---|
| `Dropout` | With `training = False`, `forward` returns its input unchanged. With `training = True` and `0 < drop < 1` it multiplies by a mask of zeros and `1 / (1 - drop)`; `backward` multiplies by the same mask. |
| `UpSampling2D` | `backward` returns, for each input element, the sum of the upstream gradient over that element's `h_scale × w_scale` block. |
| `Conv2D` | `input_shape` and `output_shape` are the same before and after any `forward`. |
| `ConvLoop2D` | For equal weights, bias, strides and padding, `forward` output and all `backward` results equal those of `Conv2D` within `1e-10`. |
| `BatchNormalization` | Built on a `(C, H, W)` input: `gamma` and `beta` have shape `(C,)`, so it has `2 * C` parameters, and statistics are taken per channel over the batch and both spatial axes. Built on `(D,)`: shape `(D,)`, statistics over the batch axis. The running mean and variance stay plain attributes and are not in `parameters()`. Inference uses the running statistics. |
| `LayerNormalization1D` | Input gradient matches finite differences. |
| `Embedding` | `weights.grad` has shape `(input_dim, output_dim)` and matches finite differences; a row used several times in a batch receives the sum of its gradients. |
| `RNN`, `GRU`, `LSTM` | The hidden state reaches the next time step: changing only the input at time step 0 changes the output at the last time step. Input and parameter gradients match finite differences. For `RNN` this holds when the sequence length is at most `bptt_truncate`; for longer sequences the gradient is truncated by design. |
| All parametric layers | No dead parameter: for generic inputs every parameter has a gradient that is not identically zero. |

### 4.4 Activations (`ztlearn/activations.py`)

```python
act = ActivationFunction(name, activation_dict = {})   # registry _functions unchanged
act.forward(input_signal)            # activation values
act.backward(input_signal, grad)     # gradient with respect to input_signal, given the
                                     # gradient grad with respect to the activation values
```

- `backward` replaces the old `backward(input_signal, epoch_num, batch_num, batch_size)`,
  which returned an elementwise derivative for the caller to multiply.
- For elementwise activations `backward` is `grad * f'(input_signal)`. For `softmax` it applies
  the full Jacobian along the last axis: `s * (grad - sum(grad * s, axis = -1, keepdims = True))`.
- `linear` and `identity`: `f'` is 1 everywhere. `softplus`: `f'` is the logistic sigmoid and
  no longer raises.
- The `Activation` layer and the recurrent layers use `backward`; nothing multiplies by a
  softmax "derivative" elementwise.

### 4.5 Objectives (`ztlearn/objectives.py`)

```python
obj = ObjectiveFunction(name)        # registry _functions unchanged
obj.forward(predictions, targets)    # scalar: the mean loss over the batch
obj.backward(predictions, targets)   # array shaped like predictions: d forward / d predictions
obj.accuracy(predictions, targets)   # unchanged
```

- For every objective, `backward` equals the finite-difference gradient of `forward` within
  `1e-5` (float64, inputs away from clipping bounds and kinks).
- Loss definitions, for predictions `p` and targets `t` of shape `(N, K)`:

| Objective | `forward` |
|---|---|
| `CategoricalCrossEntropy` | `mean over n of ( - sum over k of t * log(p) )`, `p` clipped to `[1e-15, 1 - 1e-15]` |
| `BinaryCrossEntropy` | `mean over n of ( sum over k of -( t * log(p) + (1 - t) * log(1 - p) ) )`, same clipping |
| `HingeLoss` | `mean over n of ( sum over j != y of max(0, p[n, j] - p[n, y] + 1) )`, `y` the index of the target class of sample `n` |
| `MeanSquaredError`, `HellingerDistance`, `KLDivergence`, `HuberLoss` | The per-element expression each class computes today, reduced as `mean over n of (sum over k)`. If today's reduction differs, the reduction changes and the per-element expression does not. |

- Consequence: `CategoricalCrossEntropy.backward` is `-t / (N * p)`, no longer
  `predictions - targets`. A softmax output layer followed by this loss yields
  `(p - t) / N` at the logits through the softmax Jacobian.

### 4.6 Optimizers (`ztlearn/optimizers.py`)

```python
class Optimizer:
    def step(self, parameters, epoch_num = 0): ...
    def get_learning_rate(self, current_epoch): ...   # unchanged rules; returns a Python float

OptimizationFunction._optimizers                 # registry dict, unchanged keys
OptimizationFunction.resolve(spec)               # -> Optimizer instance
register_opt(**kwargs)                           # unchanged
```

- `step` visits `parameters` in order. A parameter is updated when `p.trainable` is true and
  `p.grad` is not `None`; otherwise it is skipped and its state and step count do not change.
  `step` does not modify `p.grad`. It may update `p.value` in place or rebind it; callers read
  `p.value` afterwards.
- State and the step count `t` are kept inside the optimizer per `Parameter.name`. `t` is 1 on
  a parameter's first update.
- `step` raises `ValueError` when two parameters in the list share a name, or when a
  `p.grad` shape differs from the `p.value` shape. Nothing is updated in that call.
- `resolve(spec)`: an `Optimizer` instance is returned as it is (no copy); a registry name
  gives a new instance with defaults; a `register_opt` dict gives a new instance with those
  settings; `{}` or `None` gives a default `SGD`; anything else raises the same exception types
  as today for an unknown name.
- The `update(weights, grads, epoch_num, batch_num, batch_size)` methods and calling
  `OptimizationFunction(spec)` as a wrapper are removed.
- `SGDMomentum(momentum = m).momentum == m` and the same for `NesterovAcceleratedGradient`.
  Defaults stay 0.1 and 0.9.
- Update rules, with `g = p.grad`, `w = p.value`, `lr = get_learning_rate(epoch_num)`, all state
  starting at zero:

| Name | Rule |
|---|---|
| `sgd` | `w = w - lr * g` |
| `sgd_momentum` | `v = mu * v - lr * g` ; `w = w + v` |
| `nestrov` | `v_prev = v` ; `v = mu * v - lr * g` ; `w = w - mu * v_prev + (1 + mu) * v` |
| `adam` | `m = b1 * m + (1 - b1) * g` ; `v = b2 * v + (1 - b2) * g²` ; `w = w - lr * (m / (1 - b1^t)) / (sqrt(v / (1 - b2^t)) + eps)` |
| `adamax` | `m = b1 * m + (1 - b1) * g` ; `u = max(b2 * u, abs(g))` ; `w = w - (lr / (1 - b1^t)) * m / (u + eps)` |
| `adagrad` | `c = c + g²` ; `w = w - lr * g / (sqrt(c) + eps)` |
| `rmsprop` | `c = rho * c + (1 - rho) * g²` ; `w = w - lr * g / (sqrt(c) + eps)` |
| `adadelta` | `c = rho * c + (1 - rho) * g²` ; `d_w = sqrt(d + eps) / sqrt(c + eps) * g` ; `w = w - lr * d_w` ; `d = rho * d + (1 - rho) * d_w²` |

### 4.7 `Sequential` and `Trainer` (`ztlearn/dl/models/`)

```python
Sequential(init_method = 'he_normal', model_name = 'ztlearn_model', layer_prefix = '')
model.add(layer)
model.compile(loss = 'categorical_crossentropy', optimizer = {})
model.summary(model_name = 'ztlearn_model')
model.parameters()
model.forward(inputs, training = False)       # foward_pass(inputs, train_mode = False) stays as an alias
model.backward(grad)                          # runs every layer's backward in reverse; returns the input gradient
model.trainable                               # setter sets the flag on every layer and every parameter
model.objective, model.optimizer              # set by compile
model.fit(...), model.evaluate(...), model.predict(...), model.train_on_batch(...), model.test_on_batch(...)
```

- `fit`, `evaluate`, `predict`, `train_on_batch` and `test_on_batch` keep their current
  signatures. `train_on_batch` still accepts `batch_num` and `batch_size` and ignores them.
- `add(layer)` sets `layer.name` to `layer_prefix + '<class name in lower case>_<k>'`, where
  `k` counts from 1 the layers of that class in the model, the automatically appended
  `Activation` layers included. It sets `weight_initializer`, calls `build` with the previous
  layer's `output_shape` (or the layer's own `input_shape` for the first layer), and appends
  an `Activation` layer when the layer has an activation name.
- `parameters()` returns every layer's parameters in layer order. `summary` prints each
  layer's parameter count and the total from the parameter values' sizes, trainable or not.
- `compile` builds the objective once (`model.objective`) and resolves the optimizer once
  (`model.optimizer`). It raises `ValueError` naming the duplicates if two parameters of the
  model share a name, and `ValueError` if an `Optimizer` *instance* is passed that is already
  the optimizer of another model. A name or a `register_opt` dict always gives the model its
  own new instance, so one dict may be passed to several models.
- `train_on_batch` runs: forward with `training = True`; loss and accuracy from
  `model.objective`; `model.backward(model.objective.backward(...))`;
  `model.optimizer.step(model.parameters(), epoch_num)`; then sets `p.grad = None` on every
  parameter of the model. It returns `(loss, acc)` as today. Called before `compile` it raises
  `RuntimeError`.
- The objective is created once per model, not on each call.
- A model whose layers were collected with `model.layers.extend(other.layers)` (the GAN and
  autoencoder examples) works: `compile`, `parameters()`, `trainable`, `train_on_batch`.
  Sub-models are given different `layer_prefix` values so names stay unique.

### 4.8 Initializers, classical estimators, toolkit

- No code under `ztlearn/` calls `np.random.seed`. Initializers draw from numpy's global
  generator, so `np.random.seed(n)` by the user makes weight initialisation repeatable.
  `InitializeWeights.initialize_weights(shape)` loses its `random_seed` argument.
- `Regression` (and `LinearRegression`, `LogisticRegression`, `PolynomialRegression`,
  `ElasticNetRegression`), `Perceptron` and `GbOptimization` hold their weights in `Parameter`
  objects, compute a gradient, and call `optimizer.step`. Constructor, `fit`, `predict` and
  `run` signatures and return values are unchanged. Each estimator creates its optimizer once.
- `examples/optimizations/opt_viz.py`, which fails today with a `TypeError` in
  `GbOptimization.run`, runs to completion.

### 4.9 Removed names (version 2.0.0)

`Layer.prep_layer`, `Layer.pass_forward`, `Layer.pass_backward`, `Layer.layer_parameters`,
`Layer.weight_optimizer`, `Sequential.backward_pass`, `Sequential.append_layer`,
`Optimizer.update` on every optimizer, the `OptimizationFunction(spec)` wrapper,
`ActivationFunction.backward` with the old arguments, the `random_seed` argument of the
initializers. `ztlearn/__version__.py` becomes `VERSION = (2, 0, 0)`.

### 4.10 Unit suite and other tests

- `tests/unit/layer_adapter.py` is rewritten for the new contract. Parameter gradients are
  read from `p.grad`. The test IDs required by REFAC-001 section 4.3 stay, except
  `GRU-W_states` and `GRU-b_states`, which go with the arrays.
- Every `xfail` marker in `tests/unit/` is removed. No test is deleted, skipped or loosened to
  do so. `tests/unit/KNOWN_FAILURES.md` is deleted once it would be empty.
- `test_three_steps` goes through `Optimizer.step` on one optimizer instance. Its hand-derived
  expected literals do not change. For `adamax`, `adagrad`, `rmsprop` and `adadelta`, whose old
  `update` divided the gradient by a batch size of 2, the test now passes the already halved
  gradient, with a comment saying so.
- `test_objective_gradients.py` changes its stated convention to section 4.5 (`backward`
  equals the gradient of `forward`, no factor of the batch size, no softmax composition for
  `CategoricalCrossEntropy`).
- New unit tests: "backward leaves every parameter value unchanged" for every parametric
  layer; `ConvLoop2D` against `Conv2D`; no dead parameters.
- `tests/test_conv_pool.py` is updated to the new method names only. Its expected values and
  its 32 tests stay.
- `benchmarks/cnn_batch.py` keeps its command line and JSON format, and reads weights through
  `model.parameters()` for its finite-weights check.

## 5. Inputs, outputs and state changes

| Input | Expected output / state change |
|---|---|
| `Dense(3, input_shape = (4,))` then `build()` | `parameters()` is `[weights, bias]`, names `dense/weights`, `dense/bias`, value shapes `(4, 3)` and `(1, 3)`, `grad` is `None`. |
| `layer.backward(grad)` after `forward` | Returns the input gradient; sets each `p.grad`; every `p.value` unchanged. |
| Three `adam.step` calls on one parameter, `lr = 0.1`, `g = 0.5` each time, `w = 1.0` | `w` is `0.9`, `0.8`, `0.7` within `1e-6` (bias-corrected `m / sqrt(v)` is 1 at every step). |
| `step` with a frozen parameter and a trainable one | Only the trainable value changes. |
| `model.compile(optimizer = adam_instance)` on a second model | `ValueError`. |
| `model.train_on_batch(x, y)` | One update of every trainable parameter with a gradient; afterwards every `p.grad` is `None`. |
| `Dropout(0.5).forward(x, training = False)` | `x`. |
| `python benchmarks/cnn_batch.py --size 8 --repeats 2 --json out.json` | Exit 0, JSON as in REFAC-001 section 4.6. |

## 6. Architectural constraints

- No file under `ztlearn/dl/layers/` imports `ztlearn.optimizers` or calls an optimizer.
- Array maths stays numpy in this phase. No `ztlearn/backend/` yet.
- The registries and their keys are unchanged; components are still referred to by name.
- Hand-written backward passes stay; no automatic differentiation.
- Docstrings with paper references are kept. Code style follows `CLAUDE.md` (column-aligned
  `=`, spaces around `=` in keyword arguments), and the numpy 2, pandas 3 and matplotlib 3.9
  rules there.
- `ztlearn/dl/layers/__init__.py` and the other package `__init__.py` files re-export the
  public classes, `Parameter` included.
- Bug-fix protocol: the failing run that reproduces each defect already exists as REFAC-001
  evidence (`.work/REFAC-001/evidence/20261212T081439Z-verifier-unit.log`, 46 xfailed, and the
  verifier's `--runxfail` run). The tests in `tests/unit/` are the regression tests; they are
  not copied into `tests/regression/`.
- Example learning rates may be retuned where the mean convention or stateful optimizers
  require it. Each change is listed in the implementation report with the reason.

## 7. Affected components and dependencies

| Component | Change | Risk of side effects |
|---|---|---|
| `ztlearn/parameter.py` (new), `dl/layers/base.py` | `Parameter`, new `Layer` base | Everything depends on it |
| `dl/layers/core.py`, `convolutional.py`, `pooling.py`, `normalization.py`, `embedding.py`, `recurrent/*.py` | New contract, defect fixes | High: all maths is touched; covered by the gradient tests |
| `dl/models/sequential.py`, `trainer.py` | Naming, `parameters`, compile-once, training step | Medium: every example goes through it |
| `optimizers.py` | `step`, per-parameter state, fixed rules, `resolve` | High: training dynamics change for every stateful optimizer |
| `activations.py`, `objectives.py` | `backward` signature, corrected derivatives, mean convention | High: loss values and gradient scale change |
| `initializers.py` | No reseeding | Low |
| `ml/regression/*.py`, `ml/classification/perceptron.py`, `toolkit/optviz.py` | `Parameter` and `step` | Medium: gradient scale changes with the convention |
| `examples/**` | New names, one optimizer per model, layer prefixes, retuned learning rates | Medium |
| `README.rst`, `docs/source`, `docs/writeups`, `examples/plots/results/cnn/digits_model_summary.txt` | New contract, new parameter counts | Low |
| `CLAUDE.md` | Layer contract and optimizer text are out of date after this task | Agents may not edit it; the orchestrator proposes the text and the human applies it |
| `tests/unit/**`, `tests/test_conv_pool.py`, `benchmarks/cnn_batch.py` | Section 4.10 | Test edits follow section 4.10 only |
| `tests/acceptance/REFAC-001/`, `docs/specifications/REFAC-001.lock` | Obsolete after this task, see section 15 | Human retires them |

## 8. Edge cases and failure paths

- Invalid input: `build` with no shape raises `ValueError`. `step` with duplicate names or a
  gradient of the wrong shape raises `ValueError` and updates nothing. `resolve` with an
  unknown name raises as today. `train_on_batch` before `compile` raises `RuntimeError`.
- Missing data: a parameter whose `grad` is `None` is skipped by `step`. A model with no
  parameters trains without error (`step` on an empty list is a no-op).
- Permissions: not applicable.
- Dependency failure / timeout: not applicable; no network in library code touched here.
- Duplicates / concurrency: duplicate parameter names are rejected at `compile` and at `step`.
  The same optimizer instance in two models is rejected at `compile`. Compiling one model
  twice with the same instance is allowed and keeps its state.
- Freezing: `model.trainable = False` then `True` restores training; optimizer state for the
  frozen period is untouched. A parameter shared by two models (GAN) has separate state in
  each model's optimizer.
- Sequences longer than `bptt_truncate` in `RNN`: gradient truncated by design, not an error.

## 9. Error handling requirements

Errors are raised to the caller with a message that names the layer or parameter involved.
Nothing is caught to keep output clean. A failed `step` or `compile` leaves parameter values
and optimizer state as they were.

## 10. Acceptance criteria

| ID | Criterion (Given / When / Then) | Level | Test type | Test(s) |
|---|---|---|---|---|
| AC-01 | `Parameter(value, name, trainable)` exposes `value`, `grad` (initially `None`), `name`, `trainable` (default `True`), and is importable from `ztlearn.parameter` and `ztlearn.dl.layers`. | MANDATORY | acceptance | `tests/acceptance/REFAC-002/` |
| AC-02 | For each layer in section 4.2, after `build`, `parameters()` returns `Parameter` objects with the short names and order of the table, named `'<layer.name>/<short>'`; each is also the attribute of its short name; parameterless layers return `[]`; `GRU` has no `W_states` or `b_states`. | MANDATORY | acceptance | same |
| AC-03 | No layer class has `prep_layer`, `pass_forward`, `pass_backward`, `layer_parameters` or `weight_optimizer`; no optimizer class has `update`; `Sequential` has no `backward_pass`; `build(None)` on a layer constructed without `input_shape` raises `ValueError`. | MANDATORY | acceptance | same |
| AC-04 | For every parametric layer: given `forward` then `backward`, every `p.grad` has the shape of `p.value` and every `p.value` is bit-identical to its value before `backward`. | MANDATORY | acceptance | same |
| AC-05 | For `Dense` and `Conv2D`: with the layer frozen, `backward` returns the same input gradient as when trainable. Setting `layer.trainable = False` sets `trainable` false on each of its parameters. | MANDATORY | acceptance | same |
| AC-06 | No file under `ztlearn/dl/layers/` contains an import of `ztlearn.optimizers` or the text `OptimizationFunction`; no file under `ztlearn/` contains `random.seed(`. | MANDATORY | acceptance | same |
| AC-07 | For each of the eight optimizers: three consecutive `step` calls on one instance, with constant learning rate (`decay_lr = False`) and three different gradients, give the values hand-computed from the rules in section 4.6 within `1e-9`. | MANDATORY | acceptance | same |
| AC-08 | `step` keeps state per parameter name: two parameters stepped together with different gradients each follow the values they would follow alone; a parameter with `trainable = False` or `grad is None` keeps its value, and when it later becomes trainable its first update uses `t = 1` and zero state. `step` leaves `p.grad` unchanged. | MANDATORY | acceptance | same |
| AC-09 | `step` raises `ValueError` for duplicate parameter names and for a gradient whose shape differs from the value's; in both cases no value changes. | MANDATORY | acceptance | same |
| AC-10 | `SGDMomentum(momentum = 0.9).momentum == 0.9`; `NesterovAcceleratedGradient(momentum = 0.5).momentum == 0.5`. `OptimizationFunction.resolve` returns the same object for an instance, a new instance of the right class for each registry name and for a `register_opt` dict (with its settings), a default `SGD` for `{}` and `None`, and raises for an unknown name. `get_learning_rate` returns a Python `float`. | MANDATORY | acceptance | same |
| AC-11 | For every key of `ActivationFunction._functions`: `backward(x, grad)` equals the finite-difference gradient of `sum(forward(x) * grad)` within `1e-5`. `softplus` does not raise. | MANDATORY | acceptance | same |
| AC-12 | For every objective class: `forward` returns a scalar and `backward` equals the finite-difference gradient of `forward` with respect to the predictions within `1e-5`, with the shape of the predictions. `CategoricalCrossEntropy`, `BinaryCrossEntropy` and `HingeLoss` `forward` equal hand-computed values of the definitions in section 4.5 on small examples. | MANDATORY | acceptance | same |
| AC-13 | `Dropout`, `UpSampling2D` and `Conv2D` behave as in section 4.3 (inference identity; block-sum backward on a hand-computed example; shapes unchanged by `forward`). | MANDATORY | acceptance | same |
| AC-14 | `BatchNormalization` on `(C, H, W)` has `gamma` and `beta` of shape `(C,)`; in training mode each channel of the output has mean 0 and variance within `eps`-induced tolerance of 1 over the batch and spatial axes for `gamma = 1`, `beta = 0`; on `(D,)` it has `2 * D` parameters. Its input, `gamma` and `beta` gradients match finite differences within `1e-5` for both input ranks. | MANDATORY | acceptance | same |
| AC-15 | `ConvLoop2D` equals `Conv2D` within `1e-10` for output, input gradient, weight gradient and bias gradient, for stride 1 with `same` and with `valid` padding. | MANDATORY | acceptance | same |
| AC-16 | `Embedding`: `weights.grad` has shape `(input_dim, output_dim)`, matches finite differences within `1e-5`, and a batch that uses one index twice gives that row the sum of both gradients. | MANDATORY | acceptance | same |
| AC-17 | `RNN`, `GRU`, `LSTM`: changing only the input at time step 0 changes the output at the last time step. Input gradient and every parameter gradient match finite differences within `1e-5` (sequence length at most `bptt_truncate` for `RNN`). No parameter gradient is identically zero for random inputs. | MANDATORY | acceptance | same |
| AC-18 | `LayerNormalization1D` input, `gamma` and `beta` gradients match finite differences within `1e-5`. | MANDATORY | acceptance | same |
| AC-19 | `Sequential.add` names layers as in section 4.7, including `layer_prefix` and the appended `Activation`; `model.parameters()` lists all parameters in layer order; `summary` output contains the per-layer and total counts computed from them (the digits CNN of `examples/digits/digits_cnn.py` reports 64 and 128 for its first two `BatchNormalization` layers). | MANDATORY | acceptance | same |
| AC-20 | `compile` sets `model.objective` and `model.optimizer` once: the same objects are used by consecutive `train_on_batch` calls. A registry name and a `register_opt` dict give two models two different optimizer instances. Passing one `Optimizer` instance to a second model raises `ValueError`. Duplicate parameter names raise `ValueError` at `compile`. `train_on_batch` before `compile` raises `RuntimeError`. | MANDATORY | acceptance | same |
| AC-21 | One `train_on_batch` on a `Dense` model with `sgd`, `lr = 0.1`, MSE loss equals the hand-computed update `w - lr * dL/dw` of the mean loss within `1e-9`; afterwards every parameter's `grad` is `None`. With Adam, the weights after two `train_on_batch` calls on the same batch differ from the result of two first steps from fresh state (state is kept across batches). | MANDATORY | acceptance | same |
| AC-22 | `model.trainable = False` sets `trainable` false on every parameter and a following `train_on_batch` changes no value; setting it back to `True` lets values change again. A stacked model built with `layers.extend` from two prefixed sub-models compiles, and training it with one sub-model frozen changes only the other's parameters. | MANDATORY | acceptance | same |
| AC-23 | `model.forward` and the alias `model.foward_pass` return the same output; `predict`, `evaluate`, `fit`, `test_on_batch` run on a small model with their current signatures and return values of the current types and keys. | MANDATORY | acceptance | same |
| AC-24 | After `np.random.seed(n)`, two layers built in turn after reseeding with the same `n` have identical weights for `he_uniform`, `glorot_normal` and `random_normal`. | MANDATORY | acceptance | same |
| AC-25 | `LinearRegression`, `LogisticRegression`, `PolynomialRegression`, `ElasticNetRegression` and `Perceptron` `fit` and `predict` run on small synthetic data with a stateful optimizer (`adam`) and return a `fit_stats` dict with the current keys and predictions of the current shape; linear regression on noiseless `y = 2x + 1` reaches a mean squared error below `1e-2`. `GbOptimization.run` completes for `sgd` and `adam`. | MANDATORY | acceptance | same |
| AC-26 | `pytest tests/unit -q -rA` exits 0 with zero failed, errors, skipped, xfailed and xpassed; no file under `tests/unit/` contains `xfail` or `skip`; the collection contains every test ID required by REFAC-001 section 4.3 and 4.4 except `GRU-W_states` and `GRU-b_states`; `tests/unit/KNOWN_FAILURES.md` does not exist. | MANDATORY | acceptance | same |
| AC-27 | The unit suite still detects errors under the new contract: with a plugin that multiplies `Dense.backward`'s returned gradient by 1.01, `test_input_gradient[Dense]` is FAILED; with one that multiplies `Dense`'s `weights.grad` by 1.01, `test_parameter_gradient[Dense-weights]` is FAILED; with `TanH` and `MeanSquaredError` gradients multiplied by 1.01, their `test_derivative` cases are FAILED; with `SGD.step` using twice the learning rate, `test_three_steps[sgd]` is FAILED. | MANDATORY | acceptance | same |
| AC-28 | `pytest tests/test_conv_pool.py -q` reports `32 passed`. The file contains none of the removed method names. | MANDATORY | acceptance | same |
| AC-29 | `benchmarks/cnn_batch.py --size 8 --repeats 2 --warmup 1 --json PATH`, run from outside the repository with `-W error::RuntimeWarning`, exits 0 and writes JSON as in REFAC-001 section 4.6; invalid arguments exit 2. | MANDATORY | acceptance | same |
| AC-30 | `ztlearn.__version__ == '2.0.0'`. | MANDATORY | acceptance | same |
| AC-31 | No `.py` file under `examples/` and no file under `ztlearn/` contains `pass_forward`, `pass_backward`, `prep_layer`, `backward_pass` or `weight_optimizer`; `foward_pass` appears under `ztlearn/` only where the alias is defined. Every `.py` file under `examples/` compiles. | MANDATORY | acceptance | same |
| AC-32 | Each of these scripts, run from its own directory with `MPLBACKEND=Agg`, one at a time, exits 0 within 600 seconds: `digits/digits_cnn.py`, `digits/digits_mlp.py`, `digits/digits_perceptron.py`, `digits/digits_pca.py`, all five in `iris/`, all three in `boston/`, all three in `pima_indians/`, `optimizations/optimization.py`, `optimizations/opt_viz.py`, and the three in `sequences/`. | MANDATORY | acceptance | same (marked `slow`) |
| AC-33 | The digits CNN (architecture, split with `test_size = 0.33`, `random_seed = 5`, batch size 128 and 12 epochs as in `examples/digits/digits_cnn.py`; optimizer settings as in that script after this task), trained after `np.random.seed(0)`, reaches at least 0.97 accuracy on the test split. | MANDATORY | acceptance | same (marked `slow`) |
| AC-34 | `README.rst` and the files under `docs/source` and `docs/writeups` contain none of the removed names, and the docs describe `Parameter`, `build`, `forward`, `backward`, `parameters` and `Optimizer.step`. | MANDATORY | acceptance | same |

Criteria the independent verifier judges by reading:

- V-01 (MANDATORY): no test in `tests/unit/` or `tests/test_conv_pool.py` was deleted or
  loosened; expected literals changed only as section 4.10 allows (compare with commit `7707026`).
- V-02 (MANDATORY): no production code special-cases test inputs; the recurrent layers
  implement the standard RNN, GRU and LSTM equations with the hidden (and cell) state carried
  between time steps.
- V-03 (MANDATORY): every learning-rate or epoch change in `examples/` is listed with a reason.
- V-04 (MANDATORY): the long examples not run by AC-32 (section 11) were read and use only
  names that exist.

## 11. Testing strategy

- **Acceptance** (`tests/acceptance/REFAC-002/`): written from sections 4 and 5 against the
  public interface, with its own small finite-difference helper (it does not import
  `tests/unit/gradcheck.py`). It re-covers what remains true of REFAC-001's acceptance suite:
  required test IDs, sabotage checks against the new method names (AC-27), the benchmark
  (AC-29) and the conv/pool reference tests (AC-28).
- **Unit** (`tests/unit/`): the REFAC-001 suite, adapted per section 4.10, plus the new tests
  listed there. Written by the implementers.
- **Regression**: the unit suite is the regression suite for the 46 pinned defects.
- **Integration, e2e**: none separate; AC-21 to AC-23, AC-32 and AC-33 exercise the stack end
  to end.
- **Not run automatically**, because they need large downloads or run for a long time:
  `digits_rnn.py`, `digits_gru.py`, `digits_lstm.py` (100 epochs), `digits_autoencoder.py`
  (500 epochs), the GAN and DCGAN scripts (8,000 epochs), everything under `mnist/`,
  `fashion_mnist/`, `cifar_10/`, `cifar_100/` and `text/`, the notebooks, and
  `clusters/kmeans_cluestering.py` (needs `sklearn`, which is not installed). These are
  compiled and scanned (AC-31), read by the verifier (V-04), and reported as **not executed**.
  The source spec's "every script in `examples/` runs" is therefore not fully shown by this task.
- **Benchmark**: the orchestrator records before and after numbers in the completion report.

## 12. Security and privacy

N/A. Numerical library code, no credentials, personal data or network input.

## 13. Risk assessment *(high risk only)*

Not high risk.

## 14. Rollback / recovery plan *(high risk only)*

Not high risk. The task is one commit on a branch; reverting it restores version 1.1.5 behaviour.

## 15. Assumptions and open questions

- Decided by the human, 2026-12-12: the `UNLISTED` defects are fixed in this phase; the mean
  gradient convention (FR-06).
- Assumption (source spec open decision 3, taken as written): the old layer method names are
  removed, not aliased, and the release is 2.0.0. Only `foward_pass` keeps an alias, as the
  source spec says.
- Assumption: `Parameter` lives in `ztlearn/parameter.py` because the classical estimators use
  it as well as the layers.
- Assumption: `Sequential` gets an optional `layer_prefix` so that models stacked from two
  sub-models have unique parameter names. The source spec's example name `dense_2/weights` is
  what a model without a prefix produces.
- Assumption: `BatchNormalization` running statistics are plain attributes, not parameters.
  Phase 5 decides how they are saved.
- Assumption: the per-parameter step count means a parameter frozen for some batches has a
  smaller `t` than its neighbours. The source spec lists the step count among the state "keyed
  by `Parameter.name`".
- Assumption: the trainer clears gradients after each step, so a stale gradient can never be
  applied after a layer is unfrozen.
- Assumption: `optimizer = {}` (the `compile` default, which fails at the first backward pass
  today) resolves to a default `SGD`.
- Assumption: `HingeLoss` and `BinaryCrossEntropy` reductions are defects, fixed to the
  definitions in section 4.5; the other objectives keep their per-element expression.
- Assumption: `optimizer.state_dict` and `load_state_dict` belong to phase 5 (migration plan),
  although the source spec shows them on the `Optimizer` class.
- Assumption: `RNN` keeps truncated backpropagation through time; exact gradients are required
  only up to `bptt_truncate` steps.
- Known consequence: loss values printed by examples change for objectives whose reduction
  changes, and effective step sizes of `sgd`, `sgd_momentum`, `nestrov` shrink by the batch
  size, so examples using them are retuned.
- Retirement of REFAC-001 acceptance tests: they assert that `ztlearn/` is unchanged and that
  three bugs are still expected failures, and they patch `Dense.pass_backward`. They cannot
  pass after this task. Proposed on 2026-12-12 and not yet explicitly confirmed: when this
  task is verified, the human deletes `tests/acceptance/REFAC-001/` and
  `docs/specifications/REFAC-001.lock`. Until then `scripts/verify-all.sh` fails on them.
  Agents do not touch either.
- `CLAUDE.md` describes the old layer contract. Agents may not edit it; the orchestrator
  supplies replacement text in the completion report for the human to apply. The source
  spec's acceptance item about `CLAUDE.md` is completed only then.
- Interpretations made by the acceptance tests (recorded before Gate A):
  - AC-30: `ztlearn.__version__` is the submodule `ztlearn/__version__.py`, so the tests check
    `ztlearn.__version__.VERSION == (2, 0, 0)` and `ztlearn.__version__.__version__ == '2.0.0'`.
  - Objectives and activations are tested through `ObjectiveFunction(name)` and
    `ActivationFunction(name)`. The AC-27 sabotage plugins patch `ObjectiveFunction.backward`
    and `ActivationFunction.backward`, so the unit tests must also go through those wrappers,
    the class `ztlearn.activations.TanH` must still exist, and `ActivationFunction` must keep
    its instance in `activation_func`.
  - AC-19: the summary format is not fixed; the test checks that the per-layer and total
    numbers appear in the printed text.
  - AC-33 reads the single-line `opt = ...` assignment in `examples/digits/digits_cnn.py` and
    evaluates it, so that line must remain a single assignment.
  - Recurrent layers are built on a `(T, F)` input and tested without assuming the size of the
    last output axis. `Embedding.forward` returns shape `indices.shape + (output_dim,)`.
  - The slow tests (AC-32, AC-33) are part of the default acceptance run; nothing deselects
    the `slow` marker.
- Correction after the first lock, approved by the human on 2026-12-12: the test
  `test_ac19_digits_cnn_batchnorm_parameter_counts` required the total parameter count
  without a thousands separator, while `summary` prints `825,162` as it did before this task
  and this spec does not change the summary format. The test now accepts the total with or
  without the separator (one line in `tests/acceptance/REFAC-002/test_model.py`). No
  criterion changed. Re-locked by the human afterwards.
- Proof assumption: none. No criterion is `formal`.
- Open question (not blocking): whether digits CNN reaches 0.97 without retuning; AC-33 allows
  the example's optimizer settings to change.

## 16. Approvals

| Gate | By | Date | Notes |
|---|---|---|---|
| A: spec + acceptance tests locked | | | via `scripts/lock-acceptance.sh` |
| B: human acceptance (if required) | | | Not required (medium risk) |

## 17. Traceability (filled during delivery)

| Req | AC | Implementation files | Tests | Evidence log | Verdict |
|---|---|---|---|---|---|
| FR-01 | AC-01 | | | | |
| FR-02 | AC-02, AC-03, AC-31 | | | | |
| FR-03 | AC-04, AC-05, AC-06 | | | | |
| FR-04 | AC-07, AC-08, AC-09, AC-10 | | | | |
| FR-05 | AC-19 to AC-23 | | | | |
| FR-06 | AC-12, AC-21 | | | | |
| FR-07 | AC-07, AC-10, AC-13, AC-14, AC-04, AC-24 | | | | |
| FR-08 | AC-11, AC-12, AC-15 to AC-18, AC-07 | | | | |
| FR-09 | AC-25 | | | | |
| FR-10 | AC-30 to AC-34, V-03, V-04 | | | | |
| FR-11 | AC-26, AC-27, AC-28, V-01 | | | | |
