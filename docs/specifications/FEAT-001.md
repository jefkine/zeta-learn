# FEAT-001: Composite layers and Residual

| Field | Value |
|---|---|
| Task ID | FEAT-001 |
| Risk class | medium |
| Created | 2026-12-13 |
| Status | DRAFT |
| Source | Human request of 2026-12-13: represent LLM building blocks (embedding, attention, multi-head attention, MoE, ...) as Keras-style layers. This is step 1 of 6 of the proposed plan. |
| Builds on | commit `1682a61` (`master`) |

## 1. Problem statement

A transformer block is made of other layers (attention, normalisation, a feed-forward
network) joined by two skip connections, and a mixture of experts is a router plus N expert
networks. Neither can be written with the present layer contract:

- `Layer.parameters()` returns only the parameters the layer created itself with
  `add_parameter`; a layer has no way to own another layer.
- Layer names are given only by `Sequential.add`, and parameter names are
  `<layer.name>/<short_name>`; a layer inside another layer has no name.
- `Sequential.forward` is a strict chain, so `x + f(x)` cannot be expressed.
- `Sequential.save_weights` / `load_weights`, the `trainable` setter and the two tracing
  engines' `release` walk `model.layers` only, so they would miss a layer inside a layer.

This task extends the layer contract so that a layer can contain layers, and adds the two
containers every later step needs: `Stack` (a chain) and `Residual` (`x + chain(x)`). It adds
no attention, no new backend function and no new activation; those are later tasks.

## 2. Functional requirements

| ID | Requirement |
|---|---|
| FR-01 | A layer can register other layers as its sublayers while it is built. A sublayer is named `<parent.name>/<short_name>`, so its parameters are named `<parent.name>/<short_name>/<parameter>`, to any depth. |
| FR-02 | `parameters()` of a layer returns its own parameters followed by those of its sublayers, recursively, each exactly once. |
| FR-03 | Setting `trainable` on a layer sets it on every descendant layer and on every parameter below it. |
| FR-04 | `Stack(*layers)` applies its layers in order; `Residual(*layers)` returns its input plus the output of that chain. Both have a hand-written `backward`, so they train in `manual` and in `auto` mode on both backends. |
| FR-05 | Inside a container, a layer given an `activation` argument (for example `Dense(64, activation = 'relu')`) is followed by its `Activation` layer, as `Sequential.add` does for a top-level layer. |
| FR-06 | The model's `init_method` reaches every descendant layer that has a `weight_initializer`, as it reaches a top-level layer today. |
| FR-07 | `save_weights` / `load_weights` cover the parameters and buffers of nested layers (for example a `BatchNormalization` inside a `Residual`), and the optimizer state of nested parameters. |
| FR-08 | In `auto` mode, `release` of the tape engine and of the torch engine clears the traced values kept by nested layers too. |
| FR-09 | Models without composite layers behave exactly as before: same layer and parameter names, same results bit-for-bit, same weight-file keys. |
| FR-10 | The layers page of the docs describes sublayers, `Stack` and `Residual`, with a short example. |

Out of scope: attention, normalisation, embedding and objective changes; new backend
functions (see section 6); layers with several inputs or outputs; a functional (graph) model
API; a projection on the skip path of `Residual` when shapes differ; sharing one layer or one
parameter between two places (weight tying); nested rows in `summary()` (a composite is one
row whose parameter count includes its descendants).

## 3. Non-functional requirements

- **Compatibility.** No existing public name, argument, shape or file key changes. Version
  stays 2.0.0 (see section 15).
- **Speed.** `benchmarks/cnn_batch.py` and `benchmarks/rnn_batch.py` on numpy, `manual` mode,
  `OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4`: at most 1.05 times the time at `1682a61`
  (orchestrator measurement, alternating runs, best minimum times).
- **Teaching value.** `Stack` and `Residual` have class docstrings; `Residual` cites the
  residual-network paper and states the forward and backward equations.

## 4. Public interface

### 4.1 `Layer` (`ztlearn/dl/layers/base.py`)

```text
Layer.build_sublayer(short_name, layer, input_shape) -> layer
Layer.sublayers()   -> list of the direct sublayers, in registration order ([] for a leaf)
Layer.iter_layers() -> list: the layer itself, then every descendant, depth first, parents
                       before children, siblings in registration order
```

`build_sublayer` is called from the parent's `create_parameters()` (the hook `build` already
calls after storing the input shape). It:

1. sets `layer.name = '<self.name>/<short_name>'` (the parent's name is read now);
2. gives the layer the model's initialiser if it has `weight_initializer` (FR-06);
3. calls `layer.build(input_shape)`;
4. registers the layer as a sublayer and returns it.

The parent decides how its sublayers are used: it calls their `forward` (and, for `manual`
mode, their `backward`) itself. `Layer.build` forgets earlier sublayers before it calls
`create_parameters`, so building twice does not duplicate anything.

`parameters()`: the layer's own parameters in creation order, then `parameters()` of each
sublayer in registration order. `buffers()` and `load_buffers()` stay per layer (a layer's
own buffers only). The `trainable` setter recurses (FR-03). All other members are unchanged.

### 4.2 Containers (`ztlearn/dl/layers/containers.py`, exported from `ztlearn.dl.layers`)

```text
Stack(*layers, input_shape = None)
Residual(*layers, input_shape = None)
```

- Both take one or more layer instances, in order.
- Built children are named `<container.name>/<class name in lower case>_<n>`, where `n`
  counts the children of that class within this container from 1, in order; an `Activation`
  inserted by FR-05 is a child like any other and is counted the same way. Example: in a
  model, `Residual(Dense(8, activation = 'relu'), Dense(8))` as the first `Residual` has
  children `residual_1/dense_1`, `residual_1/activation_1`, `residual_1/dense_2` and
  parameters `residual_1/dense_1/weights`, `residual_1/dense_1/bias`,
  `residual_1/dense_2/weights`, `residual_1/dense_2/bias`.
- Each child is built from the output shape of the child before it; the first child from the
  container's input shape. The container's input shape is, in this order: the shape passed
  to `build`, the container's `input_shape` argument, the first child's own `input_shape`.
- `Stack.output_shape` is the last child's `output_shape`. `Residual.output_shape` is its
  input shape.
- `forward(inputs, training = False)` passes `training` to every child.
  `Stack`: `f_n(...f_1(x))`. `Residual`: `x + f_n(...f_1(x))`.
- `backward(grad)` calls the children's `backward` in reverse order. `Stack` returns the
  chain's input gradient `g_chain`; `Residual` returns `grad + g_chain`. Neither sets a
  parameter gradient itself.
- `layer_name` (used by `summary`) is `'Stack'` / `'Residual'`.

### 4.3 `Sequential`

```text
Sequential.all_layers() -> list: iter_layers() of each top-level layer, concatenated in order
```

- `add` is unchanged for the caller. A composite's descendants get the model's `init_method`.
- `buffer_arrays`, `save_weights` and `load_weights` use every layer of `all_layers()`. Keys
  stay `<layer.name>/<buffer name>` and the parameter names; for a nested layer the name is
  its full path. The file format version stays 1.
- `parameters()`, `compile`, `forward`, `backward`, `summary` and the `trainable` setter need
  no change of meaning: they act on top-level layers, which now answer for their descendants.

### 4.4 Engines

`TapeEngine.release(model)` and `TorchEngine.release(model)` treat every layer reachable from
`model.layers` through `sublayers()`. A model object whose `layers` attribute was assigned
directly (the combined GAN models in the examples and in locked tests do this) keeps working.

## 5. Inputs, outputs and state changes

| Input | Expected output / state change |
|---|---|
| `model.add(Residual(Dense(8, activation = 'relu'), Dense(8)))` after a layer with output shape `(8,)` | One top-level layer `residual_1` with the three children and four parameters of 4.2; `output_shape == (8,)` |
| `forward(x)` of that layer | `x + dense_2(relu(dense_1(x)))` |
| `backward(g)` of that layer (`manual`) | returns `g + g_chain`; the four parameters have gradients; no value changed |
| `model.trainable = False` | every descendant layer and parameter has `trainable == False` |
| `save_weights` of a model with a `BatchNormalization` in a `Residual`, after one training batch | file holds `residual_1/batchnormalization_1/gamma`, `.../beta`, `.../running_mean`, `.../running_var` |
| `load_weights` of that file into a new model of the same architecture | same predictions as the saved model |

## 6. Architectural constraints

- Files that may change: `ztlearn/dl/layers/base.py`, `ztlearn/dl/layers/containers.py`
  (new), `ztlearn/dl/layers/__init__.py`, `ztlearn/dl/models/sequential.py`,
  `ztlearn/differentiation/tape.py`, `ztlearn/backend/torch_engine.py`, `docs/source/**`,
  `CLAUDE.md` (the layer contract paragraph), new unit, integration and regression tests.
  Any other library file only with a reason given in the implementation report.
- **No new backend function**: both backends' `__all__` stay as they are, because the locked
  REFAC-008 conformance table covers exactly the present list. `Residual` adds with `+`.
- The existing rules hold for the new code: no numpy or torch import outside the backend; no
  in-place write; no `get_backend` / `get_differentiation` call or branch outside the
  backend; nothing under `ztlearn/dl/` imports `ztlearn.autodiff`; nothing under
  `ztlearn/differentiation/` contains the string `torch`.
- The existing leaf layers are not edited. Their class-level defaults in `Layer` stay, so a
  subclass constructor may still leave out `super().__init__()`.
- No test file under `tests/unit/` contains the text `skip` or `xfail`.
- Code style of `CLAUDE.md`.

## 7. Affected components and dependencies

| Component | Change | Risk of side effects |
|---|---|---|
| `Layer` | new methods; `parameters()` and `trainable` recurse; `build` resets sublayers | Every layer inherits it. Leaf layers have no sublayers, so their results must not change (FR-09). |
| `Sequential` | `all_layers()`; save and load walk nested layers | Weight files of flat models must keep their keys and order. |
| `TapeEngine`, `TorchEngine` | `release` walks nested layers | A missed layer keeps a graph alive (memory) but gives no wrong number; locked REFAC-007 tests cover the flat case. |
| `Optimizer` | none | State is keyed by parameter name; names with two or more `/` must save and load (`__optimizer__/<name>/<state>` is split at the last `/`). |
| Examples | none | The three long examples are not re-run; the short ones are (AC-16). |

## 8. Edge cases and failure paths

- Nesting three deep (`Residual` in `Stack` in `Residual`); a container as the first layer of
  a model, with the input shape on the container and with it on the first child; a container
  holding one layer; a container holding only parameter-free layers (`Dropout`, `Activation`).
- `Dropout` inside a container sees `training`; `BatchNormalization` inside a container
  updates, saves and loads its running statistics and respects a frozen parent.
- Freezing: a frozen `Residual` sets no parameter gradient and returns the same input
  gradient as a trainable one; freezing a model and unfreezing it restores training.
- Two containers of the same class in one model, and two sub-models with different
  `layer_prefix` in one combined model: all parameter names unique.
- Building a composite twice gives fresh parameters and no duplicates.
- `manual` mode with a child that has no `backward`: the child's own `NotImplementedError`
  (which names the child's full path) reaches the caller. The same model trains in `auto` mode.
- float32 and float64; batch of one; 2-D inputs `(N, D)` and image inputs `(N, C, H, W)` with
  `Conv2D(padding = 'same')` children.

## 9. Error handling requirements

All of these raise `ValueError` whose message names the layer (its full name once it has one)
and nothing is left half registered:

- `Stack()` / `Residual()` with no layer, or with an argument that is not a `Layer`: at
  construction (`TypeError` for the non-layer argument).
- `Residual` whose chain output shape differs from its input shape: at build; the message
  gives both shapes.
- No input shape available from `build`, the container or its first child: at build (the
  existing message of `resolve_input_shape`).
- `build_sublayer` with a `short_name` that is empty, contains `/`, starts with `__`, or is
  already used by a sibling.
- `build_sublayer` with a layer that is already a sublayer of another layer, or the same
  instance passed twice to one container.
- `build_sublayer` with a layer whose `layer_activation` is not `None`, when called directly
  (a custom composite must put such a layer in a `Stack`, which adds the `Activation`; this
  keeps the shorthand from being dropped silently).

## 10. Acceptance criteria

Tests are in `tests/acceptance/FEAT-001/`. Unless stated: float64, numpy backend, `manual`
mode, weights set by the test from a seeded numpy generator so the torch runs use the same.
Model M1: `Dense(8, input_shape = (6,))`, `Residual(Dense(8, activation = 'relu'), Dense(8))`,
`Residual(Stack(Dense(8, activation = 'tanh')), Dropout(0.0))`, `Dense(3, activation =
'softmax')`. Model M2: `Conv2D` input `(2, 6, 6)`, `Residual(Conv2D(same padding),
BatchNormalization(), Activation('relu'))`, `Flatten`, `Dense(3, activation = 'softmax')`.

| ID | Criterion | Level | Test type |
|---|---|---|---|
| AC-01 | Names and structure: for M1, `all_layers()` gives the names and classes of 4.2 in depth-first order; `parameters()` names are unique, in the order of 4.1, each parameter object once; `sublayers()` of a leaf is `[]`; `output_shape` of every container is as in 4.2; `compile` succeeds. | MANDATORY | acceptance |
| AC-02 | Forward: `Stack(f1, f2).forward(x)` equals `f2.forward(f1.forward(x))` and `Residual(f1, f2).forward(x)` equals `x + f2.forward(f1.forward(x))`, computed by the test from the children, bit-for-bit; `training` reaches a `Dropout(0.5)` child (output differs between `training = True` and `False`, and equals the input-plus-chain formula with the child's stored mask). | MANDATORY | acceptance |
| AC-03 | Finite differences: for M1 and M2 layers taken alone (`Stack`, `Residual`, and a `Residual` inside a `Stack` inside a `Residual`), the input gradient and every parameter gradient of `sum(forward(x) * R)` agree with central differences within `1e-6`. `backward` changes no parameter value. | MANDATORY | acceptance |
| AC-04 | Modes and backends: for M1 and M2, parameter gradients from the engine in `auto` mode on numpy agree with `manual` within `1e-9` relative plus `1e-12` absolute; on torch, `manual` and `auto` agree with numpy `manual` within the same tolerance. In `auto` mode on either backend, 3 training batches run with `backward` of every layer class (containers included) replaced by a function that raises. | MANDATORY | acceptance |
| AC-05 | Training: M1 on a fixed separable 3-class problem (120 samples) reaches a lower loss after 30 `train_on_batch` calls with `adam` than before, in the four configurations; all parameters of nested layers have changed; float32 parameters stay float32. | MANDATORY | acceptance |
| AC-06 | Activation shorthand (FR-05): in a container, `Dense(8, activation = 'relu')` is followed by a child `Activation` with that function; results equal those of the same container written with an explicit `Activation('relu')` child, bit-for-bit. | MANDATORY | acceptance |
| AC-07 | Initialiser (FR-06): in `Sequential(init_method = m)` for two different registered methods, every nested layer that has `weight_initializer` reports `m`; with the backend seeded the same, a nested `Dense` gets the same weights as a top-level `Dense` of the same shape drawn at the same point of the random stream. | MANDATORY | acceptance |
| AC-08 | Trainable (FR-03): setting `trainable = False` on a container, and on the model, sets it on every descendant layer and parameter; a training batch then changes no parameter and no `BatchNormalization` running statistic below it; a frozen `Residual` returns the same input gradient as a trainable one within `1e-12` and leaves every `grad` as `None`; setting `True` restores training. | MANDATORY | acceptance |
| AC-09 | Save and load (FR-07): for M2 after 2 training batches, `save_weights(path, optimizer = True)` writes the keys named in section 5 and optimizer state for nested parameters; a new M2 with other weights, after `load_weights(path, optimizer = True)`, gives the same predictions bit-for-bit and the same parameters after one more identical training batch within `1e-12`. A file written on numpy loads on torch and the reverse. A file with a nested key removed, or with a nested shape changed, raises `ValueError` and changes nothing. | MANDATORY | acceptance |
| AC-10 | Release (FR-08): after `train_on_batch` in `auto` mode on numpy, no attribute of any layer of `all_layers()` (searched through lists, tuples and dicts) is an autodiff `Variable`; on torch, none is a tensor that requires grad or has a `grad_fn`. The same holds for a model object whose `layers` list was assigned directly. | MANDATORY | acceptance |
| AC-11 | Errors: each case of section 9 raises the stated exception type, with the layer name in the message where one exists; after a failed `Residual` build inside `Sequential.add`, the model has no new layer and no new parameter. | MANDATORY | acceptance |
| AC-12 | Missing backward: a model with a child layer class that defines only `build`-time parameters and `forward` raises `NotImplementedError` naming the child's full path in `manual` mode, and trains in `auto` mode on both backends with gradients within `1e-6` of central differences (numpy). | MANDATORY | acceptance |
| AC-13 | Custom composite: a test-defined `Layer` subclass that calls `build_sublayer` with explicit short names (`'first'`, `'second'`) from `create_parameters`, owns one parameter of its own, and combines its children in `forward` only, has the parameter order of 4.1, names `<name>/first/...`, trains in `auto` mode, saves and loads; building it twice leaves the same number of parameters and sublayers. | MANDATORY | acceptance |
| AC-14 | Unchanged behaviour (FR-09): for a flat MLP, a CNN and an LSTM model, 5 training steps in both modes give losses and parameters bit-for-bit equal to values recorded by the test author from `1682a61` before the implementation (hexadecimal floats, generated twice with identical output); layer names, parameter names and order, and the ordered key list of a saved weight file equal the recorded ones. | MANDATORY | acceptance |
| AC-15 | Static: both backends' `__all__` equal a stored copy of the lists at `1682a61`; `containers.py` and `base.py` import neither numpy, torch nor `ztlearn.autodiff` and call neither `get_backend` nor `get_differentiation`; `ztlearn/differentiation/` does not contain `torch`; `Stack` and `Residual` are importable from `ztlearn.dl.layers`; both have docstrings; no file under `tests/unit/` contains `skip` or `xfail`; the docs page for layers mentions `Residual`, `Stack` and `build_sublayer`. | MANDATORY | acceptance |
| AC-16 | Suites (`slow`): `tests/unit` and `tests/regression` pass in the four configurations (numpy and torch, `manual` and `auto`); `tests/integration` and `tests/test_conv_pool.py` pass; `tests/acceptance/REFAC-010` passes in the default configuration (it runs the earlier suites); the three scripts under `examples/sequences/` exit 0 on numpy (run from their directory, `MPLBACKEND=Agg`, one at a time). | MANDATORY | acceptance |
| V-01 | Speed limits of section 3, with the evidence file. | MANDATORY | orchestrator measurement |
| V-02 | Changes are confined to the files of section 6; every other changed file is listed with its reason; no existing test file changed other than `tests/acceptance/REFAC-004/test_float_type.py` and `tests/acceptance/REFAC-006/a6common.py` (section 15, corrections 1 and 3). | MANDATORY | verifier reading |
| V-03 | The container code reads as teaching code: docstrings with the equations and the reference (verifier's judgement, reported as a finding if not). | OPTIONAL | verifier reading |

## 11. Testing strategy

- **Acceptance**: the maths of the containers is checked three ways: against the children
  computed by hand (AC-02), finite differences (AC-03) and the other mode and backend
  (AC-04). AC-14 pins that nothing changed for flat models, with values recorded before the
  implementation exists.
- **Unit** (implementer): `build_sublayer` naming and errors, `iter_layers` order, recursive
  `parameters` and `trainable`, container shapes.
- **Integration** (implementer): containers on torch, `tests/integration/`.
- **Regression**: all earlier suites (AC-16).
- **Not tested automatically**: V-01 to V-03; the long examples.
- No criterion is `formal` or `eval`.

## 12. Security and privacy

N/A: no I/O is added. `save_weights` / `load_weights` keep using `B.save_arrays` /
`B.load_arrays`, which never unpickle.

## 13. Risk assessment *(high risk only)*

Not high risk.

## 14. Rollback / recovery plan *(high risk only)*

Not high risk. One commit on its own branch.

## 15. Assumptions and open questions

- Assumption: containers and custom composites, not a functional graph API (recommended to
  the human on 2026-12-13; the human asked for this spec).
- Assumption: `Stack` and `Residual` take layers as positional arguments, not a list.
- Assumption: a layer with an `activation` argument passed to `build_sublayer` directly is an
  error, not a silent drop and not an automatic wrap (section 9). Later composites
  (`FeedForward`, `MultiHeadAttention`) use a `Stack` inside.
- Assumption: `summary()` shows a composite as one row. Indented rows for children can be a
  later task.
- Assumption: renaming a layer after it was built does not rename its parameters or
  sublayers (already true of leaf layers, whose parameter names are fixed at creation).
- Assumption: the same layer instance added twice to a `Sequential` at top level stays
  unchecked, as today; only sublayer registration checks it.
- Assumption: the version stays 2.0.0 until the LLM layers are usable as a whole.
- Human decision of 2026-12-13 ("all accepted"): the activation shorthand rule (FR-05 and
  the `build_sublayer` error of section 9), the names `Stack`, `build_sublayer`, `sublayers`,
  `iter_layers` and `all_layers`, the one-row `summary()`, version 2.0.0, and the `Residual`
  shape rule without a projection are accepted as written. The assumptions above that cover
  them are now decisions.
- Note for the next task: any step that adds backend functions (`sin`, `cos`, `tril`,
  `softmax`, ...) must extend the locked REFAC-008 conformance table and needs a re-lock of
  that suite.
- Interpretations made by the acceptance tests (recorded before Gate A):
  - M2 is `Conv2D(2, (3, 3), input_shape = (2, 6, 6), padding = 'same')`, a `Residual` whose
    convolution has 2 filters, `Flatten`, `Dense(3, softmax)`. Weights are `uniform(-1, 1)`
    times 0.4 from a seeded numpy generator on every parameter. Batches: 6 samples (8 for M2
    training, 4 for AC-14).
  - AC-03: `rtol = 1e-6` and `atol = 1e-6`, step `1e-6`.
  - AC-05: full batch of 120, `adam` with learning rate 0.01, class k has mean 2.0 on
    features 2k and 2k+1 with noise 0.3; "lower loss" is `test_on_batch` before and after,
    and accuracy above 0.5 is also required.
  - AC-08: running statistics are checked after one earlier training batch (the first forward
    pass creates them); the frozen-against-trainable input gradient is compared on a
    `Residual` without `BatchNormalization`, because a frozen one uses running statistics.
  - AC-09: across backends predictions agree within `1e-9`, not bit-for-bit; removed-key and
    changed-shape cases use parameter keys; the optimizer step count after 2 batches is 2.
  - AC-10: the scan reads `vars(layer)` through lists, tuples and dicts, and does not enter
    `Parameter` objects.
  - AC-11: "names the layer" means the parent's full name is in the message; for a container
    with no layers the lower-case class name is; a list passed as one argument is a non-layer
    (`TypeError`); the same instance twice may be rejected at construction or at build.
  - AC-12: the message must contain the child's path `residual_1/scale_1`.
  - AC-14: MLP (Dense relu, BatchNormalization, Dense tanh, Dense softmax), CNN (Conv2D relu,
    MaxPooling2D, Flatten, Dense softmax), LSTM (LSTM(5), Flatten, Dense softmax); `adam`
    0.01; values in `recorded_1682a61.json`, generated three times with identical bytes.
    Accuracies are recorded too.
  - AC-15: the docs page is `docs/source/ztlearn.dl.layers.rst`, which must contain the
    words `Residual`, `Stack` and `build_sublayer`; a docstring is more than 80 characters,
    and `Residual`'s contains "residual". The citation and equations are left to V-03.
  - AC-16: the REFAC-010 run includes that suite's own slow tests (20 minutes or more).
  - Torch tests use `pytest.importorskip('torch')`: without torch they are skipped, which
    counts as not executed.
- Correction after Gate A, 1 of 2 (human approved 2026-12-13, needs a re-lock of REFAC-004):
  the locked test `tests/acceptance/REFAC-004/test_float_type.py::
  test_ac05_every_exported_layer_class_has_a_case` requires a float32 case in that file for
  every layer class exported by `ztlearn.dl.layers`. This task exports `Stack` and
  `Residual` (4.2, AC-15), so the two locked suites contradicted each other and
  `test_ac16_refac010_passes` failed (evidence:
  `.work/FEAT-001/evidence/20261213T114134Z-run-acceptance.log`). The REFAC-004 file gains
  one case for `Stack` and one for `Residual`; nothing else in it changes, and no existing
  case or assertion is loosened. Every later task that exports a new layer class must add
  its case to that file in the same way.
- Correction after Gate A, 2 of 2 (human approved 2026-12-13, needs a re-lock of FEAT-001):
  `test_ac01_building_twice_gives_fresh_parameters_and_no_duplicates` asserted that a second
  `build` gives new sublayer objects. Sections 4.1 and 8 ask only for fresh parameters and no
  duplicates, and the assertion forced a container to deep-copy the layers it was given, so
  that after a second build it no longer used the caller's instances. The assertion is
  removed. A second build of a container rebuilds the same layer instances it was given; the
  `Activation` children of the activation shorthand may be new objects.
- Correction after Gate A, 3 (human approved 2026-12-13, needs a re-lock of REFAC-006 and,
  for this paragraph, of FEAT-001): the same contradiction as correction 1, in a second
  suite. `tests/acceptance/REFAC-006/test_components.py::
  test_ac13_layer_set_has_a_configuration_for_every_layer` requires a configuration in
  `layer_cases()` of `tests/acceptance/REFAC-006/a6common.py` for every exported layer class
  that defines its own `backward`; `Stack` and `Residual` do (evidence:
  `.work/FEAT-001/evidence/20261213T123340Z-run-acceptance.log`). That table gains one
  configuration for `Stack` and one for `Residual`; nothing else changes and nothing is
  loosened. Every later task that exports a layer class with a `backward` must add its
  configuration there too.
- Proof assumption: none.

## 16. Approvals

| Gate | By | Date | Notes |
|---|---|---|---|
| A: spec + acceptance tests locked | | | via `scripts/lock-acceptance.sh FEAT-001` |
| B: human acceptance (if required) | | | Not required (medium risk) |

## 17. Traceability (filled during delivery)

| Req | AC | Implementation files | Tests | Evidence log | Verdict |
|---|---|---|---|---|---|
| FR-01 | AC-01, AC-11, AC-13 | | | | |
| FR-02 | AC-01, AC-13 | | | | |
| FR-03 | AC-08 | | | | |
| FR-04 | AC-02 to AC-05, AC-12 | | | | |
| FR-05 | AC-06 | | | | |
| FR-06 | AC-07 | | | | |
| FR-07 | AC-09 | | | | |
| FR-08 | AC-10 | | | | |
| FR-09 | AC-14, AC-16 | | | | |
| FR-10 | AC-15 | | | | |
