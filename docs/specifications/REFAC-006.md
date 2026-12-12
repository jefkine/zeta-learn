# REFAC-006: Backend refactor phase 6: automatic differentiation

| Field | Value |
|---|---|
| Task ID | REFAC-006 |
| Risk class | medium |
| Created | 2026-12-12 |
| Status | DRAFT |
| Source | `../notes/backend-refactor-spec.md` (revised Dec 12, 2026): "Differentiation", migration phase 6 |
| Builds on | REFAC-005 (commit `aba47bc`, branch `refac-005-save-load`) |
| Roadmap | `docs/architecture/backend-refactor-roadmap.md` |

## 1. Problem statement

Gradients in `ztlearn` come only from each layer's hand-written `backward`. The user wants a
second way, chosen next to the backend: automatic differentiation of the forward pass. On the
numpy backend that needs an engine, because numpy has none. Phase 6 adds the choice and
ztlearn's own reverse-mode tape. The hand-written backward passes stay, stay the default, and
do not change.

## 2. Functional requirements

| ID | Requirement |
|---|---|
| FR-01 | The differentiation mode is `manual` (default) or `auto`, chosen with `ZTLEARN_DIFF` or `B.set_differentiation`. |
| FR-02 | `ztlearn/autodiff/` provides a reverse-mode tape written against the backend: `Variable`, `record`, `backward`, `gradient`. |
| FR-03 | In `auto` mode every differentiable backend function accepts traced values and records its vector-Jacobian product; the network primitives are differentiated as single operations through their backward primitives. |
| FR-04 | In `auto` mode `train_on_batch` runs the existing forward code under a record, gets every trainable parameter's gradient from the tape, and calls no layer `backward` and no objective `backward`. |
| FR-05 | Every layer with a hand-written backward pass, every activation and every objective gives the same forward values in both modes and gradients that agree between the modes and with finite differences. |
| FR-06 | A layer that implements only `build`, `forward` and `parameters` trains in `auto` mode. |
| FR-07 | `manual` mode is unchanged in behaviour and has no added cost per backend call. |
| FR-08 | `predict`, `test_on_batch`, `evaluate` and the optimizer step record nothing; nothing of a record survives a training batch. |
| FR-09 | The test suites run in both modes; the short examples run in `auto` mode. |
| FR-10 | `benchmarks/cnn_batch.py` can run in either mode. The Sphinx docs describe the choice and the tape. Replacement text for `CLAUDE.md` is supplied, not applied. |

Out of scope: the PyTorch backend and `torch.autograd` (phase 7); higher-order derivatives;
forward mode; estimators of `ztlearn/ml` (hand-written gradients in both modes); notebooks;
the long examples; any speed target for `auto` mode.

## 3. Non-functional requirements

- **Speed.** Measured by the orchestrator, alternating with a scratch checkout of `aba47bc`,
  at least 3 rounds of 7 repeats, best minimum times: `manual` mode at most 1.10 times
  `aba47bc` at both sizes (finding if missed). `auto` mode is measured and reported; no limit.
- **Compatibility.** No public name or behaviour of `manual` mode changes. Version stays 2.0.0.
- **Dependencies.** None added.

## 4. Public interface

### 4.1 Selection

```python
B.get_differentiation()            # 'manual' in a fresh process
B.set_differentiation('auto')      # 'manual' or 'auto'; anything else raises ValueError naming both
```

- `ZTLEARN_DIFF` is read at import; unset or empty means `manual`; an unknown value makes
  `import ztlearn` raise `ValueError` naming the accepted values.
- `set_differentiation` and `get_differentiation` are attributes of `ztlearn.backend`, like
  `set_backend`. A model uses the mode that is active when `train_on_batch` is called. Users
  are told to choose before building a model; switching between two models in one process is
  supported and is what the tests do.
- In `manual` mode, for every name in the active backend's `__all__`, `getattr(B, name)` is
  the backend module's own function object (no wrapper).

### 4.2 `ztlearn.autodiff`

```python
from ztlearn import autodiff

x = autodiff.Variable(array)               # .value (backend array), .grad (None), .shape, .ndim
with autodiff.record():
    y = B.sum(B.tanh(x) * 2.0)             # Variable
autodiff.backward(y, [x])                  # sets x.grad, a plain backend array shaped like x.value

autodiff.gradient(fn)(a, b)                # gradients of scalar-valued fn at plain arrays a, b
```

- `Variable` supports `+ - * / @ **`, unary minus, their reflected forms with plain arrays and
  Python numbers, and read indexing with ints, slices, `None`, `...`, integer arrays and
  tuples of these. Each gives a `Variable`. Comparisons (`< <= > >= == !=`) give a plain
  boolean array. `float(v)`, `int(v)` and `bool(v)` raise `TypeError`.
- An operation records only inside `with autodiff.record():`. Outside it an operation on a
  `Variable` gives a `Variable` with no history.
- `record()` raises `RuntimeError` in `manual` mode (the message says to choose `auto`) and
  when a record is already open.
- `backward(output, targets)`: `targets` is a list of `Variable` and/or `Parameter` objects.
  - `output` must be a `Variable` produced in the most recent record and hold exactly one
    element, else `ValueError`.
  - For each `Variable` target and each `Parameter` target with `trainable` true, `.grad` is
    set to a plain backend array with the shape and dtype of its value: the gradient of
    `output`, or zeros when `output` does not depend on it.
  - A `Parameter` with `trainable` false is not traced and its `.grad` is left as it was.
  - A second `backward` on the same record raises `RuntimeError`. The record is released by
    `backward`, or when a new record is opened.
- For `Parameter` objects to be traced, the record must know them: `record(parameters)` takes
  an optional list of `Parameter`. Inside the block the forward code reads `p.value` as it
  does today and the result is traced; after the block `p.value` is the same plain array
  object as before the block, whether the block ended normally or with an exception.
- `gradient(fn)` returns a function. Called with plain arrays it returns the gradient with
  respect to each positional argument: one array for one argument, a tuple for several.
  `fn` must return a one-element result, else `ValueError`.
- `ztlearn.autodiff.__all__` is `['Variable', 'record', 'backward', 'gradient']`.

### 4.3 Backend functions with traced values (`auto` mode)

- An operation whose array arguments are all plain arrays returns what it returns in `manual`
  mode and records nothing.
- **Differentiable functions** return a `Variable` when an argument is a `Variable`. At least:
  `add`, `subtract`, `multiply`, `divide`, `exp`, `log`, `sqrt`, `square`, `abs`, `maximum`,
  `minimum`, `clip`, `where` (in its second and third arguments), `tanh`, `power`,
  `reciprocal`, `expm1`, `logaddexp`, `sum`, `mean`, `var`, `std`, `max`, `min`, `matmul`,
  `transpose`, `tensordot`, `reshape`, `concatenate`, `stack`, `repeat`, `pad`, `expand_dims`,
  `squeeze`, `index_update` (in its array and its values), `astype` to a float type, `copy`,
  `asarray`, and the forward primitives `conv2d_forward`, `max_pool2d_forward`,
  `avg_pool2d_forward`, `embedding_lookup` (in the weights). Also any other backend function
  that a forward pass of a layer, activation or objective calls on a value that depends on
  its inputs or parameters.
- **Information functions** given a `Variable` return what they return for its value, as a
  plain result: `shape`, `dtype`, `ndim`, `size`, `argmax`, `argmin`, `any`, `all`,
  `count_nonzero`, `nonzero`, `sign`, `zeros_like`, `ones_like`, `to_numpy`, `tolist`.
- Any other backend function given a `Variable` inside a record raises `NotImplementedError`
  whose message names the function. Nothing silently drops a gradient. The in-place-or-return
  functions given a `Variable` raise `TypeError`.
- `max`, `min`, `maximum`, `minimum`, `abs` and `clip` at ties or kinks use any valid
  subgradient; max pooling keeps the first-maximum rule of its backward primitive.

### 4.4 Training

- In `auto` mode `train_on_batch` gives every trainable parameter that the loss depends on its
  gradient from the tape, then calls `optimizer.step`, then clears the gradients, as in
  `manual` mode. It returns `(loss, acc)` as Python floats. No `Layer.backward`, no
  activation derivative method called by a hand-written backward pass, and no
  `objective.backward` is called.
- `test_on_batch`, `predict`, `evaluate`: no record is opened and no `Variable` is created.
- After `train_on_batch` returns or raises, every `p.value` is a plain array, no record is
  open, and no `Variable` created during the batch is still alive.
- `Layer.backward` of the base class raises `NotImplementedError` whose message names the
  layer class and mentions `auto`. Training such a layer in `manual` mode raises it; in
  `auto` mode it trains.
- Dropout masks, batch-normalisation buffers, the backend generator, `save_weights`,
  `load_weights` and the optimizer state behave the same in both modes.

### 4.5 Benchmark

`benchmarks/cnn_batch.py` gains `--diff {manual,auto}` (default `manual`), sets the mode
before building the model, and writes it in a `diff` field of its JSON.

## 5. Inputs, outputs and state changes

New process state: the mode, and the open record if any. No file or format changes. In
`manual` mode nothing observable changes.

## 6. Architectural constraints

- `ztlearn/autodiff/` imports no numpy; it is written against `B`. The rules of REFAC-003 to
  REFAC-005 stay (numpy only in the allowed places; no in-place write or `out=` outside the
  backend; no global-stream random call; no pickle).
- Outside `ztlearn/backend/` and `ztlearn/autodiff/`, only `ztlearn/dl/models/` may call
  `get_differentiation` or import `ztlearn.autodiff`. Layers, activations and objectives do
  not know the mode.
- Each vector-Jacobian product is defined in one table or registry inside
  `ztlearn/autodiff/` (one entry per backend function), not scattered through the layers.
- The hand-written `backward` methods are not removed, and not changed except where a forward
  pass must change to be traceable and its backward pass must follow.
- Code style of `CLAUDE.md`.

## 7. Affected components and dependencies

| Component | Change |
|---|---|
| `ztlearn/autodiff/**` (new) | tape, `Variable`, rules |
| `ztlearn/backend/__init__.py` | mode selection; dispatch in `auto` mode |
| `ztlearn/dl/models/trainer.py` | the `auto` branch of `train_on_batch` |
| `ztlearn/dl/layers/**`, `activations.py`, `objectives.py` | only where a forward pass is not traceable as written; base `Layer.backward` |
| `benchmarks/cnn_batch.py`, `docs/source/`, `docs/index.rst`, `README.rst` | option and docs |

Existing tests: `tests/unit` (321), REFAC-004 acceptance (1,284), REFAC-005 acceptance (202).

## 8. Edge cases and failure paths

- A model with frozen layers, and a stacked model whose second half is frozen (the GAN
  pattern): gradients reach the trainable part through the frozen part.
- A trainable parameter the loss does not depend on: zero gradient, and the optimizer steps it
  with zeros (in `manual` mode such a case cannot arise in `Sequential`).
- An exception raised inside a forward pass in `auto` mode.
- Recurrent layers: one record holds every timestep.
- Integer inputs (`Embedding`): not differentiated; the layer's input gradient does not exist
  in `auto` mode.
- float32 and float64: gradients keep the float type of the parameter.
- `B.where` with a traced condition: the condition is used as a plain boolean array.
- Broadcasting in every binary operation: the gradient is summed back to the input's shape.
- The same `Variable` used several times: its gradients add up.

## 9. Error handling requirements

Errors of section 4 are raised with the stated types; `record` restores parameter values on
any exit. No warning is suppressed.

## 10. Acceptance criteria

Tests are in `tests/acceptance/REFAC-006/`. Tests restore the mode, `floatx` and seed state
they change. Gradient comparisons run under float64. "Layer set L" is every layer class
exported by `ztlearn.dl.layers` that defines its own `backward`, built through `Sequential`
in the configurations REFAC-004's acceptance tests use. "Each activation / objective /
optimizer" means each name in the matching registry.

| ID | Criterion | Level | Test type |
|---|---|---|---|
| AC-01 | Fresh process: `B.get_differentiation() == 'manual'`; with `ZTLEARN_DIFF=auto` it is `'auto'`; with `ZTLEARN_DIFF=nope`, `import ztlearn` fails with `ValueError` naming `manual` and `auto`. `set_differentiation('nope')` raises `ValueError` and leaves the mode. | MANDATORY | acceptance |
| AC-02 | In `manual` mode `getattr(B, name) is getattr(numpy_backend, name)` for every name in `numpy_backend.__all__`; and `autodiff.record()` raises `RuntimeError` mentioning `auto`. | MANDATORY | acceptance |
| AC-03 | `Variable` contract of 4.2: attributes; every listed operator and reflected form gives a `Variable` with the value the plain arrays give; comparisons give plain boolean arrays; `float`, `int`, `bool` raise `TypeError`; operations outside a record give a `Variable`. | MANDATORY | acceptance |
| AC-04 | For each differentiable function named in 4.3 (primitives excepted), on random float64 inputs away from kinks, including broadcasting shapes, axis and keepdims variants where the function has them: the gradient from `record` and `backward` of `B.sum(f(...) * r)` (with `r` a fixed random array) agrees with central finite differences within `1e-6` absolute, for each differentiable argument. | MANDATORY | acceptance |
| AC-05 | For each forward primitive of 4.3 (convolution with strides (1, 1) and (2, 1), `'same'` and `'valid'` padding; max and average pooling; embedding lookup): tape gradients with respect to inputs, weights and bias agree with finite differences within `1e-6` and with the matching backward primitive within `1e-10`. | MANDATORY | acceptance |
| AC-06 | Operator and indexing gradients: each operator and each kind of read index of 4.2 agrees with finite differences within `1e-6`; a `Variable` used three times in one expression gets the sum of the three contributions. | MANDATORY | acceptance |
| AC-07 | `backward` contract of 4.2: non-scalar output, output from outside the record, second call, target not depended on (zeros of the right shape and dtype), frozen `Parameter` (grad untouched), float32 targets give float32 gradients. | MANDATORY | acceptance |
| AC-08 | `record(parameters)`: inside the block a forward pass through a `Dense` layer gives a `Variable`; after the block every `p.value` is the identical array object as before, also when the block raises; opening a record inside a record raises `RuntimeError`. | MANDATORY | acceptance |
| AC-09 | `gradient(fn)`: one argument gives an array, two give a tuple; values agree with finite differences for `fn(a, b) = B.sum(B.tanh(a @ b))`; non-scalar `fn` raises `ValueError`; the arguments are unchanged. | MANDATORY | acceptance |
| AC-10 | 4.3 dispatch in `auto` mode: plain arguments give a plain result of the same type and value as in `manual` mode and create no `Variable`; each information function given a `Variable` returns a plain result; `B.round` and `B.linalg_inv` given a `Variable` in a record raise `NotImplementedError` naming the function; `B.iadd` given a `Variable` raises `TypeError`. | MANDATORY | acceptance |
| AC-11 | For each activation: the tape gradient of `B.sum(forward(x) * r)` agrees within `1e-9` relative (plus `1e-12` absolute) with the hand-written `backward(x, r)` and within `1e-6` with finite differences, at points away from kinks. | MANDATORY | acceptance |
| AC-12 | For each objective: the tape gradient of `forward(predictions, targets)` with respect to `predictions` agrees within `1e-9` relative (plus `1e-12` absolute) with `backward(predictions, targets)` and within `1e-6` with finite differences. This holds for 2-D predictions `(batch, classes)` and, for every objective whose `forward` and `backward` accept them, for 3-D predictions `(batch, time, classes)`. | MANDATORY | acceptance |
| AC-13 | For each layer of L, with the same seed and inputs, `training = True`: the forward output under a record equals the plain forward output bit-for-bit; and for the scalar `B.sum(output * r)` the tape gradients of every parameter and of the input (where the input is a float array) agree with the hand-written `backward(r)` within `1e-9` relative (plus `1e-12` absolute) and with finite differences within `1e-5`. | MANDATORY | acceptance |
| AC-14 | Models (MLP with batch normalisation and dropout, CNN with batch normalisation and pooling, Embedding model, RNN, GRU, LSTM), float64, same `B.seed`: after one `train_on_batch` in each mode from identical initial weights, every parameter agrees within `1e-9` relative (plus `1e-9` absolute); after 10 batches the losses agree within `1e-6` relative. For the MLP this holds for each optimizer. | MANDATORY | acceptance |
| AC-15 | In `auto` mode during `train_on_batch` of each model of AC-14, with every layer's `backward`, every activation's `backward` and the objective's `backward` replaced by functions that raise: training succeeds and the loss after 20 batches on a fixed batch is lower than after the first. | MANDATORY | acceptance |
| AC-16 | In `auto` mode `predict`, `test_on_batch` and `evaluate` on each model of AC-14 construct no `Variable` (constructor counted) and return the same values, bit-for-bit, as in `manual` mode for the same weights. | MANDATORY | acceptance |
| AC-17 | After `train_on_batch` in `auto` mode, and after a `train_on_batch` whose forward pass raises (a layer patched to raise): every `p.value` is a plain backend array and the identical object as before for parameters without a gradient step; `gc.collect()` then leaves zero live `Variable` instances; a following `train_on_batch` works. | MANDATORY | acceptance |
| AC-18 | A user layer class with only `build`/`create_parameters`, `forward` and parameters (a scaled `tanh` dense layer written with `B`), inside a `Sequential`: in `auto` mode 30 batches lower the loss and its parameters change; in `manual` mode `train_on_batch` raises `NotImplementedError` naming the class and mentioning `auto`. | MANDATORY | acceptance |
| AC-19 | Frozen parts in `auto` mode: a model whose first layers are frozen leaves their values bit-for-bit unchanged while the others change; a stacked model (generator then frozen discriminator, different `layer_prefix`) gives the generator's parameters the same updates as `manual` mode within `1e-9` relative (plus `1e-9` absolute) and leaves the discriminator unchanged. | MANDATORY | acceptance |
| AC-20 | In `auto` mode under float32: every parameter stays float32 after 3 batches of each model of AC-14; loss and accuracy are Python floats. | MANDATORY | acceptance |
| AC-21 | In `auto` mode: `save_weights(p, optimizer = True)` after 3 batches, load into a fresh compiled model, 3 more batches: parameters bit-for-bit equal to 6 uninterrupted batches (MLP and CNN without dropout, `adam` and `sgd_momentum`). | MANDATORY | acceptance |
| AC-22 | Syntax-tree scan: no numpy import under `ztlearn/autodiff/`; outside `ztlearn/backend/`, `ztlearn/autodiff/` and `ztlearn/dl/models/`, no file under `ztlearn/` imports `ztlearn.autodiff` or references `get_differentiation` / `set_differentiation`; every class of L still defines `backward`. | MANDATORY | acceptance |
| AC-23 | Default mode, unchanged suites, run as subprocesses (`slow`): `tests/unit`, `tests/test_conv_pool.py`, `tests/acceptance/REFAC-004` and `tests/acceptance/REFAC-005` pass. `ztlearn.__version__` is `2.0.0`. | MANDATORY | acceptance |
| AC-24 | With `ZTLEARN_DIFF=auto` in the environment, run as subprocesses (`slow`): `tests/unit`, `tests/test_conv_pool.py` and `tests/acceptance/REFAC-005` pass. | MANDATORY | acceptance |
| AC-25 | With `ZTLEARN_DIFF=auto`, each of the 20 short example scripts that REFAC-004's carried slow test runs exits 0 (run from its directory, `MPLBACKEND=Agg`, one at a time), and `examples/digits/digits_cnn.py` prints a `Model Accuracy` of at least 97.00%. Marked `slow`. | MANDATORY | acceptance |
| AC-26 | `benchmarks/cnn_batch.py --size 8 --repeats 2 --warmup 1 --json <path>` writes `diff` `manual`; with `--diff auto`, `auto`; `--diff nope` exits 2; both run under `-W error::RuntimeWarning`. | MANDATORY | acceptance |
| AC-27 | `docs/source/` has a page that mentions `ZTLEARN_DIFF`, `set_differentiation`, `manual`, `auto`, `Variable`, `record`, `backward` and `gradient`, and it is linked from the docs index. | MANDATORY | acceptance |
| AC-28 | `ConvToeplitzMat` (no hand-written backward): its tape gradients agree with finite differences within `1e-5`. | OPTIONAL | acceptance |
| V-01 | Each vector-Jacobian product is defined once, in a table or registry under `ztlearn/autodiff/`; none lives in a layer, activation or objective. | MANDATORY | verifier reading |
| V-02 | Existing `backward` methods are unchanged except where the matching forward pass had to change to be traceable; each such change is listed and justified by the implementer and checked. No existing file under `tests/unit/` or `tests/acceptance/REFAC-004/`, `REFAC-005/` is changed. | MANDATORY | verifier reading |
| V-03 | `tests/acceptance/REFAC-004` was run with `ZTLEARN_DIFF=auto`; every failure is listed with its cause, and each is either a test that assumes `manual` mode by construction or is reported as a defect. | MANDATORY | verifier run |
| V-04 | The speed measurement of section 3 was made and is reported with its evidence file. | MANDATORY | orchestrator measurement |
| V-05 | `BatchNormalization` is differentiated in `auto` mode by tracing the operations of its forward pass. It is not a backend primitive: the backend has no batch-normalisation function and the rule table no batch-normalisation rule. | MANDATORY | verifier reading |

## 11. Testing strategy

- **Acceptance**: as above. The two modes check each other (AC-11 to AC-14, AC-19), and both
  are checked against finite differences, which is independent of both.
- **Unit**: implementers add unit tests per rule of the table and for the tape mechanics.
- **Regression**: unit suite and the REFAC-004 and REFAC-005 acceptance suites in the default
  mode (AC-23), and the parts of AC-24 in `auto` mode.
- **Why REFAC-004's suite is not mandatory in `auto` mode**: it contains tests built around
  the hand-written path (construction counts per batch, a read-only wrapper around backend
  functions). They may not hold under tracing for reasons that are not defects. V-03 makes
  the outcome visible instead of hiding it.
- **Not tested automatically**: V-01 to V-04; long examples; notebooks.

## 12. Security and privacy

N/A: numerical code with no new input formats, files, network access or personal data.

## 13. Risk assessment *(high risk only)*

Not high risk.

## 14. Rollback / recovery plan *(high risk only)*

Not high risk. One commit on its own branch above `aba47bc`; `manual` remains the default.

## 15. Assumptions and open questions

- Assumptions taken from the revised source spec's open decisions: ztlearn's own tape (no
  dependency); the existing forward code is traced (no second set of layers); `manual` is the
  default; estimators keep hand-written gradients; first derivatives only.
- Assumption: the standalone surface (`record`, `gradient`) needs `auto` mode, so that
  `manual` mode can use the backend's functions with no wrapper (AC-02).
- Assumption: `record(parameters)` is how parameters become traced; the source spec's sketch
  shows `record()` with no argument and leaves the mechanism open.
- Assumption: a float-valued backend function without a rule raises instead of cutting the
  gradient silently.
- Assumption: a trainable parameter the loss does not depend on gets a zero gradient.
- Assumption: no speed limit for `auto` mode; it is measured and reported.
- Assumption: the version stays 2.0.0.
- Interpretations made by the acceptance tests (recorded before Gate A):
  - Layer set L excludes `ConvToeplitzMat`, whose `backward` only raises; AC-28 covers it.
    The layers of AC-13 are built directly with `layer.build(shape)`, not through
    `Sequential`, in the configurations of REFAC-004's carried table plus configurations for
    Activation, Dropout, Flatten, Reshape, UpSampling2D and the two pooling layers. The input
    gradient is not compared for `Embedding`.
  - `gradient(fn)` in `manual` mode raises `RuntimeError`, as `record` does.
  - AC-04 has 156 cases; inputs stay at least 0.1 from kinks. Ties are tested separately and
    only for validity of the subgradient.
  - AC-10 and AC-16 count calls of `Variable.__init__`; AC-17 counts live instances through
    `gc.get_objects()` after catching the exception without keeping its traceback.
  - AC-14 also compares batch-normalisation buffers, the backend generator's next draw and the
    optimizer state between the modes (section 4.4); buffers must be plain arrays.
  - AC-15: the 20th loss on a fixed batch is below the 1st.
  - AC-16 "same weights": two models built from one seed and trained 2 batches in `manual`.
  - AC-19's "parameter the loss does not depend on" is an extra parameter added to a `Dense`
    layer with `add_parameter`; with `sgd` its value must not change.
  - AC-25's 20 scripts are the 17 listed in REFAC-004's carried slow test plus the 3 under
    `examples/sequences/`.
  - AC-26: the `diff` field may be at the top level of the JSON or in its first result.
  - Not specified and not tested: a `Variable` passed as the condition of `B.where`;
    `backward` given a plain array as output; `Variable` built from an integer array.
- Amendment after the first implementation (approved by the human on 2026-12-12, re-locked):
  - AC-14 and AC-19 compared parameters after an optimizer step with an absolute tolerance of
    `1e-12`. A gradient that is zero in theory comes out of a traced batch normalisation as
    rounding noise near `1e-17`, and Adam's division turns that into a difference of about
    `5e-11` in the parameter. The implementation had been bent to pass (batch normalisation
    made a backend primitive). The absolute tolerance is now `1e-9`, the primitive is removed
    and V-05 is added. The requirement was never "bit-level agreement of a step"; the per-layer
    gradient comparison (AC-13) keeps its tolerance.
  - AC-12 now also covers 3-D predictions. The first implementation showed that the loss value
    of the objectives disagreed with their own derivative for 3-D predictions by a constant
    factor, so the two modes trained recurrent models differently. Each objective's `forward`
    is corrected to be the function its `backward` differentiates. In `manual` mode this
    changes only the reported loss value for 3-D predictions; gradients are unchanged. Each
    correction has a regression test that is shown failing first.
  - Second correction of the tests, same cause: two more comparisons in the AC-14 tests still
    used `1e-12` absolute after the first correction. The per-optimizer one-batch parameter
    comparison is the comparison AC-14 already states with `1e-9` absolute. The comparison of
    optimizer state between the modes after training (an addition of the test author under
    section 4.4, see the interpretations above) had no stated tolerance; it is `1e-9`
    relative plus `1e-9` absolute, because Adam's moments carry the same rounding noise
    (observed: `1.3e-11`). Buffers and the generator's next draw keep their comparison.
  - The 3-D case of AC-12 covers every objective except the hinge loss (`svm`, `hinge`,
    `hinge_loss`), whose loss and derivative index the batch axis and take the class along
    axis 1, so it is defined for 2-D predictions only. It is tested with predictions of
    shape (4, 3, 5).
- Proof assumption: none. No criterion is `formal` or `eval`.

## 16. Approvals

| Gate | By | Date | Notes |
|---|---|---|---|
| A: spec + acceptance tests locked | | | via `scripts/lock-acceptance.sh` |
| B: human acceptance (if required) | | | Not required (medium risk) |

## 17. Traceability (filled during delivery)

| Req | AC | Implementation files | Tests | Evidence log | Verdict |
|---|---|---|---|---|---|
| FR-01 | AC-01, AC-02 | | | | |
| FR-02 | AC-03, AC-06 to AC-09 | | | | |
| FR-03 | AC-04, AC-05, AC-10, V-01 | | | | |
| FR-04 | AC-14, AC-15, AC-19, AC-20 | | | | |
| FR-05 | AC-11 to AC-14, AC-28 | | | | |
| FR-06 | AC-18 | | | | |
| FR-07 | AC-02, AC-23, V-02, V-04 | | | | |
| FR-08 | AC-16, AC-17 | | | | |
| FR-09 | AC-21, AC-24, AC-25, V-03 | | | | |
| FR-10 | AC-22, AC-26, AC-27 | | | | |
