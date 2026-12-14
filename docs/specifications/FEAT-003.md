# FEAT-003: GELU and SiLU activations, last-axis LayerNormalization and RMSNorm

| Field | Value |
|---|---|
| Task ID | FEAT-003 |
| Risk class | medium |
| Created | 2026-12-14 |
| Status | DRAFT |
| Source | Human request of 2026-12-13 (LLM building blocks as layers), step 2 of the plan, second half. The first half was FEAT-002. |
| Builds on | commit `97c1770` (branch `feat-002-backend-functions`) |

## 1. Problem statement

A transformer block needs two things the library does not have.

- **Activations.** The feed-forward part of a transformer uses GELU (GPT, BERT) or SiLU
  (also called swish; used in gated feed-forward variants). The registry has neither.
- **Normalisation over the last axis.** A transformer normalises each token vector, that is
  the last axis of a `(batch, time, features)` array, with one gain and one bias per feature.
  The existing `LayerNormalization1D` cannot do this: its `gamma` and `beta` have the full
  input shape, its `backward` sums parameter gradients over axis 0 only (wrong for a 3-D
  input), and it divides by `std + eps`. Newer models use RMSNorm, which the library lacks.

This task adds the activations `gelu` and `silu`, and the layers `LayerNormalization` and
`RMSNorm`. It adds nothing that uses them (no feed-forward layer, no transformer block).

## 2. Functional requirements

| ID | Requirement |
|---|---|
| FR-01 | The activation registry has `gelu` (class `GELU`, the exact form `x * Phi(x)`), `silu` (class `SiLU`, `x * sigmoid(x)`) and `swish`, a second name for `SiLU`. They work wherever an activation name is accepted: `Activation('gelu')`, `Dense(n, activation = 'gelu')`, in `Stack` and `Residual`, and as the activation of a recurrent layer. |
| FR-02 | Both are elementwise activations with a hand-written `derivative`, so they work in `manual` mode; in `auto` mode their forward code is traced. |
| FR-03 | `LayerNormalization(eps = 1e-5)` normalises over the last axis of an input of any rank from 2 (batch, features) upwards, with `gamma` and `beta` of shape `(features,)`, as section 4 defines. |
| FR-04 | `RMSNorm(eps = 1e-6)` scales by the root mean square over the last axis, with `gamma` of shape `(features,)` and no bias, as section 4 defines. |
| FR-05 | Both layers have a hand-written `backward` (`manual` mode) and train in `auto` mode, on the numpy and on the torch backend, with the same results on both from the same weights. |
| FR-06 | Both layers are exported from `ztlearn.dl.layers`, work as a layer of `Sequential` and as a child of `Stack` and `Residual`, are saved and loaded by `save_weights` / `load_weights`, and obey the `trainable` setter. |
| FR-07 | The docs name the new activations and layers; each new class has a docstring with its equation and a reference to its paper, in the style of the existing classes. |
| FR-08 | Nothing else changes: `LayerNormalization1D`, every other layer, activation and backend function behave as before. No backend function is added. |

Out of scope: a feed-forward layer, attention, a transformer block; the tanh approximation of
GELU; options on the layers (no bias switch, no choice of axes); removing or changing
`LayerNormalization1D`; GPU.

## 3. Non-functional requirements

- **Compatibility.** Existing names and behaviour stay. Both backend `__all__` lists are
  unchanged (119 names). Version stays 2.0.0.
- **Accuracy.** float64 forward values within `1e-12` of the reference; float32 within `1e-5`.
- **Numerical safety.** `gelu` and `silu` give finite values and raise no floating-point
  warning for inputs from -1000 to 1000. Both layers give finite outputs and gradients for an
  all-zero input row and for a constant row.
- **Float type.** Activations and layers keep float32 and float64 inputs' dtype; layer
  parameters follow `B.floatx()`.
- **Speed.** `benchmarks/cnn_batch.py` and `benchmarks/rnn_batch.py` (numpy, `manual`, 4
  threads): at most 1.05 times the time at `97c1770` (orchestrator measurement).
- **Import rules.** As before: no numpy or torch import outside the backend, no in-place
  write outside the backend, nothing under `ztlearn/dl/` asks for the backend or the mode.

## 4. Public interface

### Activations (`ztlearn/activations.py`)

```text
'gelu'            GELU    f(x) = x * Phi(x),  Phi(x) = (1 + erf(x / sqrt(2))) / 2
                          f'(x) = Phi(x) + x * exp(-x^2 / 2) / sqrt(2 * pi)
'silu', 'swish'   SiLU    f(x) = x * s(x),    s(x) = 1 / (1 + exp(-x))
                          f'(x) = s(x) * (1 + x * (1 - s(x)))
```

Each class follows the existing pattern: `__init__(self, activation_dict)`,
`activation(input_signal)`, `derivative(input_signal)`, `activation_name`. Neither defines
`backward` or `derivative_from_output`, so `ActivationFunction.is_elementwise` is true for
both. `ActivationFunction('swish').name` is `'SiLU'`. `SiLU` uses a sigmoid that does not
overflow for large negative inputs.

### Layers (`ztlearn/dl/layers/normalization.py`)

`x` has shape `(N, ..., D)`; means are over the last axis, with the axis kept.

```text
LayerNormalization(eps = 1e-5)
    mu = mean(x), v = mean((x - mu)^2), s = sqrt(v + eps), n = (x - mu) / s
    forward:  y = gamma * n + beta                    gamma (D,) starts at 1, beta (D,) at 0
    backward: dn = g * gamma
              gamma.grad = sum of g * n over every axis but the last;  beta.grad = the same sum of g
              returns (dn - mean(dn) - n * mean(dn * n)) / s

RMSNorm(eps = 1e-6)
    r = sqrt(mean(x^2) + eps), n = x / r
    forward:  y = gamma * n                           gamma (D,) starts at 1; no beta
    backward: dn = g * gamma
              gamma.grad = sum of g * n over every axis but the last
              returns (dn - n * mean(dn * n)) / r
```

- `eps` is inside the square root in both layers (unlike `LayerNormalization1D`).
- `output_shape` is `input_shape`. `input_shape` (without the batch axis) may have any length
  from 1; the parameters have shape `(input_shape[-1],)` and are named `<layer.name>/gamma`
  and `<layer.name>/beta`.
- `training` does not change the result; neither layer has buffers.
- When the layer is not trainable, `backward` still returns the input gradient and sets no
  parameter gradient, as `BatchNormalization` does.
- `eps` must be a number greater than 0; otherwise the constructor raises `ValueError`.

## 5. Inputs, outputs and state changes

| Input | Expected output |
|---|---|
| `ActivationFunction('gelu').forward([-1.0, 0.0, 1.0])` | `[-0.15865525393145707, 0.0, 0.8413447460685429]` |
| `ActivationFunction('silu').forward([-1.0, 0.0, 1.0])` | `[-0.2689414213699951, 0.0, 0.7310585786300049]` |
| `ActivationFunction('swish')` | the same class and values as `'silu'` |
| `LayerNormalization()` built with `input_shape = (5, 8)` | `gamma` and `beta` of shape `(8,)`; `output_shape == (5, 8)` |
| `LayerNormalization` forward on `[[1., 2., 3., 4.]]`, fresh weights | `[[-1.3416, -0.4472, 0.4472, 1.3416]]` to 4 places |
| `RMSNorm` forward on `[[3., 4.]]`, fresh weights | `[[0.8485, 1.1314]]` to 4 places (`r = sqrt(12.5)`) |
| `RMSNorm()` built with `input_shape = (8,)` | one parameter, `gamma` of shape `(8,)` |

State: only the layers' parameters. Weight files gain entries only for models that use the
new layers; the file format is unchanged.

## 6. Architectural constraints

- Files that may change: `ztlearn/activations.py`, `ztlearn/dl/layers/normalization.py`,
  `ztlearn/dl/layers/__init__.py`, `docs/source/ztlearn.dl.layers.rst` and other `.rst` files
  under `docs/source/` that list activations or layers, `CLAUDE.md` (only if a stated fact
  becomes wrong), `tests/unit/NUMPY_ONLY.md` (a row for each new unit test that uses the
  `numpy_only` fixture; a locked REFAC-009 test requires it), new unit, integration and
  regression tests. Any other library file only with a reason in the implementation report.
- No file under `ztlearn/backend/` or `ztlearn/autodiff/` changes: the code is written from
  existing backend functions (`erf`, `exp`, `sqrt`, `mean`, `sum`, `where`, ...), which the
  tape already traces.
- The layers follow the layer contract of `layers/base.py` (`create_parameters`,
  `add_parameter`, `forward`, `backward`, `output_shape`).
- No test file under `tests/unit/` contains the text `skip` or `xfail`. No existing test file
  changes other than those of section 7.
- Code style of `CLAUDE.md`.

## 7. Changes to locked tests of earlier tasks

New registry names and new exported layer classes contradict four locked files as they
stand. The human's lock of this task and re-lock of each suite below is the approval of
these changes; the acceptance-test author makes them before Gate A, and nothing else in
those suites changes.

| Suite and file | Why it breaks | Change |
|---|---|---|
| REFAC-004 `tests/acceptance/REFAC-004/test_float_type.py` | `test_ac05_every_exported_layer_class_has_a_case` requires a float32 case for every exported layer class. | Add one case each for `LayerNormalization` and `RMSNorm` to `layer_cases()`, in its existing style. |
| REFAC-006 `tests/acceptance/REFAC-006/a6common.py` | `test_ac13_layer_set_has_a_configuration_for_every_layer` requires a configuration for every exported layer class with its own `backward`. | Add one configuration each to `layer_cases()`. The two classes are looked up when a case is built (a small helper inserted in `layer_cases()`), not added to the existing import statement, so no existing line changes. |
| REFAC-006 `tests/acceptance/REFAC-006/test_components.py` | `test_ac11_registry_is_covered` requires the activation registry to equal a fixed set of 11 names. | Add `'gelu'`, `'silu'`, `'swish'` to the parametrised list of `test_ac11_activation_tape_matches_backward_and_finite_differences` and to the guard's set, so the three names get that test. |
| REFAC-008 `tests/acceptance/REFAC-008/test_components.py` | `test_ac11_guard_the_registries_are_covered` requires the registry to equal `ACT_NAMES`. | Add the three names to `ACT_NAMES`, so they get the numpy-against-torch and the autograd tests that use it. |

No existing case, assertion or tolerance changes. Before Gate A the acceptance-test author
also searches every acceptance suite (REFAC-004 to REFAC-010, FEAT-001, FEAT-002) for any
other test that reacts to new activation names, new activation classes, new exported layer
classes or new names in `ztlearn/dl/layers/normalization.py`, and reports each one; a
further change needs the human's approval and is added to this table.

## 8. Edge cases and failure paths

- Activations: 0, small and large magnitudes (±1e-8, ±40, ±1000), float32 and float64, 2-D,
  3-D and 4-D inputs, an empty array; the minimum of `gelu` (near x = -0.7518) and of `silu`
  (near x = -1.2785), where the derivative changes sign.
- Layers: input ranks 2, 3 and 4; `D = 1` (LayerNormalization gives `beta`; RMSNorm gives
  `gamma * x / sqrt(x^2 + eps)`); batch of 1; an all-zero row; a constant row; very large and
  very small values (1e6, 1e-6); `gamma` and `beta` different from their starting values.
- Scale behaviour: LayerNormalization's `n` is unchanged by adding a constant to a row and
  (up to `eps`) by scaling it; RMSNorm's `n` is unchanged (up to `eps`) by scaling only.
- A frozen layer (`trainable = False`): input gradient returned, no parameter gradient, the
  optimizer leaves its values alone.
- The same layer object used after a rebuild with another feature size: parameters take the
  new shape.
- Inside `Residual` and `Stack`, at the first position (with `input_shape`) and later ones.
- `eps` of 0, negative, or not a number: `ValueError`.

## 9. Error handling requirements

`LayerNormalization(eps = e)` and `RMSNorm(eps = e)` raise `ValueError` when `e` is not a
number greater than 0 (a bool is not accepted). An unknown activation name raises as before,
and its message lists the new names. No other new error.

## 10. Acceptance criteria

Tests are in `tests/acceptance/FEAT-003/`. Expected values come from the definitions of
section 4, computed by the tests with Python's `math` module and plain Python loops, not from
the library and not from torch's functions of the same name alone.

| ID | Criterion | Level | Test type |
|---|---|---|---|
| AC-01 | Registry: `gelu`, `silu` and `swish` are in `ActivationFunction._functions`; the classes are `GELU` and `SiLU`; `swish` is `SiLU`; the 11 earlier names are still there with their classes; `is_elementwise` is true for the three; neither class defines `backward` or `derivative_from_output`. | MANDATORY | acceptance |
| AC-02 | Activation values: `forward` against `math.erf` / `math.exp` references on a grid of 2,001 points in [-10, 10] and the points of section 8, within `1e-12` (float64) and `1e-5` (float32); the values of section 5; dtype and shape kept for 2-D, 3-D, 4-D and empty inputs; finite and warning-free on [-1000, 1000]. | MANDATORY | acceptance |
| AC-03 | Activation derivatives (float64): `backward(x, g)` equals `g` times the closed form of section 4 within `1e-12`, and agrees with central differences within `1e-6`, including around both minima. | MANDATORY | acceptance |
| AC-04 | Activations in `auto` mode and on torch: the tape gradient equals the hand-written one within `1e-9`; on torch, forward and backward equal numpy's within `1e-12` (float64) and the `torch.autograd` gradient equals the hand-written one within `1e-9`. | MANDATORY | acceptance |
| AC-05 | Activations in use: `Activation('gelu')`, `Dense(4, activation = 'silu')`, a `Stack` child with `activation = 'gelu'`, and `RNN`, `GRU` and `LSTM` with `activation = 'gelu'` build and give, in `manual` mode, parameter gradients within `1e-5` of central differences of the loss (float64); the same models give the same gradients in `auto` mode within `1e-8` (RNN compared without truncation). | MANDATORY | acceptance |
| AC-06 | Layer structure: both classes are exported from `ztlearn.dl.layers` and are `Layer` subclasses; constructor defaults are those of section 4 (`inspect.signature`); parameter names, shapes, starting values and dtype (`B.floatx()`) for input shapes `(8,)`, `(5, 8)` and `(2, 5, 8)`; `output_shape`; `RMSNorm` has exactly one parameter; `buffers()` is empty; a rebuild with another feature size gives the new shapes; the `eps` errors of section 9. | MANDATORY | acceptance |
| AC-07 | Layer forward: equals a Python-loop reference within `1e-12` (float64) and `1e-5` (float32) for ranks 2, 3 and 4, with starting and with random `gamma` / `beta`, for every case of section 8; the values of section 5; the same result for `training = True` and `False`; the scale behaviour of section 8; the input is not modified. | MANDATORY | acceptance |
| AC-08 | Layer backward (`manual`, float64): for ranks 2, 3 and 4 and random `gamma` / `beta`, the returned gradient and each parameter gradient of `sum(forward(x) * R)` agree with central differences within `1e-6` and equal the closed forms of section 4 within `1e-10`; finite for the all-zero and the constant row; frozen layer as section 8. | MANDATORY | acceptance |
| AC-09 | Layers in `auto` mode and on torch: from the same weights, the tape engine's gradients equal the manual engine's within `1e-8`; on torch, forward, manual gradients and `auto` gradients equal numpy's within `1e-8` (float64) and `1e-4` (float32). No hand-written `backward` is called in `auto` mode. | MANDATORY | acceptance |
| AC-10 | In a model: (A) a `Sequential` of `Embedding`, `Flatten`, `Residual(LayerNormalization, Dense(activation = 'gelu'), Dense)`, `RMSNorm` and an output layer, and (B) a `Sequential` that applies `LayerNormalization` and `RMSNorm` inside a `Residual` to the 3-D output of `Embedding`, without `Dense`. Each compiles with unique parameter names of the expected form, lowers its loss over 30 batches of a fixed small task in each of the four configurations, and after `save_weights` / `load_weights` into a fresh model gives identical predictions. Weight files written on one backend load on the other. | MANDATORY | acceptance |
| AC-11 | Float type: under `floatx` float32, parameters, forward results and gradients of both layers and both activations are float32; under float64 they are float64. | MANDATORY | acceptance |
| AC-12 | Static and docs: the files under `docs/source/` name `LayerNormalization`, `RMSNorm`, `GELU` and `SiLU`; each of the four classes has a docstring that contains a reference line with a URL; no file under `ztlearn/backend/` or `ztlearn/autodiff/` differs from `97c1770` (stored digests); both backend `__all__` lists equal the lists stored at `97c1770`; `ztlearn/activations.py` and `ztlearn/dl/layers/normalization.py` import neither numpy nor torch and contain no in-place write; `LayerNormalization1D` gives bit-identical forward and backward results to values stored at `97c1770`. | MANDATORY | acceptance |
| AC-13 | The changed locked tests (section 7): each of the four guards passes; the REFAC-006 and REFAC-008 activation tests are collected for `gelu`, `silu` and `swish`; no existing line of the four files was removed or altered (checked against digests of their content at `97c1770`). | MANDATORY | acceptance |
| AC-14 | Suites (`slow`): `tests/unit` and `tests/regression` pass in the four configurations (numpy and torch, `manual` and `auto`); `tests/integration` and `tests/test_conv_pool.py` pass; `tests/acceptance/FEAT-002` passes in the default configuration (it runs FEAT-001 and, through it, the earlier suites). | MANDATORY | acceptance |
| V-01 | Speed limits of section 3, with the evidence files. | MANDATORY | orchestrator measurement |
| V-02 | Changes are confined to the files of section 6; no existing test file changed other than the four of section 7, and those changed only as section 7 says. | MANDATORY | verifier reading |
| V-03 | The docstrings give the equations of section 4 and cite Hendrycks and Gimpel 2016 (GELU), Elfwing et al. 2017 or Ramachandran et al. 2017 (SiLU / swish), Ba et al. 2016 (layer normalisation) and Zhang and Sennrich 2019 (RMSNorm). | OPTIONAL | verifier reading |

## 11. Testing strategy

- **Acceptance**: values against references the tests compute themselves (AC-02, AC-07),
  gradients against central differences and closed forms (AC-03, AC-08), agreement between
  modes and backends (AC-04, AC-09), use inside models (AC-05, AC-10).
- **Unit** (implementer): activations and layers on the numpy backend.
- **Integration** (implementer): torch-specific behaviour.
- **Regression**: all earlier suites (AC-14).
- **Not tested automatically**: V-01, V-02, V-03.
- No criterion is `formal` or `eval`.

## 12. Security and privacy

N/A: array maths only; no I/O beyond the existing weight files, whose format is unchanged.

## 13. Risk assessment *(high risk only)*

Not high risk.

## 14. Rollback / recovery plan *(high risk only)*

Not high risk. One commit on its own branch.

## 15. Assumptions and open questions

- Assumption: `gelu` is the exact form with `erf`, not the tanh approximation of the
  original GPT-2 code. The exact form is the definition in the paper and the default
  elsewhere; the difference matters only when loading GPT-2 weights, which is not planned.
- Assumption: `swish` is offered as a second name for `silu` (with the fixed factor 1; the
  trainable-beta swish is not offered).
- Assumption: the new layer is a new class named `LayerNormalization`;
  `LayerNormalization1D` is kept unchanged because locked tests and examples use it. The
  two differ in parameter shape and in where `eps` sits, so they give different numbers.
- Assumption: `eps` defaults are `1e-5` (LayerNormalization) and `1e-6` (RMSNorm), the usual
  values; the layers take no other option.
- Assumption: parameter gradients are sums over every axis but the last, like
  `BatchNormalization` sums over its reduced axes; the objective supplies the mean over the
  batch.
- Assumption: `eps` validation is new behaviour for these two layers only; the existing
  normalisation layers do not validate and are not changed.
- Human decision of 2026-12-14 ("all accepted"): the exact form of GELU, `swish` as a second
  name for `silu`, the new class `LayerNormalization` with `LayerNormalization1D` left
  untouched, `eps` inside the square root and validated, no options on the layers, and the
  four locked-file additions of section 7 are accepted as written. The assumptions above
  that cover them are decisions.
- Finding (2026-12-14): `Dense` accepts 2-D input only (it reads `input_shape[0]` and
  transposes the whole array in `backward`). AC-10 was therefore reworded before Gate A:
  model A flattens the embedding before the `Dense`-based `Residual`; model B covers the new
  layers on 3-D input without `Dense`. A `Dense` over the last axis of a 3-D input is needed
  by the feed-forward layer of a later task and is not part of this one.
- Result of the search of section 7: no locked file other than the four needs a change.
- Interpretations made by the acceptance tests (recorded before Gate A):
  - Activation inputs of section 5 are float64 arrays; the existing activations do not
    accept Python lists either.
  - Constructors: `eps` with the stated default, and no argument other than `eps` and,
    optionally, `input_shape`. Layers are built with `layer.build(shape)`.
  - `eps` rejected: 0, negatives, NaN, strings, `None`, lists, `True` and `False`. Accepted:
    integers and floats greater than 0. `inf` is not tested.
  - Tolerances: AC-02 float32 is `1e-5` absolute; the activation values of section 5 are
    tested to `1e-12`; the "4 places" layer values to `5e-5`.
  - AC-08: central differences are not applied to the all-zero and the constant row (the
    curvature there puts `1e-6` out of reach of a correct implementation); those rows are
    checked against the closed forms within `1e-10` and for finiteness.
  - Added beyond the spec: activation derivatives must be finite on [-1000, 1000].
  - AC-05 and the gradient part of AC-10 run on numpy; torch is covered by AC-04, AC-09 and
    the training and file parts of AC-10. The `RNN` of AC-05 uses `bptt_truncate = 10`,
    longer than its sequence.
  - Dtype: tested where `floatx` and the input dtype match; mixed cases are not tested for
    the layers.
  - Parameter gradients taken through an engine are compared after scaling by the batch
    size, because the engine takes the mean.
  - AC-12: the docs check needs the whole words `LayerNormalization`, `RMSNorm`, `GELU` and
    `SiLU` in the `.rst` files (`LayerNormalization1D` and an `automodule` line do not
    count); a docstring needs a line with a URL and the word "reference"; the digests cover
    every non-bytecode file under `ztlearn/backend/` and `ztlearn/autodiff/`; the `__all__`
    lists must equal the stored ones, order included.
  - AC-13: per-line digests of the four files at `97c1770`; inserted lines pass, a removed or
    altered line fails, except the two lines of REFAC-006 `test_components.py` to which the
    three names are appended.
  - AC-14: `tests/acceptance/FEAT-002` is run with its slow tests, so FEAT-001 and the
    earlier suites run too.
- Constraints found by the search (no test change needed; the implementation must respect
  them):
  - Locked scans over `ztlearn/` outside the backend: no `.T`; no array method calls such as
    `.sum()`, `.mean()`, `.copy()`, `.reshape()`, `.astype()`; no `out=`; no augmented
    assignment to a subscript; no numpy or torch import; no `get_backend`, `set_backend` or
    `get_differentiation`; no `autodiff` import under `ztlearn/dl/`; layer files do not
    mention `OptimizationFunction`.
  - Locked tests that run over the whole activation registry apply to the new names
    automatically: REFAC-004 `test_ac03_activation_keeps_float_type` (no upcast of float32)
    and the carried REFAC-002 finite-difference test.
  - New docs text must not contain removed names such as `pass_forward` or
    `weight_optimizer`.
  - `tests/unit/NUMPY_ONLY.md` needs a row for every new unit test that uses `numpy_only`.
- Check before Gate A (orchestrator, no evidence log, not part of the delivery): the suite
  was run against a throw-away reference implementation in a scratch copy of `97c1770`,
  deleted afterwards. Quick sets: FEAT-003 `526 passed, 9 deselected`; REFAC-004
  `1267 passed, 36 deselected`; REFAC-006 `541 passed, 31 deselected`; REFAC-008
  `5835 passed, 229 skipped, 37 deselected`. The 9 slow FEAT-003 tests: the 3 of AC-13 ran
  and passed; the 6 of AC-14 were not executed.
- Proof assumption: none.

## 16. Approvals

| Gate | By | Date | Notes |
|---|---|---|---|
| A: spec + acceptance tests locked | | | via `scripts/lock-acceptance.sh FEAT-003`; includes section 7 (re-locks of REFAC-004, REFAC-006 and REFAC-008) |
| B: human acceptance (if required) | | | Not required (medium risk) |

## 17. Traceability (filled during delivery)

| Req | AC | Implementation files | Tests | Evidence log | Verdict |
|---|---|---|---|---|---|
| FR-01 | AC-01, AC-02, AC-05 | | | | |
| FR-02 | AC-03, AC-04 | | | | |
| FR-03 | AC-06, AC-07 | | | | |
| FR-04 | AC-06, AC-07 | | | | |
| FR-05 | AC-08, AC-09 | | | | |
| FR-06 | AC-06, AC-10, AC-11 | | | | |
| FR-07 | AC-12, V-03 | | | | |
| FR-08 | AC-12 to AC-14 | | | | |
