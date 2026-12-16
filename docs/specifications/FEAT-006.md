# FEAT-006: FeedForward, TransformerBlock and positional layers

| Field | Value |
|---|---|
| Task ID | FEAT-006 |
| Risk class | medium |
| Created | 2026-12-16 |
| Status | DRAFT |
| Source | Human request of 2026-12-13 (LLM building blocks as layers), step 5 of the plan, first of three tasks. |
| Builds on | commit `69cd74e` (branch `feat-005-attention`) |

## 1. Problem statement

FEAT-005 added self-attention. A transformer needs three more pieces before a model can be
assembled from named layers:

- the position-wise feed-forward network that follows attention;
- the block that joins normalisation, attention, the feed-forward network and the two
  residual connections;
- position information: attention alone cannot tell the order of its inputs.

Today a user has to build these by hand from `Residual`, `LayerNormalization`,
`MultiHeadAttention` and two `Dense` layers, and has no way to add positions at all. This
task adds four layers: `FeedForward`, `TransformerBlock`, `PositionalEmbedding` (learned)
and `PositionalEncoding` (sinusoidal, no parameters). The `GPT` model, `generate` and the
tokenizer follow in FEAT-007, the Shakespeare example in FEAT-008.

## 2. Functional requirements

| ID | Requirement |
|---|---|
| FR-01 | `FeedForward(units = None, activation = 'gelu')`: `Dense(units)`, an activation, `Dense(D)` over the last axis, as section 4 defines. |
| FR-02 | `TransformerBlock(num_heads, units = None, activation = 'gelu', dropout = 0.0, causal = False, normalization = 'layer')`: a pre-norm transformer block on `(N, T, D)` input, as section 4 defines. |
| FR-03 | `PositionalEmbedding(max_length = None)`: adds a learned vector per position to `(N, T, D)` input. |
| FR-04 | `PositionalEncoding()`: adds the fixed sinusoidal encoding of section 4 to `(N, T, D)` input; it has no parameters. |
| FR-05 | All four layers have a hand-written `backward` (`manual` mode) and train in `auto` mode, on the numpy and on the torch backend, with the same results on both from the same weights. |
| FR-06 | `FeedForward`, `TransformerBlock` and `PositionalEncoding` accept any sequence length from 1; `PositionalEmbedding` any length from 1 to `max_length`. |
| FR-07 | With `causal = True` the output of `TransformerBlock` at position `t` does not depend on the input after `t`. `block.attention_weights` gives the attention weights of the last forward pass. |
| FR-08 | The four layers are exported from `ztlearn.dl.layers`, live in a new package `ztlearn/dl/layers/transformer/`, work in `Sequential`, `Stack` and `Residual`, are saved, loaded and frozen like other layers, and pass the model's `init_method` to their sublayers. |
| FR-09 | The docs describe the layers; each class has a docstring with its equations and a reference. |
| FR-10 | Nothing else changes. No existing library file changes except the export list `ztlearn/dl/layers/__init__.py`. No backend function is added. |

Out of scope: the `GPT` model, `generate`, the tokenizer and the example (FEAT-007,
FEAT-008); a post-norm block; dropout on the attention weights; cross-attention; a custom
feed-forward layer inside the block (step 6, `MixtureOfExperts`); rotary positions (step 6);
a token-plus-position embedding in one layer; weight tying; a key-value cache.

## 3. Non-functional requirements

- **Compatibility.** Existing names and behaviour stay; both backend `__all__` lists are
  unchanged. Version stays 2.0.0.
- **Accuracy.** float64 forward values within `1e-10` of the reference; float32 within `1e-4`.
- **Numerical safety.** Finite outputs and gradients, and no floating-point warning, for
  inputs scaled by 1,000 and for a sequence of length 1.
- **Float type.** float32 in, float32 out; parameters follow `B.floatx()`; the sinusoidal
  table has the float type of the input.
- **Speed.** No speed criterion: no existing library file other than the export list changes
  (FR-10, checked by stored digests in AC-14), so no existing code path can become slower.
- **Import rules.** As before.

## 4. Public interface

All four classes are in `ztlearn/dl/layers/transformer/` and exported from
`ztlearn.dl.layers`. `x` has shape `(N, T, D)`; `input_shape` is `(T, D)` and fixes `D`.

### FeedForward

```text
FeedForward(units = None, activation = 'gelu')           u = units, or 4 * D when units is None
    y = output(activation(hidden(x)))                    hidden: Dense(u), output: Dense(D)
    output_shape = input_shape
```

- Sublayers, built with `build_sublayer`: `hidden` (`Dense(u)`), `activation` (an
  `Activation` layer of the given name), `output` (`Dense(D)`). Parameters:
  `<name>/hidden/weights` `(D, u)`, `<name>/hidden/bias` `(1, u)`, `<name>/output/weights`
  `(u, D)`, `<name>/output/bias` `(1, D)`.
- It works on the last axis of an input of any rank from 2, as `Dense` does.
- `backward` chains the three sublayers in reverse.

### TransformerBlock

```text
TransformerBlock(num_heads, units = None, activation = 'gelu', dropout = 0.0,
                 causal = False, normalization = 'layer')
    a = x + drop_1(attention(norm_1(x)))
    y = a + drop_2(feed_forward(norm_2(a)))
    output_shape = input_shape
```

- Sublayers: `norm_1` and `norm_2` (`LayerNormalization` for `normalization = 'layer'`,
  `RMSNorm` for `'rms'`, with their default `eps`), `attention`
  (`MultiHeadAttention(num_heads, causal = causal)`), `feed_forward`
  (`FeedForward(units, activation)`), and, only when `dropout > 0`, `dropout_1` and
  `dropout_2` (`Dropout(dropout)`). With `dropout = 0.0` the two dropout sublayers do not
  exist and `drop_1`, `drop_2` are the identity.
- Parameter names follow from the sublayers, for example
  `<name>/attention/query/weights`, `<name>/feed_forward/hidden/weights`,
  `<name>/norm_1/gamma`.
- Dropout acts only when `forward` is called with `training = True`.
- `attention_weights`: read-only; the `attention_weights` of the `attention` sublayer
  (`None` before the first forward pass, then `(N, h, T, T)`).
- `backward`, for upstream gradient `g`:

```text
g_a = g + norm_2.backward(feed_forward.backward(drop_2.backward(g)))
returns  g_a + norm_1.backward(attention.backward(drop_1.backward(g_a)))
```

### PositionalEmbedding

```text
PositionalEmbedding(max_length = None)                   L = max_length, or T when None
    y[n, t, :] = x[n, t, :] + weights[t, :]              weights (L, D), one row per position
    output_shape = input_shape
    backward: weights.grad[t, :] = sum over n of g[n, t, :] for t < T', 0 for the other rows;
              returns g
```

- One parameter, `<name>/weights` of shape `(L, D)`, initialised by the model's
  `init_method` the way the table of `Embedding` is.
- A forward pass may have any length `T'` from 1 to `L`. A longer sequence raises
  `ValueError`.

### PositionalEncoding

```text
PositionalEncoding()
    P[t, 2i]     = sin(t / 10000^(2i / D))
    P[t, 2i + 1] = cos(t / 10000^(2i / D))               for odd D the last column is a sine
    y[n, t, :] = x[n, t, :] + P[t, :]
    output_shape = input_shape
    backward: returns g
```

- No parameters, no buffers; nothing of it is saved. The table is not traced.
- Any sequence length from 1.

### Arguments (all four)

- `units`: `None` or an integer of at least 1. `num_heads`: an integer of at least 1 that
  divides `D`. `activation`: a name registered in `ActivationFunction`. `dropout`: a real
  number with `0 <= dropout < 1`. `causal`: a bool. `normalization`: `'layer'` or `'rms'`.
  `max_length`: `None` or an integer of at least 1, not smaller than `T` at `build`.
- A bool is not accepted where an integer or a real number is expected.
- Violations raise `ValueError` naming the argument: from the constructor where the argument
  alone is wrong, from `build` where it depends on the input shape (`num_heads` not dividing
  `D`; `max_length` smaller than `T`; an `input_shape` whose length is not 2 for
  `TransformerBlock`, `PositionalEmbedding` and `PositionalEncoding`).
- None of the four takes an `input_shape` argument; `FeedForward` and `TransformerBlock`
  have no `activation` shorthand in the sense of `Dense` (no `Activation` layer is appended
  after them).

## 5. Inputs, outputs and state changes

| Input | Expected output |
|---|---|
| `FeedForward()` built with `(6, 8)` | `hidden` weights `(8, 32)`, `output` weights `(32, 8)`; `output_shape == (6, 8)`; 4 parameters |
| `FeedForward(units = 5, activation = 'relu')` built with `(6, 8)` | `hidden` weights `(8, 5)`, `output` weights `(5, 8)` |
| `TransformerBlock(2)` built with `(6, 8)` | sublayers `norm_1`, `attention`, `norm_2`, `feed_forward`; 16 parameters; `output_shape == (6, 8)` |
| `TransformerBlock(2, normalization = 'rms')` built with `(6, 8)` | 14 parameters (`RMSNorm` has `gamma` only) |
| `TransformerBlock(2, dropout = 0.1)` built with `(6, 8)` | the four sublayers and `dropout_1`, `dropout_2`; 16 parameters |
| `TransformerBlock(3)` built with `(6, 8)` | `ValueError` |
| `PositionalEmbedding()` built with `(6, 8)` | weights `(6, 8)` |
| `PositionalEmbedding(max_length = 12)` built with `(6, 8)` | weights `(12, 8)`; a pass of length 12 works, of length 13 raises `ValueError` |
| `PositionalEmbedding(max_length = 4)` built with `(6, 8)` | `ValueError` |
| `PositionalEncoding()`, zero input, `D = 4` | `y[n, 0, :] == [0, 1, 0, 1]`; `y[n, 1, :] == [sin(1), cos(1), sin(0.01), cos(0.01)]` |
| `TransformerBlock` whose `attention/output` and `feed_forward/output` weights and biases are all zero | `y == x` |
| `block.forward(x, training = False)` with `dropout = 0.5` | equal to the same block with `dropout = 0.0` and the same weights |

State: the parameters of the sublayers, and the one table of `PositionalEmbedding`. Weight
files gain entries only for models that use the new layers; the file format is unchanged.

## 6. Architectural constraints

- Files that may change: `ztlearn/dl/layers/transformer/` (new package: `__init__.py` and
  modules for the classes), `ztlearn/dl/layers/__init__.py` (inserted lines only), `.rst`
  files under `docs/source/` (including a new page for the package), `CLAUDE.md`,
  `tests/unit/NUMPY_ONLY.md` (a row for each new unit test that uses `numpy_only`), new unit,
  integration and regression tests. Any other file, and any addition to an existing unit
  test that enumerates layer classes, only with a reason in the implementation report.
- No other file under `ztlearn/` changes. In particular nothing under `ztlearn/backend/`,
  `ztlearn/autodiff/` or `ztlearn/differentiation/`: `sin`, `cos`, `arange`, `power`,
  `where`, `embedding_lookup` and `embedding_backward` exist with tape rules.
- `FeedForward` and `TransformerBlock` hold no parameters of their own; their weights are in
  sublayers built with `build_sublayer`. They use the existing `Dense`, `Activation`,
  `Dropout`, `LayerNormalization`, `RMSNorm` and `MultiHeadAttention` classes unchanged.
- The sinusoidal table is not traced (`B.detach` where needed).
- No in-place write, no numpy or torch import, no question about the backend or the mode.
- No test file under `tests/unit/` contains the text `skip` or `xfail`. No existing test file
  changes other than those of section 7.
- Code style of `CLAUDE.md`.

## 7. Changes to locked tests of earlier tasks

Four new exported layer classes with their own `backward` trip the two layer guards, as in
FEAT-001, FEAT-003 and FEAT-005. Two later suites also cap how many lines those guard files
may gain, and the cap is used up. The human's lock of this task and re-lock of each suite
below is the approval; the acceptance-test author makes the changes before Gate A, and
nothing else in those suites changes.

| Suite and file | Why it breaks | Change |
|---|---|---|
| REFAC-004 `tests/acceptance/REFAC-004/test_float_type.py` | `test_ac05_every_exported_layer_class_has_a_case` requires a float32 case for every exported layer class. | Insert one case each for the four classes in `layer_cases()` (inserted lines only). |
| REFAC-006 `tests/acceptance/REFAC-006/a6common.py` | `test_ac13_layer_set_has_a_configuration_for_every_layer` requires a configuration for every exported layer class with its own `backward`. | Insert one configuration each, the classes looked up when a case is built (inserted lines only). |
| FEAT-004 `tests/acceptance/FEAT-004/test_changed_tests.py` | `MAX_ADDED_LINES = 6` caps the lines added to `test_float_type.py` since `30df9ec`; 5 are used and this task adds 5. | Alter that one line to `MAX_ADDED_LINES = 100`, with a comment naming FEAT-006. The check that no existing line was removed or altered stays. |
| FEAT-005 `tests/acceptance/FEAT-005/test_changed_tests.py` | `MAX_ADDED_LINES = 6` caps the lines added to both guard files since `699b9b8`; 3 are used in each and this task adds 5. | The same one-line change. |

This task's own tests do not cap the number of added lines. They require instead that the
guard files changed by inserted lines only and that every inserted line names `FEAT-006` or
one of the four classes, so the next task that exports a layer needs no change here.

Before Gate A the acceptance-test author also searches every acceptance suite (REFAC-004 to
REFAC-010, FEAT-001 to FEAT-005) and the existing unit, integration and regression tests for
anything else that reacts to: a new exported layer class; a new subpackage under
`ztlearn/dl/layers/`; inserted lines in `ztlearn/dl/layers/__init__.py`; new docs pages; a
stored digest of either `test_changed_tests.py` file above. Each is reported; a further
change to a locked file needs the human's approval and is added to this table.

## 8. Edge cases and failure paths

- `FeedForward`: input ranks 2, 3 and 4; `units` smaller and larger than `D`; each of
  `gelu`, `relu`, `silu`, `tanh`; `D = 1`; frozen.
- `TransformerBlock`: `T = 1`; `N = 1`; `num_heads` equal to 1 and to `D`; both
  normalisations; causal and not; a sequence shorter and longer than the built length;
  inputs scaled by 1,000; frozen (input gradient returned, no parameter gradient in any
  descendant); two blocks in a row.
- Dropout: `dropout = 0.0` (no dropout sublayers, `training` has no effect);
  `dropout > 0` with `training = False` (no effect) and with `training = True` (the forward
  value and the gradients are those of section 4 with the masks the two `Dropout` sublayers
  drew); a seeded backend gives the same masks again.
- Causality: with `causal = True`, changing the input after `t` leaves the output up to `t`
  unchanged and the gradient of an output at `t` with respect to later inputs is 0.
- Order: a non-causal block is permutation-equivariant over the time axis; with either
  positional layer in front of it, it is not.
- `PositionalEmbedding`: lengths 1, `T` and `L`; length `L + 1` raises; rows from `T'` on
  get a zero gradient; frozen (no gradient set, `g` returned); batch of 1.
- `PositionalEncoding`: `D` of 1, 2, 5 and 8; lengths 1 and 50; position 0 is
  `[0, 1, 0, 1, ...]`; values stay within `[-1, 1]`; the same table for every batch item.
- Errors: every case of "Arguments" in section 4.

## 9. Error handling requirements

`ValueError`, with a message naming the argument, for every violation listed under
"Arguments" in section 4, and for a `PositionalEmbedding` forward pass longer than
`max_length` (the message gives both lengths). An unknown `activation` name raises
`ValueError` from the constructor of `FeedForward` and of `TransformerBlock`, not the bare
`Exception` of the activation registry.

## 10. Acceptance criteria

Tests are in `tests/acceptance/FEAT-006/`. Expected values come from the definitions of
section 4, computed by the tests. For `PositionalEncoding`, `PositionalEmbedding` and
`FeedForward` the reference is plain Python loops (`math.sin`, `math.cos`, `math.fsum`). For
`TransformerBlock` the reference is the composition of section 4 written out by the test
with separately built `LayerNormalization` or `RMSNorm`, `MultiHeadAttention`, `Dense` and
`Activation` layers given the same weights (those classes are pinned by FEAT-003 and
FEAT-005), plus one small case against a full Python-loop reference.

| ID | Criterion | Level | Test type |
|---|---|---|---|
| AC-01 | Structure: the four classes are exported `Layer` subclasses in the package of FR-08; constructor defaults (`inspect.signature`); sublayer names and classes, parameter names, shapes and dtype, `output_shape` (section 5); the model's `init_method` reaches every descendant with weights; `FeedForward` and `TransformerBlock` register no parameter of their own. | MANDATORY | acceptance |
| AC-02 | `PositionalEncoding`: forward equals the Python-loop reference within `1e-10` (float64) and `1e-4` (float32) for the cases of section 8; the values of section 5; `backward` returns its argument's values exactly; no parameters and no buffers. | MANDATORY | acceptance |
| AC-03 | `PositionalEmbedding`: forward equals the reference within `1e-12`; the returned gradient equals `g` and `weights.grad` equals the closed form of section 4 within `1e-12` and central differences within `1e-6`, for lengths 1, `T` and `L`; the length error; frozen as section 8. | MANDATORY | acceptance |
| AC-04 | `FeedForward`: forward equals the Python-loop reference within `1e-10` and `1e-4` for the cases of section 8 and equals a `Stack` of `Dense`, `Activation`, `Dense` given the same weights within `1e-12`; the returned gradient and every parameter gradient of `sum(forward(x) * R)` agree with central differences within `1e-6`; frozen. | MANDATORY | acceptance |
| AC-05 | `TransformerBlock` forward (`training = False`): equals the reference composition within `1e-10` and `1e-4`, for both normalisations, causal and not, `num_heads` in {1, 2, `D`}; the zero-weights identity of section 5; `attention_weights` equals that of the `attention` sublayer and is `None` before a forward pass. | MANDATORY | acceptance |
| AC-06 | `TransformerBlock` backward (`manual`, float64): the returned gradient and every parameter gradient agree with central differences within `1e-6`, for both normalisations, causal and not; frozen as section 8. | MANDATORY | acceptance |
| AC-07 | Dropout in the block: the cases of section 8; with `training = True` the forward value equals the reference composition using the masks read from the two `Dropout` sublayers within `1e-10`, and manual gradients equal the gradients of that same masked composition by central differences within `1e-6`. | MANDATORY | acceptance |
| AC-08 | Causality and order: the two properties of section 8, on forward values (exactly unchanged outputs up to `t`) and on gradients (exactly 0 for later inputs), in both modes; equivariance within `1e-10` without positions, and a difference of more than `1e-3` with each positional layer. | MANDATORY | acceptance |
| AC-09 | Modes and backends, all four layers: from the same weights, tape gradients equal manual gradients within `1e-8`; on torch, forward, manual gradients and `auto` gradients equal numpy's within `1e-8` (float64) and `1e-4` (float32); no hand-written `backward` is called in `auto` mode; the sinusoidal table is not traced. | MANDATORY | acceptance |
| AC-10 | Sequence length: layers built with `(6, D)` give reference values and finite-difference-checked gradients for lengths 1, 3 and 9 (`PositionalEmbedding`: built with `max_length = 9`). | MANDATORY | acceptance |
| AC-11 | Numerical safety and float type: finite, warning-free outputs and gradients for inputs scaled by 1,000 and for `T = 1`, in both modes; under `floatx` float32, parameters, outputs and gradients are float32, and float64 under float64. | MANDATORY | acceptance |
| AC-12 | In a model: a `Sequential` of `Embedding`, a positional layer, two `TransformerBlock(2)` and `Dense(classes)`, with `scce`, compiles with unique parameter names of the expected form. On the task "output the input sequence reversed" (which a model without positions cannot solve) the loss falls and accuracy on held-out sequences reaches 0.9, with `PositionalEmbedding` and with `PositionalEncoding`, in the four configurations (numpy and torch, `manual` and `auto`). | MANDATORY | acceptance |
| AC-13 | Persistence and freezing: `save_weights` / `load_weights` into a fresh model give identical predictions; files written on one backend load on the other; freezing a block leaves every one of its parameters unchanged by training while the rest of the model changes; manual and auto gradients of one batch of the AC-12 model agree within `1e-8`, with `dropout = 0.0`. | MANDATORY | acceptance |
| AC-14 | Static and docs: the `.rst` files under `docs/source/` name the four classes in prose and include a page for the new package that is listed in a toctree; each class has a docstring with a reference line and a URL; no file under `ztlearn/` that existed at `69cd74e` differs from it, except `ztlearn/dl/layers/__init__.py`, which has inserted lines only (stored digests); both backend `__all__` lists are unchanged; the files of the new package import neither numpy nor torch, contain no in-place write and do not ask about the backend or the mode. | MANDATORY | acceptance |
| AC-15 | The changed locked tests (section 7): both guards pass; the new cases are collected and pass; the two guard files changed by inserted lines only (per-line digests at `69cd74e`) and every inserted line names `FEAT-006` or one of the four classes; each of the two `test_changed_tests.py` files differs from `69cd74e` in the one line of section 7 and nowhere else. | MANDATORY | acceptance |
| AC-16 | Suites (`slow`): `tests/unit` and `tests/regression` pass in the four configurations; `tests/integration` and `tests/test_conv_pool.py` pass; `tests/acceptance/FEAT-005` passes in the default configuration (it runs the earlier suites). | MANDATORY | acceptance |
| V-01 | Changes are confined to the files of section 6; no existing test file changed other than the four of section 7, and those as section 7 says. | MANDATORY | verifier reading |
| V-02 | The docstrings give the equations of section 4 and cite Vaswani et al. 2017 ("Attention Is All You Need"); `TransformerBlock` says it is pre-norm. | OPTIONAL | verifier reading |

## 11. Testing strategy

- **Acceptance**: values against references (AC-02 to AC-05, AC-07), gradients against
  central differences (AC-03, AC-04, AC-06, AC-07), structural properties (AC-08), agreement
  between modes and backends (AC-09), a task that needs positions (AC-12), and the library
  pinned outside the new package (AC-14).
- **Unit** (implementer): the four layers on numpy.
- **Integration** (implementer): torch-specific behaviour.
- **Regression**: all earlier suites (AC-16).
- **Not tested automatically**: V-01, V-02.
- No criterion is `formal` or `eval`.

## 12. Security and privacy

N/A: array maths only; no I/O beyond the existing weight files, whose format is unchanged.

## 13. Risk assessment *(high risk only)*

Not high risk.

## 14. Rollback / recovery plan *(high risk only)*

Not high risk. One commit on its own branch.

## 15. Assumptions and open questions

- Assumption: the block is pre-norm (normalisation before attention and before the
  feed-forward network, as in GPT-2 and later models). The final normalisation after the
  last block belongs to the `GPT` model (FEAT-007).
- Assumption: `causal` defaults to `False`, as in `Attention` and `MultiHeadAttention`; the
  `GPT` model will pass `True`.
- Assumption: dropout is an argument of the block only, applied to the output of attention
  and of the feed-forward network before each residual sum. There is no dropout on the
  attention weights and none inside `FeedForward`.
- Assumption: `normalization` selects between the two last-axis normalisation layers of
  FEAT-003; their `eps` is not exposed.
- Assumption: the hidden size defaults to four times the feature size.
- Assumption: two positional layers, each adding to its input, placed after `Embedding` in
  a `Sequential`. `PositionalEmbedding` does not grow: its table size is fixed at `build`.
- Assumption: a later task can add a `feed_forward` argument to `TransformerBlock` (for
  `MixtureOfExperts`) without changing what this task defines.
- Assumption: the AC-12 task and threshold are checked by the orchestrator against a
  throw-away reference implementation before Gate A and adjusted then if a correct
  implementation cannot meet them.
- Assumption: no speed criterion (section 3).
- Human decision of 2026-12-16 ("Go with the recommended action"): a pre-norm block only;
  `causal` defaulting to `False`; the `dropout` argument on the block; the `normalization`
  argument; two positional layers that add to their input; a hidden size of four times the
  feature size by default; no speed criterion; and the four locked-file changes of section 7
  are accepted as written. The assumptions above that cover them are decisions.
- Result of the search of section 7 (2026-12-16): no locked file other than the four needs
  a change, and no existing unit, integration or regression test does. No stored digest of
  either `test_changed_tests.py` file exists outside the lock files. The docstring of one
  FEAT-005 test and a module comment in FEAT-004's file still say "at most 6 added lines";
  they are not asserted and are left as they are.
- Interpretations made by the acceptance tests (recorded before Gate A):
  - `block.attention_weights` is read-only: assigning to it raises `AttributeError`.
  - Argument errors tested: a bool for `units`, `num_heads`, `max_length` and `dropout`;
    `dropout` of `nan`, negative, 1 and above; `causal` of 1, 0, 1.0; `normalization` other
    than the two names (case-sensitive), `None`, 1, `''`; `activation` of
    `'no_such_activation'` and `''`. Not tested: `dropout = 0` as an integer, numpy scalars,
    a non-string `activation`.
  - `PositionalEmbedding` receives the model's `init_method` through a `weight_initializer`
    property, as `Embedding` does; with `max_length = None` the table has `T` rows and a
    pass of length `T + 1` raises.
  - `PositionalEncoding`, column `c`: sine for even `c`, cosine for odd `c`, exponent
    `(c - c % 2) / D`.
  - "The table is not traced" is checked on the numpy tape (no recorded value has the
    table's shape; the input gradient equals the upstream gradient exactly); on torch only
    through gradient equality.
  - Dropout: a mask is applied as `h * mask`; the reference reads the masks from the
    `dropout_1` and `dropout_2` sublayers; `forward` draws `dropout_1` first; from the same
    seed, `manual` and `auto` give the same masks.
  - "Exactly unchanged" in AC-08 is bitwise equality.
  - AC-05 float32 compares with a float64 composition of the same weights within `1e-4`.
  - AC-14 also requires that every new `.py` file under `ztlearn/` is in the new package,
    that the package has `__init__.py` and at least one other module, that `FeedForward` and
    `TransformerBlock` call `build_sublayer` and never `add_parameter`, that
    `PositionalEmbedding` calls `add_parameter` and `PositionalEncoding` does not, and that
    a class docstring is longer than 200 characters.
  - AC-15: an inserted line names the task or a class as a whole word (a blank inserted
    line fails); the cap line must match `MAX_ADDED_LINES = 100` followed by a comment
    naming FEAT-006.
  - AC-10 for `PositionalEmbedding` is covered by the AC-03 tests (lengths 1, 6 and 9 with
    `max_length = 9`).
  - AC-12 settings: 6 tokens, sequences of length 6, embedding size 16, two
    `TransformerBlock(2)`, 512 training and 256 held-out sequences, 12 epochs, batches of
    32, Adam at 0.01, float64, weights seeded by parameter name. A control model without a
    positional layer must stay at or below 0.75.
- Constraints found by the search (no test change needed; the implementation must respect
  them): the locked scans over library files (no numpy or torch import in any form; no
  augmented assignment, subscript assignment or `out=`; no `.T`; no array method call on
  anything but `B`; none of the words `get_backend`, `set_backend`, `get_differentiation`,
  `set_differentiation`, `get_auto_engine`, `autodiff`, `ZTLEARN_BACKEND`, `ZTLEARN_DIFF`;
  no optimizer import in a layer file; no `random.seed(`); `ztlearn/dl/layers/core.py` must
  not change at all; the docs must not use the removed names `layer_parameters`,
  `append_layer`, `prep_layer`, `pass_forward`, `pass_backward`, `weight_optimizer`; a
  `tests/unit/NUMPY_ONLY.md` row for every new unit test that uses `numpy_only`.
- Check before Gate A (orchestrator, no evidence log, not part of the delivery): the suite
  was run against a throw-away reference implementation in a scratch copy of `69cd74e`,
  deleted afterwards and not shown to the implementer. FEAT-006 quick set:
  `707 passed, 6 deselected` in about 40 seconds, including the AC-12 training with both
  positional layers in all four configurations, so the 0.9 threshold stands as written.
  The quick sets of REFAC-004 to REFAC-010 and FEAT-001 to FEAT-005 passed, as did the unit,
  regression and integration tests. The six slow AC-16 tests were not executed.

## 16. Approvals

| Gate | By | Date | Notes |
|---|---|---|---|
| A: spec + acceptance tests locked | | | via `scripts/lock-acceptance.sh FEAT-006`; includes section 7 (re-locks of REFAC-004, REFAC-006, FEAT-004 and FEAT-005) |
| B: human acceptance (if required) | | | Not required (medium risk) |

## 17. Traceability (filled during delivery)

| Req | AC | Implementation files | Tests | Evidence log | Verdict |
|---|---|---|---|---|---|
| FR-01 | AC-01, AC-04 | | | | |
| FR-02 | AC-01, AC-05 to AC-07 | | | | |
| FR-03 | AC-01, AC-03 | | | | |
| FR-04 | AC-01, AC-02 | | | | |
| FR-05 | AC-03, AC-04, AC-06, AC-09 | | | | |
| FR-06 | AC-10 | | | | |
| FR-07 | AC-05, AC-08 | | | | |
| FR-08 | AC-01, AC-12, AC-13 | | | | |
| FR-09 | AC-14, V-02 | | | | |
| FR-10 | AC-14 to AC-16, V-01 | | | | |
