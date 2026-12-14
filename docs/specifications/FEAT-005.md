# FEAT-005: Self-attention layers and Dense over the last axis

| Field | Value |
|---|---|
| Task ID | FEAT-005 |
| Risk class | medium |
| Created | 2026-12-14 |
| Status | DRAFT |
| Source | Human request of 2026-12-13 (LLM building blocks as layers), step 4 of the plan. |
| Builds on | commit `699b9b8` (branch `feat-004-sparse-crossentropy`) |

## 1. Problem statement

The core of a transformer is self-attention: every position of a sequence builds its output
from a weighted mix of the other positions, with weights it computes itself. The library has
no attention layer. It also lacks the piece attention is built from: `Dense` works on
`(batch, features)` input only (it reads `input_shape[0]` as the feature size and transposes
the whole input in `backward`), so it cannot project the last axis of a
`(batch, time, features)` array. FEAT-003 ran into this and worked around it.

This task makes `Dense` work on the last axis of an input of any rank, and adds two layers
built from it with the sublayer mechanism of FEAT-001: `Attention` (one head) and
`MultiHeadAttention`, both for self-attention, both with an optional causal mask.

## 2. Functional requirements

| ID | Requirement |
|---|---|
| FR-01 | `Dense` accepts input of any rank from 2: it applies its weights to the last axis. For `(batch, features)` input its results, parameters and gradients are bit-identical to today's. |
| FR-02 | `Attention(units = None, causal = False)`: single-head scaled dot-product self-attention on `(N, T, D)` input, as section 4 defines, with three `Dense` sublayers (`query`, `key`, `value`). |
| FR-03 | `MultiHeadAttention(num_heads, causal = False)`: multi-head self-attention on `(N, T, D)` input, as section 4 defines, with four `Dense` sublayers (`query`, `key`, `value`, `output`). |
| FR-04 | With `causal = True` a position attends only to itself and earlier positions: the output at position `t` does not depend on the input after `t`. |
| FR-05 | Both layers have a hand-written `backward` (`manual` mode) and train in `auto` mode, on the numpy and on the torch backend, with the same results on both from the same weights. |
| FR-06 | Both layers accept, in `forward` and `backward`, any sequence length from 1, not only the length they were built with. |
| FR-07 | After a forward pass, `layer.attention_weights` holds the attention weights of that pass as a plain (untraced) array. |
| FR-08 | Both layers are exported from `ztlearn.dl.layers`, live in a new package `ztlearn/dl/layers/attention/`, work in `Sequential`, `Stack` and `Residual`, are saved, loaded and frozen like other composite layers, and receive the model's `init_method`. |
| FR-09 | The docs describe the layers; each class has a docstring with its equations and a reference. |
| FR-10 | Nothing else changes. No backend function is added. |

Out of scope: cross-attention (a separate key/value input); a padding mask; dropout inside
attention; a switch for biases; a key-value cache; relative or rotary positions; positional
embeddings, the feed-forward layer and the transformer block (step 5).

## 3. Non-functional requirements

- **Compatibility.** Existing names and behaviour stay; both backend `__all__` lists are
  unchanged. Version stays 2.0.0.
- **Accuracy.** float64 forward values within `1e-10` of the reference; float32 within `1e-4`.
- **Numerical safety.** Finite outputs and gradients, and no floating-point warning, when
  the scores are large (inputs scaled by 1,000) and for a sequence of length 1. A masked
  position has an attention weight of exactly 0.
- **Float type.** float32 in, float32 out; parameters follow `B.floatx()`.
- **Speed.** `benchmarks/cnn_batch.py` and `benchmarks/rnn_batch.py` (numpy, `manual`, 4
  threads): at most 1.05 times the time at `699b9b8`. `Dense` is on the path of the CNN
  benchmark, so this limit tests the change to `Dense`. Measured as the best minimum of at
  least 10 alternating rounds, started only when the 1-minute load average is below 1.0 and
  no test run is in progress; the load is recorded.
- **Import rules.** As before.

## 4. Public interface

### Dense (`ztlearn/dl/layers/core.py`)

```text
input  (N, ..., D_in)        weights (D_in, units), bias (1, units)       (shapes unchanged)
forward:   y = x @ weights + bias                     shape (N, ..., units)
backward:  weights.grad = X^T G,  bias.grad = column sums of G,  returns g @ weights^T
           where X and G are x and g with every axis but the last flattened into rows
output_shape = input_shape[:-1] + (units,)            (units,) for a 1-D input_shape, as today
```

The feature size is `input_shape[-1]` (today `input_shape[0]`; the same for 2-D input). The
`activation` argument works as before; the activation is applied elementwise, and `softmax`
over the last axis.

### Attention and MultiHeadAttention (`ztlearn/dl/layers/attention/`)

`x` has shape `(N, T, D)`. `M` is the mask: with `causal = True`, position `i` may attend to
position `j` only when `j <= i`; otherwise every pair is allowed.

```text
Attention(units = None, causal = False)                  d = units, or D when units is None
    Q = query(x), K = key(x), V = value(x)               three Dense(d) sublayers, each (N, T, d)
    S = Q K^T / sqrt(d)                                  (N, T, T) scores
    A = softmax over the last axis of S, taken over the allowed positions only (0 elsewhere)
    y = A V                                              (N, T, d)
    output_shape = (T, d)

MultiHeadAttention(num_heads, causal = False)            h = num_heads, d = D / h
    Q, K, V = query(x), key(x), value(x)                 three Dense(D) sublayers, each (N, T, D)
    each is split on the last axis into h heads of size d:   head k uses features k*d to (k+1)*d - 1
    per head:  S = Q_k K_k^T / sqrt(d),  A_k = masked softmax of S,  O_k = A_k V_k
    y = output(the heads O_0 ... O_{h-1} joined on the last axis)     a Dense(D) sublayer
    output_shape = (T, D)
```

Backward, for upstream gradient `g` of the attention product `A V` (per head):

```text
dV = A^T g          dA = g V^T          dS = A * (dA - sum over the last axis of (dA * A))
dQ = dS K / sqrt(d)                     dK = dS^T Q / sqrt(d)
the returned gradient is the sum of query.backward(dQ), key.backward(dK) and value.backward(dV)
```

- **Sublayers.** They are `Dense` layers without activation, built with `build_sublayer`, so
  they are named `<layer.name>/query`, `/key`, `/value` (and `/output`), their parameters
  `<layer.name>/query/weights`, `<layer.name>/query/bias`, and so on, and they take the
  model's `init_method`. `parameters()`, saving, loading and freezing come from FEAT-001.
- **`attention_weights`.** `None` before the first forward pass; afterwards a plain array of
  shape `(N, T, T)` for `Attention` and `(N, h, T, T)` for `MultiHeadAttention`: row `i`
  holds the weights position `i` gives to each position. It is not a buffer and is not saved.
- **Sequence length.** `input_shape` is `(T, D)` and fixes `D`. A forward pass may have any
  length `T' >= 1`; the mask is made for the length at hand.
- **Arguments.** `units`: `None` or an integer of at least 1. `num_heads`: an integer of at
  least 1 that divides `D`. `causal`: a bool. Violations raise `ValueError`, from the
  constructor where the argument alone is wrong and from `build` where it depends on `D`
  (`num_heads` not dividing `D`; an `input_shape` that is not of length 2).
- Neither layer takes an `activation` argument or `input_shape` argument; as a first layer
  it is given its shape by a container or by `build`.

## 5. Inputs, outputs and state changes

| Input | Expected output |
|---|---|
| `Dense(5)` built with `input_shape = (7, 3)` | weights `(3, 5)`, bias `(1, 5)`, `output_shape == (7, 5)` |
| `Dense(5)` built with `input_shape = (3,)` | as today: weights `(3, 5)`, `output_shape == (5,)` |
| `Attention()` built with `(6, 8)` | sublayers `query`, `key`, `value`, each with weights `(8, 8)`; `output_shape == (6, 8)` |
| `Attention(units = 4)` built with `(6, 8)` | weights `(8, 4)`; `output_shape == (6, 4)` |
| `MultiHeadAttention(2)` built with `(6, 8)` | four sublayers with weights `(8, 8)`; `output_shape == (6, 8)`; 8 parameters |
| `MultiHeadAttention(3)` built with `(6, 8)` | `ValueError` |
| causal `Attention`, any input, after forward | `attention_weights[n, i, j] == 0` exactly for `j > i`; every row sums to 1 |
| causal layer, `T = 1` | `attention_weights` is all ones; `y = V` (then `output` for multi-head) |
| all-zero query and key weights and biases | every allowed weight in row `i` is equal: `1 / (i + 1)` causal, `1 / T` otherwise |

State: only the sublayers' parameters. Weight files gain entries only for models that use
the new layers; the file format is unchanged.

## 6. Architectural constraints

- Files that may change: `ztlearn/dl/layers/core.py` (`Dense` only),
  `ztlearn/dl/layers/attention/` (new package: `__init__.py`, one module per class),
  `ztlearn/dl/layers/__init__.py`, `.rst` files under `docs/source/` (including a new page
  for the package), `CLAUDE.md`, `tests/unit/NUMPY_ONLY.md` (a row for each new unit test
  that uses `numpy_only`), new unit, integration and regression tests. Any other file, and
  any addition to an existing unit test that enumerates layer classes, only with a reason in
  the implementation report.
- No file under `ztlearn/backend/`, `ztlearn/autodiff/` or `ztlearn/differentiation/`
  changes: batched `matmul`, `transpose` with axes, `reshape`, `tril`, `where`, `max`, `exp`,
  `sum` exist with tape rules.
- The attention layers hold no parameters of their own; all weights are in `Dense` sublayers.
- The mask and the saved `attention_weights` are not traced (`B.detach` where needed).
- No in-place write, no numpy or torch import, no question about the backend or the mode.
- `Dense` for 2-D input must not become slower than the speed limit allows; it may keep a
  separate path for 2-D input.
- No test file under `tests/unit/` contains the text `skip` or `xfail`. No existing test file
  changes other than those of section 7.
- Code style of `CLAUDE.md`.

## 7. Changes to locked tests of earlier tasks

Two new exported layer classes with their own `backward` trip the two layer guards, as in
FEAT-001 and FEAT-003. The human's lock of this task and re-lock of each suite below is the
approval; the acceptance-test author makes the changes before Gate A, as inserted lines only
(later suites hold per-line digests of these files), and nothing else in those suites
changes.

| Suite and file | Why it breaks | Change |
|---|---|---|
| REFAC-004 `tests/acceptance/REFAC-004/test_float_type.py` | `test_ac05_every_exported_layer_class_has_a_case` requires a float32 case for every exported layer class. | Insert one case each for `Attention` and `MultiHeadAttention` in `layer_cases()`. |
| REFAC-006 `tests/acceptance/REFAC-006/a6common.py` | `test_ac13_layer_set_has_a_configuration_for_every_layer` requires a configuration for every exported layer class with its own `backward`. | Insert one configuration each, the classes looked up when a case is built. |

Before Gate A the acceptance-test author also searches every acceptance suite (REFAC-004 to
REFAC-010, FEAT-001 to FEAT-004) and the existing unit, integration and regression tests for
anything else that reacts to: a new exported layer class; a new subpackage under
`ztlearn/dl/layers/`; a change in `Dense` (its `output_shape`, its kernel shape rule, its
`backward`, stored digests or line scans of `core.py`, a test that expects `Dense` to fail
on 3-D input); new docs pages. Each is reported; a further change to a locked file needs the
human's approval and is added to this table.

## 8. Edge cases and failure paths

- `Dense`: input ranks 2, 3 and 4; batch of 1; `T = 1`; with and without the `activation`
  shorthand (`gelu`, `softmax`); frozen; inside `Stack` and `Residual`; a rebuild with
  another shape.
- Attention layers: `T = 1`; `N = 1`; `D = 1` (`Attention`), `num_heads` equal to 1 and to
  `D`; `units` smaller and larger than `D`; causal and not; a sequence shorter and longer
  than the built length; identical tokens at every position (equal weights); inputs scaled
  by 1,000 (weights close to one-hot); zero input.
- Causality: changing the input at positions after `t` leaves the output at positions up to
  `t` unchanged, and the gradient of an output at `t` with respect to later inputs is 0.
  Without `causal`, both depend on every position.
- Without positions the layers are permutation-equivariant when not causal: permuting the
  time axis of the input permutes the output the same way.
- Frozen layer: input gradient returned, no parameter gradient in any sublayer.
- Errors: every case of "Arguments" in section 4; 2-D or 4-D input shape at `build`.
- A second forward pass with another batch size and length replaces `attention_weights`.

## 9. Error handling requirements

`ValueError` for: `units` that is not `None` or an integer of at least 1 (a bool is not
accepted); `num_heads` that is not an integer of at least 1; `causal` that is not a bool;
`num_heads` that does not divide the feature size (at `build`); an `input_shape` whose length
is not 2 (at `build`). The messages name the argument. `Dense` raises nothing new.

## 10. Acceptance criteria

Tests are in `tests/acceptance/FEAT-005/`. Expected values come from the definitions of
section 4, computed by the tests with plain Python loops over positions, heads and features
(`math.exp`, `math.fsum`), not from the library and not from a torch attention function.

| ID | Criterion | Level | Test type |
|---|---|---|---|
| AC-01 | `Dense` structure: kernel, bias and `output_shape` for `input_shape` of length 1, 2 and 3 (section 5); parameter names unchanged; a rebuild with another shape. | MANDATORY | acceptance |
| AC-02 | `Dense` on ranks 3 and 4 (float64): forward equals a Python-loop reference within `1e-12`; `backward` (input gradient, weight and bias gradients) equals the closed form of section 4 within `1e-10` and central differences within `1e-6`; the `gelu` and `softmax` shorthand in a `Sequential` on 3-D input gives the reference values; tape gradients equal manual within `1e-8`; torch equals numpy within `1e-8`. | MANDATORY | acceptance |
| AC-03 | `Dense` on 2-D input is unchanged: forward, `backward`, both parameter gradients and the weights after three training steps of a small model are bit-identical to values stored at `699b9b8`, in `manual` and `auto` mode on numpy and within the stored values' own tolerance of 0 on torch (stored per backend and mode). | MANDATORY | acceptance |
| AC-04 | Attention structure: both classes are exported `Layer` subclasses in the package of FR-08; constructor defaults (`inspect.signature`); sublayer names, parameter names, shapes and dtype; `output_shape`; `attention_weights` is `None` before a forward pass; the model's `init_method` reaches the sublayers; no parameter is held outside the `Dense` sublayers; every error of section 9, raised where section 4 says. | MANDATORY | acceptance |
| AC-05 | `Attention` forward: equals the Python-loop reference within `1e-10` (float64) and `1e-4` (float32), causal and not, for the cases of section 8; `attention_weights` equals the reference weights, rows sum to 1 within `1e-12`, masked entries are exactly 0; the values of section 5. | MANDATORY | acceptance |
| AC-06 | `MultiHeadAttention` forward: equals the Python-loop reference (per head, then the output projection) within `1e-10` and `1e-4`, causal and not, for `num_heads` in {1, 2, 4, D}; `attention_weights` per head as AC-05; with `num_heads = 1` it equals an `Attention` layer followed by a `Dense` layer given the same weights, within `1e-12`. | MANDATORY | acceptance |
| AC-07 | Backward (`manual`, float64): for both layers, causal and not, the returned gradient and every parameter gradient of `sum(forward(x) * R)` agree with central differences within `1e-6`, and the returned gradient equals the closed form of section 4 computed by the test within `1e-9`; frozen layer as section 8. | MANDATORY | acceptance |
| AC-08 | Causality and equivariance: the two properties of section 8, on forward values (exactly unchanged outputs up to `t`) and on gradients (exactly 0 for later inputs), for both layers and both modes; the permutation property within `1e-10` when not causal. | MANDATORY | acceptance |
| AC-09 | Modes and backends: from the same weights, tape gradients equal manual gradients within `1e-8`; on torch, forward, manual gradients and `auto` gradients equal numpy's within `1e-8` (float64) and `1e-4` (float32); no hand-written `backward` is called in `auto` mode; `attention_weights` is a plain array (not a traced value) in every configuration, also after `train_on_batch`. | MANDATORY | acceptance |
| AC-10 | Sequence length: a layer built with `(6, D)` gives reference values and finite-difference-checked gradients for sequences of length 1, 3 and 9, causal and not; `attention_weights` has the shape of the last pass. | MANDATORY | acceptance |
| AC-11 | Numerical safety and float type: finite, warning-free outputs and gradients for inputs scaled by 1,000 and for `T = 1`, in both modes; under `floatx` float32, parameters, outputs, gradients and `attention_weights` are float32, and float64 under float64. | MANDATORY | acceptance |
| AC-12 | In a model: a `Sequential` of `Embedding`, `Residual(LayerNormalization, MultiHeadAttention(2, causal = True))`, `Residual(LayerNormalization, Dense(activation = 'gelu'), Dense)` and `Dense(classes)`, with `scce`, compiles with unique parameter names of the expected form. On a fixed task whose label at position `t` says whether a marked token has occurred at any position up to `t` (which no rule that looks at one position can solve), after a fixed number of epochs in each of the four configurations the loss has fallen and the accuracy is at least 0.9 and above the best accuracy a one-position rule reaches on the same data (computed by the test). The same model with `Attention` in place of `MultiHeadAttention` trains too. | MANDATORY | acceptance |
| AC-13 | Persistence and freezing: `save_weights` / `load_weights` into a fresh model give identical predictions; files written on one backend load on the other; freezing the attention layer leaves every one of its parameters unchanged by training while the rest of the model changes; manual and auto gradients of one batch of the AC-12 model agree within `1e-8` (float64). | MANDATORY | acceptance |
| AC-14 | Static and docs: the `.rst` files under `docs/source/` name `Attention` and `MultiHeadAttention` in prose and include a page for the new package; each class has a docstring with a reference line and a URL; no file under `ztlearn/backend/`, `ztlearn/autodiff/` or `ztlearn/differentiation/` differs from `699b9b8` (stored digests); both backend `__all__` lists equal the stored lists; the new package and `core.py` import neither numpy nor torch and contain no in-place write and no question about backend or mode. | MANDATORY | acceptance |
| AC-15 | The changed locked tests (section 7): both guards pass; the new cases are collected and pass; no existing line of the two files was removed or altered (per-line digests at `699b9b8`). | MANDATORY | acceptance |
| AC-16 | Suites (`slow`): `tests/unit` and `tests/regression` pass in the four configurations; `tests/integration` and `tests/test_conv_pool.py` pass; `tests/acceptance/FEAT-004` passes in the default configuration (it runs the earlier suites). | MANDATORY | acceptance |
| V-01 | Speed limit of section 3, measured as section 3 says, with the files and the load. | MANDATORY | orchestrator measurement, repeated by the verifier |
| V-02 | Changes are confined to the files of section 6; in `core.py` only `Dense` changed; no existing test file changed other than the two of section 7, and those by inserted lines only. | MANDATORY | verifier reading |
| V-03 | The docstrings give the equations of section 4, explain the causal mask, and cite Vaswani et al. 2017 ("Attention Is All You Need"). | OPTIONAL | verifier reading |

## 11. Testing strategy

- **Acceptance**: values against Python-loop references (AC-02, AC-05, AC-06), gradients
  against central differences and closed forms (AC-02, AC-07), structural properties of
  attention (AC-08), agreement between modes and backends (AC-09), a task that needs
  attention (AC-12), and `Dense` pinned bit for bit on its existing use (AC-03).
- **Unit** (implementer): `Dense` on N-D input; both attention layers on numpy.
- **Integration** (implementer): torch-specific behaviour.
- **Regression**: all earlier suites (AC-16).
- **Not tested automatically**: V-01, V-02, V-03.
- No criterion is `formal` or `eval`.

## 12. Security and privacy

N/A: array maths only; no I/O beyond the existing weight files, whose format is unchanged.

## 13. Risk assessment *(high risk only)*

Not high risk.

## 14. Rollback / recovery plan *(high risk only)*

Not high risk. One commit on its own branch.

## 15. Assumptions and open questions

- Assumption: `Dense` is generalised in place, not by a new layer class. Today a `Dense`
  built on a `(T, D)` shape has a `(T, units)` kernel and a wrong `output_shape`, so no
  working model depends on that behaviour; for 1-D shapes nothing changes (AC-03).
- Assumption: the attention layers are composites of `Dense` sublayers, so their parameter
  names have three parts and their weights are initialised by the model's `init_method`
  like any `Dense`.
- Assumption: `Attention` has no output projection and `MultiHeadAttention` has one; with
  one head, `MultiHeadAttention` is `Attention` followed by a `Dense` (AC-06).
- Assumption: the projections have biases, as `Dense` always does; there is no switch.
- Assumption: no dropout inside attention and no padding mask in this task; a `Dropout`
  layer can be placed after the layer.
- Assumption: self-attention only. `forward` takes one input.
- Assumption: `attention_weights` is kept for inspection and plotting; it costs one
  reference to an array the layer needs for `backward` anyway.
- Assumption: masked scores are excluded from the softmax so that their weights are exactly
  0 and no infinite value enters a gradient; how (a large negative number, `where`) is left
  to the implementation.
- Assumption: the AC-12 task and thresholds are checked by the orchestrator against a
  throw-away reference implementation before Gate A and adjusted then if a correct
  implementation cannot meet them.
- Human decision of 2026-12-14 ("all accepted"): `Dense` generalised in place; the attention
  layers as composites of `Dense` sublayers; an output projection on `MultiHeadAttention`
  only; the causal mask as a constructor flag; any sequence length at run time;
  `attention_weights` kept after a forward pass; cross-attention, a padding mask, inner
  dropout, a bias switch and a key-value cache left out; and the two locked-file additions
  of section 7 are accepted as written. The assumptions above that cover them are decisions.
- Result of the search of section 7 (2026-12-14): no locked file other than the two needs a
  change, and no existing unit, integration or regression test does.
- Limit found by the search: FEAT-004's locked AC-16 allows at most 6 lines added to
  `tests/acceptance/REFAC-004/test_float_type.py` since `30df9ec`. With this task it has 5
  (2 from FEAT-004, 3 here). The next task that exports a layer class must change that
  FEAT-004 test, with the human's approval and a re-lock of FEAT-004.
- Interpretations made by the acceptance tests (recorded before Gate A):
  - The order of sublayers and parameters is not tested; names are compared as sets.
  - Argument errors tested: `units` of 0, -3, 1.5, `True`, `False`, `'8'`, `[4]`;
    `num_heads` of 0, -2, 1.5, `'2'`, `None`, `[2]`; `causal` of 1, 0, 1.0, `None`, `'yes'`;
    at `build`, `num_heads` not dividing `D` and an `input_shape` of length 0, 1, 3 or 4.
    Not tested: `units = 4.0`, `num_heads = True` or `2.0`.
  - AC-07 also compares the parameter gradients with the closed form (`1e-9`).
  - AC-08 runs on numpy and torch in both modes; gradients for later inputs are exactly 0
    and outputs up to `t` are bit-identical.
  - AC-09 "plain array": a numpy array that is not a traced value, or a tensor without a
    graph; checked after a forward pass, inside a traced pass and after `train_on_batch`.
  - AC-05 also requires that the array kept from one forward pass is not overwritten by the
    next pass.
  - AC-11 "no warning": every Python warning is an error; numpy underflow is not flagged.
    Inputs scaled by 1,000 must give rows whose largest weight is at least 0.99.
  - AC-12 settings: `Embedding(6, 16, input_length = 8)`, the two `Residual` blocks of the
    criterion with `Dense(32, activation = 'gelu')` and `Dense(16)`, then `Dense(2)`; `scce`,
    Adam at 0.01, float64, weights from seeded numpy values; 6 tokens with token 5 marked,
    256 training and 128 evaluation sequences of length 8, 20 epochs, batches of 32.
    Accuracy is measured on the evaluation set; "the loss has fallen" is the last epoch
    below the first. The one-position bound is, for each target position, the best source
    position with the best token-to-label table fitted on the same data.
  - AC-14: "a page for the new package" is an `.rst` with an `automodule` of
    `ztlearn.dl.layers.attention...` that is listed in a toctree of another page; "only
    `Dense` changed in `core.py`" is checked by digests of every other class and import;
    the package has at least three files, one module per class; a class docstring is longer
    than 200 characters.
  - AC-04: the model's `init_method` is observed through `init_method = 'identity'`.
  - The `softmax` shorthand of `Dense` on 3-D input is checked on forward values only; `gelu`
    also by finite differences.
  - AC-03: the stored values were generated five times, with 1, 3 and 16 threads, and were
    byte-identical, torch included, so bit-identity is required on torch too.
- Constraints found by the search (no test change needed; the implementation must respect
  them):
  - Locked REFAC-009 sabotages two exact lines of `ztlearn/dl/layers/core.py`, each of which
    must occur exactly once: `return grad @ B.transpose(self.weights.value)` and
    `self.weights.grad = B.transpose(self.inputs) @ grad`. The 2-D path of `Dense.backward`
    keeps both verbatim; a path for higher ranks uses other text. Locked REFAC-004 sabotage
    files wrap `Dense.backward` and scale `weights.grad`.
  - Locked scans over library files outside the backend: no `.T`; no array method calls
    (`.sum`, `.mean`, `.reshape`, `.transpose`, `.astype`, `.copy`, `.max`, ...) on anything
    but `B`; no `out=`; no assignment or augmented assignment to a subscript (this includes
    swapping two items of a Python list); no numpy or torch import; no function imported
    from the backend; no `get_backend`, `set_backend`, `get_differentiation`; no `autodiff`
    import under `ztlearn/dl/`.
  - `tests/unit/NUMPY_ONLY.md` needs a row for every new unit test that uses `numpy_only`.
- Check before Gate A (orchestrator, no evidence log, not part of the delivery): the suite
  was run against a throw-away reference implementation in a scratch copy of `699b9b8`,
  deleted afterwards and not shown to the implementer. FEAT-005 quick set:
  `592 passed, 8 deselected`, including the AC-12 training in all four configurations for
  both layers, so the 0.9 threshold stands as written. The slow AC-15 test ran and passed
  (`12 passed` for that file); the seven slow AC-16 tests were not executed. The quick sets
  of REFAC-004 to REFAC-010 and FEAT-001 to FEAT-004 passed, as did the unit, regression and
  integration tests. The four AC-12 training tests on torch take 15 to 30 seconds each and
  are not marked `slow`, so the quick set takes about 90 seconds.
- Proof assumption: none.

## 16. Approvals

| Gate | By | Date | Notes |
|---|---|---|---|
| A: spec + acceptance tests locked | | | via `scripts/lock-acceptance.sh FEAT-005`; includes section 7 (re-locks of REFAC-004 and REFAC-006) |
| B: human acceptance (if required) | | | Not required (medium risk) |

## 17. Traceability (filled during delivery)

| Req | AC | Implementation files | Tests | Evidence log | Verdict |
|---|---|---|---|---|---|
| FR-01 | AC-01 to AC-03 | | | | |
| FR-02 | AC-04, AC-05, AC-07 | | | | |
| FR-03 | AC-04, AC-06, AC-07 | | | | |
| FR-04 | AC-08 | | | | |
| FR-05 | AC-07, AC-09 | | | | |
| FR-06 | AC-10 | | | | |
| FR-07 | AC-04, AC-05, AC-09 | | | | |
| FR-08 | AC-04, AC-12, AC-13 | | | | |
| FR-09 | AC-14, V-03 | | | | |
| FR-10 | AC-14 to AC-16 | | | | |
