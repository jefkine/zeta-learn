# FEAT-014: CrossAttention layer and DecoderBlock

| Field | Value |
|---|---|
| Task ID | FEAT-014 |
| Risk class | medium |
| Created | 2026-12-17 |
| Status | DRAFT |
| Source | Human request of 2026-12-13 (LLM building blocks as layers), step 6 of the plan, sixth task. Decisions D1 to D4 accepted on 2026-12-17. |
| Builds on | commit `6b848b0` (branch `feat-013-kv-cache`) |

## 1. Problem statement

Every attention layer of the library is self-attention: query, key and value come from the
same sequence. An encoder-decoder transformer (translation, summarising) also needs
cross-attention: the decoder's positions (the queries) attend to the output of the encoder
(keys and values), a second sequence of another length.

Every layer today takes one input. This task adds the first layers with two inputs: a
`CrossAttention` layer, and the `DecoderBlock` that uses it (causal self-attention,
cross-attention, feed-forward). The encoder-decoder model that feeds them is a later task
(FEAT-015).

## 2. Functional requirements

| ID | Requirement |
|---|---|
| FR-01 | A layer `CrossAttention(num_heads)` takes the pair `[x, context]`, `x` of shape `(N, T, D)` and `context` of shape `(N, S, C)`, and returns `(N, T, D)`: multi-head scaled dot-product attention with the queries from `x` and the keys and values from `context` (section 4). |
| FR-02 | Its hand-written `backward(grad)` returns the pair `[grad_x, grad_context]` and sets the parameter gradients; in `auto` mode the same gradients come from `forward`. |
| FR-03 | A layer `DecoderBlock(num_heads, units = None, activation = 'gelu', dropout = 0.0, causal = True, normalization = 'layer')` takes the pair `[x, context]` and returns `(N, T, D)`: a pre-norm block of self-attention on `x`, cross-attention to `context` and a feed-forward network, each added back to its input (section 4). Its hand-written `backward` returns the pair of gradients. |
| FR-04 | Both layers are composites: all weights are in sublayers built with `build_sublayer`; they own no parameter. Both are exported from their package and from `ztlearn.dl.layers`. |
| FR-05 | Both work on both backends and in both differentiation modes, with the same results, and can be used inside a composite layer of a model trained with `fit`. |
| FR-06 | Docs describe the two layers and the two-input convention. |
| FR-07 | Nothing else changes. No backend function is added. Existing layers and models are unchanged. |

Out of scope: the encoder-decoder model and its example (FEAT-015); a KV cache for
cross-attention (decided with FEAT-015); padding masks; a causal mask or `rotary` in
`CrossAttention`; `rotary` or a `feed_forward` argument on `DecoderBlock`; two-input support
in `Sequential.add`, `Stack`, `Residual`, `Trainer` or the engines.

## 3. Non-functional requirements

- **Correctness.** Forward equals the formulas of section 4 computed with numpy; the
  hand-written gradients agree with finite differences and with `auto` mode; torch agrees
  with numpy from the same weights.
- **Compatibility.** Every existing call works unchanged; weight files of existing models
  are unaffected. Version stays 2.0.0.
- **Import and write rules.** As for every library file (CLAUDE.md).

## 4. Public interface

### The two-input convention

A two-input layer receives its two arrays as a pair: `forward(inputs, training = False)`
with `inputs` a list or tuple of exactly two arrays `[x, context]`. `backward(grad)` takes
the gradient of the output and returns the list `[grad_x, grad_context]`.

- `build(input_shape)` takes a pair of per-sample shapes `[(T, D), (S, C)]`; `input_shape`
  is then the tuple `((T, D), (S, C))` and `output_shape` is `(T, D)`.
- A pass may use any `T >= 1` and `S >= 1` (as the existing attention layers accept any
  length); `D` and `C` are fixed at build. `N` must be equal in the two arrays.
- A two-input layer is used from the `forward` of a composite layer (which passes the pair
  and handles the two returned gradients), or directly. `Sequential.add`, `Stack` and
  `Residual` chain one array and are not changed: adding a two-input layer to them fails at
  build with the `ValueError` of section 9.

### CrossAttention (`ztlearn/dl/layers/attention/cross.py`)

```text
CrossAttention(num_heads)
```

Sublayers, all `Dense` without bias change from the existing convention (as in
`MultiHeadAttention`): `query` (`Dense(D)` on `x`), `key` and `value` (`Dense(D)` on
`context`, so they map `C` to `D`), `output` (`Dense(D)`). `num_heads` must divide `D`;
the head size is `d = D / num_heads`.

Forward, with `split` the split of the last axis into heads `(N, h, ., d)`:

```text
Q = split(query(x))            (N, h, T, d)
K = split(key(context))        (N, h, S, d)
V = split(value(context))      (N, h, S, d)
A = softmax(Q K^T / sqrt(d))   (N, h, T, S), over the S context positions, no mask
y = output(join(A V))          (N, T, D)
```

- It uses the functions of `attention/functions.py` (`attend`, `attend_backward`) without
  changing them.
- `attention_weights`: `None` before the first pass, then an untraced copy of `A`,
  `(N, h, T, S)`; not saved.
- Backward: `grad_x` is what `query.backward` returns; `grad_context` is the sum of what
  `key.backward` and `value.backward` return.
- The docstring gives the formulas and cites Vaswani et al., 2017.

### DecoderBlock (`ztlearn/dl/layers/transformer/decoder.py`)

```text
DecoderBlock(num_heads, units = None, activation = 'gelu', dropout = 0.0, causal = True, normalization = 'layer')
```

Arguments are checked as in `TransformerBlock` (same errors). Sublayers, in this order:
`norm_1`, `attention` (`MultiHeadAttention(num_heads, causal = causal)`), `norm_2`,
`cross_attention` (`CrossAttention(num_heads)`), `norm_3`, `feed_forward`
(`FeedForward(units, activation)`), and only when `dropout > 0`: `dropout_1`, `dropout_2`,
`dropout_3`. `normalization` is `'layer'` or `'rms'`.

Forward (the `drop_i` are the identity when `dropout = 0`):

```text
a = x + drop_1(attention(norm_1(x)))
b = a + drop_2(cross_attention([norm_2(a), context]))
y = b + drop_3(feed_forward(norm_3(b)))
```

- The context is used as given: the block does not normalise it (in a pre-norm model the
  encoder ends with its own normalisation).
- With `causal = True` (the default) the output at a position does not depend on `x` after
  it; every position sees the whole context.
- `attention_weights` is that of the `attention` sublayer and `cross_attention_weights`
  that of the `cross_attention` sublayer (`None` before the first pass).
- Backward returns `[grad_x, grad_context]`; `grad_context` is the one the `cross_attention`
  sublayer returns.
- Several blocks may be given the same context array; the caller adds their context
  gradients.

### Exports

`CrossAttention` from `ztlearn.dl.layers.attention` and `ztlearn.dl.layers`;
`DecoderBlock` from `ztlearn.dl.layers.transformer` and `ztlearn.dl.layers`.

## 5. Inputs, outputs and state changes

| Input | Expected output |
|---|---|
| `CrossAttention(2)` built on `[(5, 8), (7, 6)]`, `forward([x, c])` with `x (3, 5, 8)`, `c (3, 7, 6)` | `(3, 5, 8)`; `attention_weights` `(3, 2, 5, 7)`, rows summing to 1 |
| the same layer, `x (3, 2, 8)`, `c (3, 11, 6)` | `(3, 2, 8)` |
| `backward(g)` after it | `[gx, gc]` with the shapes of `x` and `c`; gradients on the eight `Dense` parameters |
| `DecoderBlock(2)` built on `[(5, 8), (7, 8)]` | sublayers `norm_1, attention, norm_2, cross_attention, norm_3, feed_forward`; no own parameter |
| `Sequential().add(CrossAttention(2, ...))` after a layer with output `(5, 8)` | `ValueError` (section 9) |

State: the arrays kept for `backward` and the attention weights, as in the existing
attention layers.

## 6. Architectural constraints

- New files: `ztlearn/dl/layers/attention/cross.py`,
  `ztlearn/dl/layers/transformer/decoder.py`, unit and integration tests. Changed: the
  three `__init__.py` files (`layers/attention`, `layers/transformer`, `layers`), `.rst`
  files under `docs/source/`, `CLAUDE.md`, `tests/unit/NUMPY_ONLY.md` if needed, and the
  locked files of section 7. Any other file only with a reason in the implementation
  report.
- `attention/functions.py`, `multihead.py`, `block.py`, `base.py`, `containers.py`, the
  models, `Trainer`, the backend, autodiff and differentiation packages do not change.
- The layers keep nothing that the engines' `release` cannot clear: after a training step
  in `auto` mode no traced value stays on a layer. In particular the input pair is not
  kept as a list attribute.
- No test file under `tests/unit/` contains the text `skip` or `xfail`. No existing test
  file changes except those of section 7.
- Code style of `CLAUDE.md`.

## 7. Changes to locked tests of earlier tasks

These need the human's approval and a re-lock of each suite named.

| Suite | File | Change | Why |
|---|---|---|---|
| REFAC-004 | `tests/acceptance/REFAC-004/test_float_type.py` | Inserted lines only: the table of float32 cases covers the two new classes, either by a case that wraps the layer in a small composite defined there, or by naming them as two-input layers covered by FEAT-014. | The test requires a case for every layer class exported from `ztlearn.dl.layers`. |
| REFAC-006 | `tests/acceptance/REFAC-006/a6common.py` | Inserted lines only, the same for its table of layer cases. | The same guard. |
| FEAT-012 | `tests/acceptance/FEAT-012/test_static_docs.py`, the test `test_ac12_the_layer_packages_export_the_names_of_ae180a0` | Every stored name must still be present in each package; names added by a later task are tolerated; the docstring says so. Nothing else in the file changes. | The test requires the public names of the three layer packages to be exactly those of `ae180a0`; this task exports two classes and adds two modules. Found by the search below and approved as D6. |

Before Gate A the acceptance-test author searches every acceptance suite (REFAC-004 to
REFAC-010, FEAT-001 to FEAT-013) and the unit, integration, regression and verification
tests for anything else that reacts to: two more classes exported from
`ztlearn.dl.layers`, `ztlearn.dl.layers.attention` or `ztlearn.dl.layers.transformer`
(lists of exported names, such as FEAT-012 `test_signatures.py` and
`exports_ae180a0.json`, and FEAT-013 `test_interface.py`); new files in those two packages;
changed `__init__.py` files (digests, line pins). Each is reported; any further change to a
locked file is added to this table for approval before it is made. If a locked check
rejects a plain change, the check is reported for amendment, not worked around.

## 8. Edge cases and failure paths

- `T` and `S` equal and different; `S = 1`; `T = 1`; `C` equal to and different from `D`;
  1, 2 and more heads; batch 1 and more; a pass with other lengths than at build.
- float32 and float64; both backends; both modes.
- `DecoderBlock` with each `normalization`, with `dropout` 0 and above 0 (training and
  not), `causal` true and false, `units` given and default.
- Causality of the block in `x`; dependence of every position on every context position.
- The same context given to two blocks; the context gradient of each.
- `trainable = False` on the layer (no parameter gradient, the pair of gradients still
  returned); `parameters()` order; names of sublayers and parameters; rebuilding.
- A composite layer (defined in the test) that owns an encoder part and a `DecoderBlock`
  and feeds it `[x, memory]`, inside a `Sequential`: `fit` lowers the loss in both modes on
  both backends, `save_weights` / `load_weights` restore it, and no traced value is left
  after a step.
- Errors: section 9.

## 9. Error handling requirements

All `ValueError` unless stated; constructor errors are raised by the constructor, shape
errors at build, input errors by `forward`.

- `num_heads` not an integer of at least 1 (a bool is refused): the message of
  `MultiHeadAttention`.
- `DecoderBlock`: `units`, `activation`, `dropout`, `causal`, `normalization` as in
  `TransformerBlock`.
- Build with an input shape that is not a pair of two shapes of length 2 (for example the
  single shape `(5, 8)` that `Sequential.add` passes): the message says that the layer
  needs the two shapes `[(T, D), (S, C)]` and shows what it got.
- `num_heads` not dividing `D`: the message of `MultiHeadAttention`, with both numbers.
- `DecoderBlock`: no further shape condition (`C` may differ from `D`).
- `forward` with `inputs` that is not a list or tuple of two arrays: the message says that
  the layer takes `[x, context]`.
- `forward` with different batch sizes in `x` and `context`: both sizes in the message.

## 10. Acceptance criteria

Tests are in `tests/acceptance/FEAT-014/`. "Both backends" means numpy and torch; "both
modes" means `manual` and `auto`.

| ID | Criterion | Level | Test type |
|---|---|---|---|
| AC-01 | Interface and structure: the two classes are exported as in section 4, with the stated constructor arguments (leading names and defaults); sublayer names, order and types as stated; no own parameter; parameter names `<layer>/<sublayer>/weights` and `/bias`; `input_shape`, `output_shape`; `attention_weights` and `cross_attention_weights` `None` before the first pass. | MANDATORY | acceptance |
| AC-02 | `CrossAttention` forward: output and `attention_weights` equal the formula of section 4 computed with numpy from the layer's weights, within `1e-10` (float64) for the cases of section 8, on both backends; float32 within `1e-4` and the result is float32. | MANDATORY | acceptance |
| AC-03 | `CrossAttention` gradients: in `manual` mode the returned `[grad_x, grad_context]` and every parameter gradient agree with central finite differences of a scalar function of the output (float64, relative `1e-6`), on both backends; `auto` mode and torch give the same gradients within `1e-9`. | MANDATORY | acceptance |
| AC-04 | `DecoderBlock` forward: the output equals the three lines of section 4 composed in the test from the block's own sublayers, and a numpy formula of the whole block from its weights, within `1e-10`, for each `normalization`, with dropout 0, and in inference with dropout above 0; with `causal = True` changing `x` after position `t` leaves outputs up to `t` unchanged, and changing any context position changes every output position. | MANDATORY | acceptance |
| AC-05 | `DecoderBlock` gradients: as AC-03 for the block (inputs, context and every parameter), with dropout 0; with dropout above 0 in training, `manual` and `auto` agree from the same seed. | MANDATORY | acceptance |
| AC-06 | Composition and training: the composite of section 8 trains with `fit` in both modes on both backends (the loss after training is below the loss before, and `manual` and `auto` give the same first-step gradients within `1e-9`); two blocks given the same context give context gradients whose sum is the finite-difference gradient; `save_weights` then `load_weights` into a fresh model gives equal outputs; after a training step no traced value is found on any layer. | MANDATORY | acceptance |
| AC-07 | `trainable` and rebuilding: with `trainable = False` no parameter gradient is set and the pair is still returned; building again gives new parameters and clears `attention_weights`. | MANDATORY | acceptance |
| AC-08 | Errors: every case of section 9 raises `ValueError` with the stated content. | MANDATORY | acceptance |
| AC-09 | Unchanged: `functions.py`, `multihead.py`, `block.py`, `base.py` and `containers.py` are byte-identical to `6b848b0` (digests); outputs and gradients of `MultiHeadAttention`, `TransformerBlock` and a `GPT` equal values stored from `6b848b0` within `1e-12`; both backend `__all__` lists are unchanged. | MANDATORY | acceptance |
| AC-10 | Static and docs: the two new files pass the static rules of the library; each class docstring gives its formulas and cites Vaswani et al., 2017; `.rst` pages name `CrossAttention` and `DecoderBlock`, the pair `[x, context]` and `cross_attention_weights`. | MANDATORY | acceptance |
| AC-11 | Changed locked tests: the REFAC-004 and REFAC-006 files of section 7 differ from `6b848b0` by inserted lines only; the FEAT-012 file differs only inside the named test; the sets of test functions are unchanged; the named test passes and the two REFAC suites' quick sets pass. | MANDATORY | acceptance |
| AC-12 | Suites (`slow`): `tests/unit` and `tests/regression` pass in the four configurations; `tests/integration` and `tests/test_conv_pool.py` pass; `tests/acceptance/FEAT-013` passes in the default configuration (it runs the earlier suites). | MANDATORY | acceptance |
| V-01 | Changes are confined to the files of section 6; the files it lists as unchanged are untouched; no existing test file changed except those of section 7. | MANDATORY | verifier reading |

## 11. Testing strategy

- **Acceptance**: numpy formulas written in the tests; finite differences; agreement of
  modes and backends; a trained composite; stored values for the unchanged layers.
- **Unit** (implementer): numpy. **Integration** (implementer): torch.
- **Regression**: all earlier suites (AC-12).
- **Reading**: V-01. No manual run: nothing user-visible beyond the layers exists yet.
- No criterion is `formal` (no integer decision is added) and none is `eval`.

## 12. Security and privacy

No file, network or user data is touched.

## 13. Risk assessment *(high risk only)*

Not high risk.

## 14. Rollback / recovery plan *(high risk only)*

Not high risk. One commit on its own branch.

## 15. Assumptions and open questions

Decisions accepted by the human on 2026-12-17 ("yes"):

- D1: two tasks; this one is the layers, FEAT-015 the encoder-decoder model and example.
- D2: two-input layers take the pair `[x, context]` and `backward` returns the pair of
  gradients; `Trainer`, the engines, `base.py` and the containers do not change.
- D3: `CrossAttention` is multi-head with `Dense` sublayers; no causal mask, no `rotary`,
  no padding mask; the context may have another length and feature size.
- D4: no KV cache for cross-attention in this task.

Accepted by the human on 2026-12-17 ("yes"):

- D5: the locked-test changes of section 7 (re-lock of REFAC-004 and REFAC-006).
- D6 (accepted 2026-12-17, "yes"): the FEAT-012 change of section 7 (re-lock of FEAT-012).

Other assumptions:

- `DecoderBlock` has `causal = True` by default and takes no `rotary` or `feed_forward`
  argument; they can be added later after the existing arguments.
- The block does not normalise the context.

- Result of the search of section 7 (2026-12-17): beyond the three files of section 7 no
  locked or existing test file needs a change. The FEAT-012 export test was found by the
  search and approved as D6. The two REFAC files are pinned insert-only by per-line digests
  in FEAT-003, FEAT-004, FEAT-005, FEAT-006, FEAT-009 and FEAT-011; the inserts satisfy
  them.
- Constraints found by the search (the implementation must respect them):
  - `layers/__init__.py` is pinned insert-only by FEAT-006 and FEAT-009, and
    `transformer/__init__.py` by FEAT-009: add lines, change none.
  - The scanners of FEAT-005 and FEAT-006 read every `*.py` of the `attention/` and
    `transformer/` packages: the two new files follow the library rules (no augmented or
    subscript assignment, no array-method calls, no import of functions from the backend,
    no import of optimizers or models).
  - FEAT-013 requires that no other exported layer class has `start_cache`, `stop_cache`
    or `cached_length`: the two new classes do not get them (D4).
- Interpretations made by the acceptance tests (recorded before Gate A):
  - The REFAC-004 and REFAC-006 rows wrap the two-input layer in a small composite defined
    in those files that feeds it `[x, x]` and adds the two returned gradients.
  - `backward` of both layers returns a `list` of two arrays (section 4 says "the list").
  - Tolerances: finite differences `max|got - ref| <= 1e-6 * max(1, max|ref|)` with step
    `1e-6`; modes and backends `1e-9`; stored values `1e-12` (`auto` mode `1e-10`).
  - `attention_weights` and `cross_attention_weights` are untraced right after a traced
    forward pass, not only after `release`.
  - Errors: the constructor messages and the heads-do-not-divide message equal those of
    `MultiHeadAttention` / `TransformerBlock` for the same value (`D` is the last number of
    the first shape); a bad build shape names `(T, D)` and `(S, C)` and shows every integer
    of the shape it got, and leaves the layer without parameters; a non-pair `forward`
    names `[x, context]`; a batch mismatch gives both sizes; the layer is usable after a
    refused `forward`.
  - Docstrings: at least 400 characters. `CrossAttention`: the words `query`, `key`,
    `value`, `output`, `context`, `softmax`, `attention_weights`, `grad_context`, the text
    `sqrt(d)`, `[x, context]`, the score formula with `K^T`, Vaswani 2017 with the arXiv
    link. `DecoderBlock`: the sublayer names, `dropout_1`, `dropout_3`, `drop_1` to
    `drop_3`, `attention_weights`, `cross_attention_weights`, `causal`, `normalization`,
    the three lines `a = x +`, `b = a +`, `y = b +`, that the context is not normalised,
    and the same citation.
  - Docs: one `.rst` page names `CrossAttention` with `[x, context]` and `grad_context` or
    "gradients"; one names `DecoderBlock` with `cross_attention_weights` and "two-input";
    one says that `Sequential`, `Stack` and `Residual` do not take such a layer.
  - The composite of AC-06 is a `TransformerBlock` encoder plus a `DecoderBlock` on
    `[x, memory]`, defined in the tests; its own backward is checked with a stand-in
    two-input layer that uses none of the new code.
- Not specified and not tested: a feature size in a pass that differs from the build;
  `forward` before `build`; lists inside the pair of shapes given to `build`; whether a
  rebuilt frozen layer stays frozen.
- Check before Gate A (orchestrator, no evidence log, not part of the delivery): the suite
  and the three changed locked files were run against a throw-away reference
  implementation in a scratch copy of `6b848b0`, deleted afterwards and not shown to the
  implementer. FEAT-014 quick set: `373 passed, 1 failed, 6 deselected`; the one failure is
  the `DecoderBlock` docstring test, which the reference's short docstring does not meet
  (it lacks required words). The quick sets of the twenty earlier suites passed (REFAC-004
  `1277 passed`, REFAC-006 `541 passed`, FEAT-012 `462 passed` with the D6 change,
  FEAT-013 `663 passed`), as did the unit, integration and regression tests with
  `tests/test_conv_pool.py` (`910 passed`) and the verifiers' tests of FEAT-007 to
  FEAT-013 (`102`, `53`, `110`, `40`, `55`, `126`, `103 passed`). The reference's
  hand-written gradients of a `DecoderBlock` agreed with finite differences to 4e-9 on both
  backends. The six slow AC-12 tests were not executed. On the real tree (feature missing)
  the quick set printed `325 failed, 49 passed, 6 deselected`
  (`.work/FEAT-014/evidence/20261217T174032Z-run-acceptance.log`).

## 16. Approvals

| Gate | By | Date | Notes |
|---|---|---|---|
| A: spec + acceptance tests locked | | | via `scripts/lock-acceptance.sh` for REFAC-004, REFAC-006, FEAT-012 and FEAT-014 |
| B: human acceptance (if required) | | | Not required (medium risk) |

## 17. Traceability (filled during delivery)

| Req | AC | Implementation files | Tests | Evidence log | Verdict |
|---|---|---|---|---|---|
| FR-01 | AC-01, AC-02, AC-08 | | | | |
| FR-02 | AC-03 | | | | |
| FR-03 | AC-04, AC-05, AC-08 | | | | |
| FR-04 | AC-01, AC-07 | | | | |
| FR-05 | AC-03, AC-05, AC-06 | | | | |
| FR-06 | AC-10 | | | | |
| FR-07 | AC-09, AC-11, AC-12, V-01 | | | | |
