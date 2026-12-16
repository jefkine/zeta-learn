# FEAT-009: MixtureOfExperts layer and a feed_forward argument on TransformerBlock

| Field | Value |
|---|---|
| Task ID | FEAT-009 |
| Risk class | medium |
| Created | 2026-12-16 |
| Status | DRAFT |
| Source | Human request of 2026-12-13 (LLM building blocks as layers: "embedding, attention, multi-head attention, MoE"), step 6 of the plan, first task. |
| Builds on | commit `5acfb2a` (branch `feat-008-shakespeare-gpt`) |

## 1. Problem statement

The library has the transformer block with a fixed feed-forward network. Many current
language models replace that network by a mixture of experts (MoE): several feed-forward
networks ("experts") and a small gate that decides, per token, how much each expert
contributes, often keeping only the best `k`. The library has no such layer, and
`TransformerBlock` cannot take another network in place of `FeedForward`.

This task adds a `MixtureOfExperts` layer written for teaching, and lets a
`TransformerBlock` use it (or any shape-preserving layer) as its feed-forward part.

## 2. Functional requirements

| ID | Requirement |
|---|---|
| FR-01 | `MixtureOfExperts(num_experts, top_k = None, units = None, activation = 'gelu')` acts on the last axis of an input of any rank from 2 and keeps the shape. Its output at a position is the gate-weighted sum of the outputs of `num_experts` `FeedForward` experts at that position. |
| FR-02 | The gate is one `Dense(num_experts)` on the layer's input followed by a softmax over the experts. With `top_k = k` only the `k` experts with the largest gate scores at a position get a weight; the softmax is taken over those `k`, and every other expert has the weight 0 exactly. |
| FR-03 | All weights are in sublayers: `gate` and `expert_0` ... `expert_<E-1>`. The layer owns no parameter. |
| FR-04 | The layer has a hand-written `backward` (manual mode) and trains in `auto` mode on both backends, with the same gradients. The choice of the `k` experts is a constant: no gradient flows through it. |
| FR-05 | `gate_weights` holds the gate weights of the last forward pass for inspection (`None` before the first pass), untraced and not saved. |
| FR-06 | `TransformerBlock` takes a new last argument `feed_forward = None`: a layer that is used as the block's `feed_forward` sublayer in place of the default `FeedForward`. |
| FR-07 | Models with the layer save and load weights like any other. |
| FR-08 | Docs describe the layer and the new argument. |
| FR-09 | Nothing else changes. No backend function is added; `GPT` does not change. |

Out of scope: computing only the selected experts (sparse dispatch); an auxiliary
load-balancing loss; noisy gating; expert capacity limits; experts other than `FeedForward`;
a `GPT` argument for MoE blocks; shared experts; RoPE, weight tying, the KV cache and
cross-attention (later tasks of step 6).

## 3. Non-functional requirements

- **Compatibility.** Existing behaviour stays: a `TransformerBlock` built without
  `feed_forward` has the same sublayers, parameter names, outputs and gradients as before,
  and weight files of existing models load. Version stays 2.0.0.
- **Numerical correctness.** Manual gradients agree with finite differences (float64) and
  with `auto` mode; the torch backend agrees with numpy from the same weights.
- **Simplicity over speed.** Every expert is computed for every position, also with
  `top_k` (the unselected ones are multiplied by 0). The cost is `num_experts` times a
  `FeedForward`; the docstring says so and says what a production MoE does instead. No speed
  criterion.
- **No speed regression elsewhere** is expected because no shared code path changes except
  the constructor and `create_parameters` of `TransformerBlock`.
- **Import and write rules.** As for every library file (CLAUDE.md): backend functions
  only, no in-place write, no question about the backend or the mode.

## 4. Public interface

### MixtureOfExperts (`ztlearn/dl/layers/transformer/mixture.py`)

```text
MixtureOfExperts(num_experts, top_k = None, units = None, activation = 'gelu')
    num_experts  integer of at least 1
    top_k        None (every expert contributes) or an integer with 1 <= top_k <= num_experts
    units        hidden size of each expert (None: 4 * D), as FeedForward
    activation   activation name of each expert, as FeedForward
```

Exported from `ztlearn.dl.layers.transformer` and `ztlearn.dl.layers`.

- Input `(..., D)` of rank 2 or more; `output_shape == input_shape`.
- Sublayers, in this order: `gate` (`Dense(num_experts)`, weights `(D, E)` and bias), then
  `expert_0`, ..., `expert_<E-1>` (each `FeedForward(units, activation)`). Parameter names
  are therefore `<layer>/gate/weights`, `<layer>/gate/bias`,
  `<layer>/expert_<i>/hidden/weights` and so on.
- Forward, at every position, with `s = gate(x)` (shape `(..., E)`):

  ```text
  keep    = every expert                      when top_k is None
            the top_k experts with the largest s, the lower index first on a tie   otherwise
  w       = softmax of s over the experts in keep; 0 exactly for the others
  y       = sum over i of w[i] * expert_i(x)
  ```

  Each row of `w` sums to 1; with `top_k = k` exactly `k` entries of a row are non-zero.
  With `num_experts = 1` the output equals that of the single expert. `training` is passed
  to the sublayers; the layer itself behaves the same in training and inference.
- Backward, for the upstream gradient `g` (same shape as `y`), with `y_i = expert_i(x)`:

  ```text
  g_i     = w[i] * g                                  gradient for expert i's output
  g_w[i]  = sum over the last axis of g * y_i         gradient for w[i]
  g_s     = w * (g_w - sum over i of w[i] * g_w[i])   softmax over the kept experts
  dx      = gate.backward(g_s) + sum over i of expert_i.backward(g_i)
  ```

  The set `keep` is treated as a constant.
- `gate_weights`: `None` before the first forward pass, then an array `(..., E)` of the
  last pass that is not traced and does not share memory with what `backward` reads. It is
  not a buffer and is not saved.

### TransformerBlock (`ztlearn/dl/layers/transformer/block.py`)

```text
TransformerBlock(num_heads, units = None, activation = 'gelu', dropout = 0.0, causal = False,
                 normalization = 'layer', feed_forward = None)
```

- `feed_forward = None`: as before, the sublayer `feed_forward` is
  `FeedForward(units, activation)`.
- `feed_forward = <layer>`: that layer instance (not yet built, not part of a model or of
  another layer) becomes the sublayer `feed_forward`, built for the block's input shape with
  `build_sublayer`. Its `output_shape` must equal the block's input shape. `units` and
  `activation` configure only the default network, so with a layer given they must be left
  at their defaults.
- Everything else about the block (forward, backward, sublayer names and order, dropout,
  `attention_weights`) is unchanged. In `manual` mode the given layer needs a `backward`.

Typical use:

```python
block = TransformerBlock(4, causal = True, feed_forward = MixtureOfExperts(8, top_k = 2))
```

## 5. Inputs, outputs and state changes

| Input | Expected output |
|---|---|
| `MixtureOfExperts(4)` on `(N, T, D)` | output `(N, T, D)`; `gate_weights` `(N, T, 4)`, rows sum to 1, all positive |
| `MixtureOfExperts(4, top_k = 2)` | per position exactly 2 non-zero weights, on the two largest gate scores, summing to 1 |
| `MixtureOfExperts(4, top_k = 4)` | the same output and gradients as `top_k = None` from the same weights |
| `MixtureOfExperts(1)` | output equals `expert_0`'s output; the gate's gradients are 0 |
| `MixtureOfExperts(3)` on `(N, D)` | works (rank 2); on `(N, A, T, D)` works (rank 4) |
| gate weights and bias set to 0, `top_k = None` | every weight is `1 / E`; the output is the mean of the experts |
| equal gate scores, `top_k = 2` | experts 0 and 1 are kept, each with weight 0.5 |
| `TransformerBlock(2)` | exactly as at `5acfb2a` (sublayers, names, values from the same seed) |
| `TransformerBlock(2, feed_forward = MixtureOfExperts(4, top_k = 2))` | sublayer `feed_forward` is that layer; parameters `<block>/feed_forward/gate/weights`, `<block>/feed_forward/expert_0/hidden/weights`, ... |

State: `gate_weights` and the values kept for `backward` change on every forward pass.
Nothing else.

## 6. Architectural constraints

- Files that may change: `ztlearn/dl/layers/transformer/mixture.py` (new),
  `ztlearn/dl/layers/transformer/__init__.py` and `ztlearn/dl/layers/__init__.py` (inserted
  lines only), `ztlearn/dl/layers/transformer/block.py` (the signature, the argument checks,
  the line that builds `feed_forward`, the docstring), `.rst` files under `docs/source/`,
  `CLAUDE.md`, `tests/unit/NUMPY_ONLY.md`, new unit, integration and regression tests, and
  the locked test files of section 7. Any other file only with a reason in the
  implementation report.
- No file under `ztlearn/backend/`, `ztlearn/autodiff/` or `ztlearn/differentiation/`
  changes (locked digests and `__all__` lists). The layer is written with the existing
  backend functions; `masked_softmax` of `layers/attention/functions.py` may be reused.
- `FeedForward`, `GPT`, `Sequential` and the base `Layer` do not change.
- The layer follows the composite contract: sublayers from `create_parameters()` with
  `build_sublayer`, no parameter of its own, `parameters()` and `trainable` through the
  base class.
- Values that must not be traced (the kept set, `gate_weights`) go through `B.detach`.
- No test file under `tests/unit/` contains the text `skip` or `xfail`.
- Code style of `CLAUDE.md`.

## 7. Changes to locked tests of earlier tasks

These need the human's approval at Gate A and a re-lock of each suite named.

| Suite | File | Change | Why |
|---|---|---|---|
| FEAT-006 | `tests/acceptance/FEAT-006/test_structure.py`, `test_ac01_constructor_signatures_and_defaults` | The expected signature of `TransformerBlock` gains `('feed_forward', None)` at the end; the docstring of the test names the new argument and FEAT-009. No other assertion changes. | The test pins the exact argument list of `TransformerBlock`; FR-06 adds one argument with a default that keeps every existing call working. |
| FEAT-006 | `tests/acceptance/FEAT-006/test_changed_tests.py`, `test_ac15_every_inserted_line_names_feat_006_or_one_of_the_four_classes` | The assertion that every line inserted into the two guard files since `69cd74e` names FEAT-006 or one of its four classes is removed (the `stray` check); the test keeps checking that the file gained lines and that the inserted lines together name FEAT-006 and each of the four classes. Its docstring says so and names FEAT-009. The insert-only test next to it is unchanged. | The assertion rejects the guard rows of every later task that adds a layer. Approved by the human on 2026-12-16; the rows inserted for `MixtureOfExperts` are worded plainly, without naming FEAT-006 classes to get past it. |
| REFAC-004 | `tests/acceptance/REFAC-004/test_float_type.py`, `layer_cases()` | Inserted lines only: a float32 case for `MixtureOfExperts`. | The guard requires a case for every layer class exported from `ztlearn.dl.layers`. |
| REFAC-006 | `tests/acceptance/REFAC-006/a6common.py`, `layer_cases()` | Inserted lines only: a configuration for `MixtureOfExperts`. | The guard requires a configuration for every exported layer class with its own `backward`. |

Before Gate A the acceptance-test author searches every acceptance suite (REFAC-004 to
REFAC-010, FEAT-001 to FEAT-008) and the unit, integration and regression tests for
anything else that reacts to: a new exported layer class; a new module in
`ztlearn/dl/layers/transformer/`; a changed `block.py`; inserted lines in the two
`__init__.py` files; and for any digest that pins the three files above. Each is reported;
any further change to a locked file is added to this table for approval.

## 8. Edge cases and failure paths

- `num_experts = 1`; `top_k = 1`; `top_k = num_experts`; equal gate scores (ties);
  rank 2, 3 and 4 inputs; batch of 1; a sequence of length 1; `units = 1`; float32 and
  float64; a different sequence length on a later pass.
- A frozen layer (`trainable = False`) still passes gradients to its input; freezing covers
  the gate and every expert.
- Two `MixtureOfExperts` layers in one model have distinct parameter names; so do two
  blocks with MoE.
- `TransformerBlock` with `feed_forward` and `dropout > 0`; with `normalization = 'rms'`;
  a `feed_forward` layer without `backward` trains in `auto` mode and raises
  `NotImplementedError` in `manual` mode (the base class behaviour).
- Errors: section 9.

## 9. Error handling requirements

`ValueError` with a message naming the argument:

- `MixtureOfExperts`, at construction: `num_experts` not an integer of at least 1 (a bool
  is not accepted); `top_k` not `None` or an integer of at least 1 (a bool is not
  accepted), or larger than `num_experts`; `units` and `activation` as `FeedForward`
  rejects them.
- `TransformerBlock`, at construction: `feed_forward` that is not `None` or a `Layer`
  instance (a class, a string, a number); `feed_forward` given together with `units` other
  than `None` or `activation` other than `'gelu'`.
- `TransformerBlock`, when built: a `feed_forward` layer whose `output_shape` differs from
  the block's input shape; a layer that is already a sublayer of another layer (the
  existing `build_sublayer` error); a layer with an `activation` shorthand (the existing
  `build_sublayer` error).

## 10. Acceptance criteria

Tests are in `tests/acceptance/FEAT-009/`. "Both backends" means numpy and torch; "both
modes" means `manual` and `auto`.

| ID | Criterion | Level | Test type |
|---|---|---|---|
| AC-01 | Structure: `MixtureOfExperts` is exported from both packages; its signature and defaults are those of section 4; sublayers `gate`, `expert_0`... in order with the classes and parameter names and shapes of section 4; the layer owns no parameter; `output_shape == input_shape` for ranks 2 to 4; it defines its own `backward`; the model's `init_method` reaches the sublayers. | MANDATORY | acceptance |
| AC-02 | Forward: for random weights the output equals a reference the test computes itself from the layer's weights (plain numpy: gate scores, kept set, softmax, weighted sum of expert outputs), within `1e-10` in float64 and `1e-4` in float32, for `top_k` None, 1, 2 and `num_experts`, ranks 2 to 4, on both backends; the rows of section 5. | MANDATORY | acceptance |
| AC-03 | Gate weights: `gate_weights` is `None` before the first pass; then has shape `(..., E)`, rows summing to 1 within `1e-6`, exactly `k` non-zero entries per row with `top_k = k`, placed on the `k` largest scores; ties resolve to the lower index; it is not traced, does not alias what `backward` reads (changing it does not change the gradients), and is not in the saved file. | MANDATORY | acceptance |
| AC-04 | Manual gradients: for every parameter and for the input, the gradients of a scalar loss agree with central finite differences in float64 (relative error below `1e-5`), for `top_k` None, 1 and 2, ranks 2 and 3, at points without a tie in the kept set. | MANDATORY | acceptance |
| AC-05 | Modes and backends agree: from the same weights and data, parameter gradients and the input gradient in `manual` and `auto` mode agree within `1e-8` (float64) on numpy and on torch, and torch agrees with numpy within `1e-8`. | MANDATORY | acceptance |
| AC-06 | Training: a small `Sequential` (Embedding, positional layer, `TransformerBlock` with `MixtureOfExperts`, Dense) trained with `scce` on a fixed toy sequence task lowers its loss by a stated factor in a stated number of epochs, on both backends and in both modes; a frozen MoE layer's parameters do not change while the rest trains. | MANDATORY | acceptance |
| AC-07 | `TransformerBlock` with `feed_forward`: the sublayer named `feed_forward` is the given instance; parameter names as in section 5; forward equals the block formula computed by the test from the sublayers; gradients agree with finite differences and between modes and backends; works with `dropout > 0` and `normalization = 'rms'`; a layer with only `forward` trains in `auto` mode and raises `NotImplementedError` in `manual` mode. | MANDATORY | acceptance |
| AC-08 | `TransformerBlock` without `feed_forward` is unchanged: sublayer names and classes, parameter names and shapes as before, and from a fixed seed its output and gradients equal values stored from commit `5acfb2a` (numpy, float64) within `1e-12`. | MANDATORY | acceptance |
| AC-09 | Errors: every case of section 9 raises `ValueError` naming the argument (or the existing `build_sublayer` message). | MANDATORY | acceptance |
| AC-10 | Persistence: a model with MoE blocks saved with `save_weights` and loaded into a fresh model of the same configuration gives the same outputs; a file written on one backend loads on the other; the optimizer state round-trips; a `GPT` weight file written at `5acfb2a` (stored in the suite) still loads and gives the stored output. | MANDATORY | acceptance |
| AC-11 | Static and docs: `mixture.py` and `block.py` pass the static rules (no numpy or torch import, no in-place write, no array-method call, no backend or mode question, no `autodiff` import); the two `__init__.py` files differ from `5acfb2a` by inserted lines only; both backend `__all__` lists are unchanged; `.rst` files under `docs/source/` name `MixtureOfExperts`, `top_k`, `gate_weights` and `feed_forward`; the class docstring states that every expert is computed for every position and cites a reference. | MANDATORY | acceptance |
| AC-12 | Changed locked tests: the four files of section 7 changed only as that section says (stored per-line digests from `5acfb2a`: inserted lines only in the two guard files; in FEAT-006 `test_structure.py` and `test_changed_tests.py` only lines inside the named test differ, and their other tests are unchanged). | MANDATORY | acceptance |
| AC-13 | Suites (`slow`): `tests/unit` and `tests/regression` pass in the four configurations; `tests/integration` and `tests/test_conv_pool.py` pass; `tests/acceptance/FEAT-008` passes in the default configuration (it runs the earlier suites). | MANDATORY | acceptance |
| V-01 | Changes are confined to the files of section 6; `block.py` changed only in the places section 6 lists and its `forward` and `backward` are untouched; no existing test file changed except those of section 7. | MANDATORY | verifier reading |
| V-02 | The class docstring teaches: what the gate does, what `top_k` does, that the kept set gets no gradient, the forward and backward formulas, what this layer leaves out (sparse dispatch, load balancing) and a reference. | OPTIONAL | verifier reading |

## 11. Testing strategy

- **Acceptance**: a numpy reference in the tests for the forward pass; finite differences
  for the manual gradients; mode and backend agreement; stored values for the unchanged
  block.
- **Unit** (implementer): the layer on numpy. **Integration** (implementer): on torch.
- **Regression**: all earlier suites (AC-13).
- **Reading**: V-01, V-02.
- No criterion is `formal`. The only integer decision is "how many experts are kept", and
  it is a validated constructor argument, not a computed value. No criterion is `eval`.

## 12. Security and privacy

No file, network or user data is touched. Weight files keep the existing `.npz` format
without unpickling.

## 13. Risk assessment *(high risk only)*

Not high risk.

## 14. Rollback / recovery plan *(high risk only)*

Not high risk. One commit on its own branch.

## 15. Assumptions and open questions

- Assumption: every expert is computed for every position (dense), also with `top_k`.
  Sparse dispatch needs gather and scatter over a varying number of rows per expert, which
  hides the idea and would need new backend functions.
- Assumption: no auxiliary load-balancing loss. A `Sequential` has one objective and no
  way for a layer to add a loss term; adding one is a separate design. `gate_weights` lets
  a user measure expert usage.
- Assumption: experts are `FeedForward(units, activation)`, all with the same sizes.
- Assumption: one class name, `MixtureOfExperts`, without an `MoE` alias.
- Assumption: the layer lives in `ztlearn/dl/layers/transformer/` because it is a
  replacement for that package's `FeedForward`.
- Assumption: `TransformerBlock` takes a layer instance (not a name or a factory) as
  `feed_forward`, and `GPT` gets no MoE argument in this task; a `Sequential` of blocks
  built by hand is the way to an MoE language model for now.
- Assumption: with a `feed_forward` layer given, non-default `units` or `activation` on the
  block is an error and is not silently ignored.
- Human decision of 2026-12-16 ("accepted, go with the recomennded"): the seven points put
  to the human are accepted as recommended: dense computation of every expert; no
  load-balancing loss in this task; `FeedForward` experts of one size; the single name
  `MixtureOfExperts` in `layers/transformer/mixture.py`; a layer instance as `feed_forward`
  and no `GPT` argument yet; non-default `units` or `activation` with `feed_forward` is an
  error; and the three locked-test changes of section 7. The assumptions above are
  decisions.
- Human decision of 2026-12-16 ("yes, approved, go with the recommended"): the FEAT-006 test
  `test_ac15_every_inserted_line_names_feat_006_or_one_of_the_four_classes` is amended as
  section 7 says, and the two new guard rows are reworded without the workaround the
  acceptance-test author had used to get past it.
- The FEAT-009 suite itself had a test of the same kind (every inserted guard line must name
  `MixtureOfExperts`); it was changed before Gate A to require only that the
  `MixtureOfExperts` case and a FEAT-009 line are among the inserted lines.
- Result of the search of section 7 (2026-12-16): beyond the four files of section 7 no
  locked or existing test file needs a change. Nothing pins FEAT-006 `test_structure.py` or
  `test_changed_tests.py` except the FEAT-006 lock itself; no suite pins `block.py`; the
  line caps of FEAT-004 and FEAT-005 (100) are not reached (12 and 10 lines used).
- Interpretations made by the acceptance tests (recorded before Gate A):
  - AC-02: the reference computes `gelu` (with `math.erf`), `relu` and `tanh` itself; ties
    are resolved by a stable sort of the negated scores.
  - AC-04, AC-05: finite differences use step `1e-6`, `rtol = 1e-5`, `atol = 1e-7`, at
    points where the gap between the k-th and the next gate score is at least 0.05 at every
    position. An expert kept at no position has zero gradients (a missing gradient counts as
    zero). With `num_experts = 1` the gate gradients are at most `1e-12`, or absent in
    `auto` mode.
  - AC-06: the task is reversing a 5-token sequence over 5 symbols; Embedding(5, 16),
    PositionalEmbedding, one `TransformerBlock(2, feed_forward = MixtureOfExperts(4, top_k
    = 2, units = 16))`, `Dense(5)`, `scce`, Adam 0.01, 256 sequences, batch 32, 10 epochs,
    float64. Bound: the last epoch's loss is at most 0.1 times the first and epoch 6 at most
    0.5 times the first; the gate and the experts have moved.
  - AC-08: weights are set from a closed formula on the parameter's name; stored outputs
    and gradients of two block configurations are compared at `1e-12`, plus the
    initializer's draws after `B.seed(123)`.
  - AC-09: the message for `units` or `activation` given with `feed_forward` names `units`
    or `activation`; the shape error names `feed_forward`; a float such as `2.0` is not an
    integer; a failed block build leaves the block without parameters and sublayers, so the
    shape check is made in `create_parameters`.
  - AC-10: the stored `GPT` file is compared within `1e-10` (numpy) and `1e-9` (torch); a
    file from a model with another `num_experts` raises `ValueError` and changes nothing.
  - AC-11: the class docstring has more than 400 characters, the phrases "every expert" and
    "every position", the word "reference" and a URL; the transformer docs page has an
    `automodule` entry for `mixture`.
  - AC-12: the inserted guard rows for `MixtureOfExperts` do not name `TransformerBlock` or
    `FEAT-006`.
- Check before Gate A (orchestrator, no evidence log, not part of the delivery): the suite
  and the changed locked files were run against a throw-away reference implementation in a
  scratch copy of `5acfb2a`, deleted afterwards and not shown to the implementer. FEAT-009
  quick set: `402 passed, 6 deselected`. The quick sets of the fifteen earlier suites
  passed (all fifteen before the amendment of the FEAT-006 test; the nine affected ones
  again after it), as did the unit, regression and integration tests (`757 passed`). The
  six slow AC-13 tests were not executed. The check showed no defect in the tests or the
  spec.

## 16. Approvals

| Gate | By | Date | Notes |
|---|---|---|---|
| A: spec + acceptance tests locked | | | via `scripts/lock-acceptance.sh` for REFAC-004, REFAC-006, FEAT-006, FEAT-009 |
| B: human acceptance (if required) | | | Not required (medium risk) |

## 17. Traceability (filled during delivery)

| Req | AC | Implementation files | Tests | Evidence log | Verdict |
|---|---|---|---|---|---|
| FR-01, FR-02 | AC-01 to AC-03 | | | | |
| FR-03 | AC-01 | | | | |
| FR-04 | AC-04 to AC-06 | | | | |
| FR-05 | AC-03 | | | | |
| FR-06 | AC-07 to AC-09 | | | | |
| FR-07 | AC-10 | | | | |
| FR-08 | AC-11, V-02 | | | | |
| FR-09 | AC-08, AC-11 to AC-13, V-01 | | | | |
