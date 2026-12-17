# FEAT-011: Weight tying (TiedDense layer and GPT tie_weights)

| Field | Value |
|---|---|
| Task ID | FEAT-011 |
| Risk class | medium |
| Created | 2026-12-17 |
| Status | DRAFT |
| Source | Human request of 2026-12-13 (LLM building blocks as layers), step 6 of the plan, third task. "proceed with the next tasks", 2026-12-17. |
| Builds on | commit `c42e7ff` (branch `feat-010-gpt-moe`) |

## 1. Problem statement

A language model reads tokens through an embedding matrix `E` of shape `(V, D)` and writes
token scores through an output matrix of shape `(D, V)`. GPT-2 and most later models use
one matrix for both: the output scores are `h @ E^T`. This is called weight tying. It
removes `V * D` parameters and usually trains as well or better.

In ztlearn a `Parameter` belongs to one layer and its name must be unique in a model, so
two layers cannot simply hold the same matrix. `GPT` therefore ends in its own
`Dense(vocab_size)`.

This task adds a layer that computes the output scores from the weights of an `Embedding`
layer without owning a parameter, and a `GPT` argument and an example option that use it.

## 2. Functional requirements

| ID | Requirement |
|---|---|
| FR-01 | A new layer `TiedDense(source)`, exported from `ztlearn.dl.layers`. `source` is an `Embedding` layer. On an input `(..., D)` it returns `inputs @ transpose(source.weights)` of shape `(..., V)`. It owns no parameter and has no bias. |
| FR-02 | In `manual` mode the gradient of the shared matrix is the sum of the two uses: the `Embedding` layer adds the gradient that `TiedDense.backward` computed to its own. In `auto` mode nothing special is needed. The two modes and the two backends agree. |
| FR-03 | An `Embedding` that no `TiedDense` uses behaves exactly as before. |
| FR-04 | `GPT` takes a new last argument `tie_weights = False`. With `True` its last layer is `TiedDense(<its Embedding layer>)` instead of `Dense(vocab_size)`. With `False` the model is exactly as before. The value is kept as the attribute `tie_weights`. |
| FR-05 | Everything else about `GPT` (`compile`, `fit`, `generate`, `save_weights`, `load_weights`, experts, both modes, both backends) works with tied weights. |
| FR-06 | `examples/text/shakespeare/shakespeare_gpt.py` takes the flag `--tie-weights` and passes it to `GPT`. Without it the output is unchanged. |
| FR-07 | Docs describe the layer, the argument and the option. |
| FR-08 | Nothing else changes. No backend function is added. |

Out of scope: a bias on the tied output; tying to anything but an `Embedding`; tying
between two models; a scale factor on the tied output; the KV cache, RoPE and
cross-attention (later tasks of step 6).

## 3. Non-functional requirements

- **Compatibility.** Every existing call works unchanged; the new `GPT` argument is last
  and defaults to `False`. Weight files of existing models load. Version stays 2.0.0.
- **Numerical correctness.** Gradients agree with central finite differences, `manual`
  with `auto`, torch with numpy. A `GPT` with `tie_weights = True` equals, from the same
  weights, a `Sequential` assembled by hand from the same layers.
- **Run time of the example.** With `--tie-weights` and otherwise default options, on numpy
  with 4 threads, the example finishes in under 25 minutes on the development machine
  (V-01).
- **Import and write rules.** As for every library file (CLAUDE.md).

## 4. Public interface

### TiedDense (`ztlearn/dl/layers/embedding.py`, next to `Embedding`)

```text
TiedDense(source)

    source   an Embedding layer; its weights (V, D) are used transposed as the output matrix
```

- Input `(..., D)` of any rank from 2, with `D = source.output_dim`; output
  `(..., V)` with `V = source.input_dim`; `output_shape = input_shape[:-1] + (V,)`.
- Forward: `y = x @ transpose(source.weights.value)`. The weights are read at each call, so
  the layer always uses the current values of the `Embedding` (after an optimizer step or a
  `load_weights`).
- No parameter: `parameters()` is `[]`; the layer adds nothing to a weight file; it is
  shown with 0 parameters in `summary`. No `weight_initializer`, no `activation` argument.
- Backward (`manual` mode), with `X` the input and `G` the incoming gradient flattened to
  rows: the gradient of the shared matrix from this use is `transpose(G) @ X`, of shape
  `(V, D)`; the returned input gradient is `G @ source.weights.value`.
- How the two gradients meet (`manual` mode): `TiedDense.backward` hands its `(V, D)`
  gradient to the source (`source.tied_gradient`, added to what is already there, so
  several `TiedDense` layers can use one `Embedding`). `Embedding.backward`, which runs
  later because the `Embedding` is earlier in the model, sets
  `weights.grad = <its own gradient> + tied_gradient` and clears `tied_gradient`.
  `Embedding.forward` also clears it, so nothing is carried from one pass to the next.
  A frozen `Embedding` (`trainable = False`) gets no gradient, as before; `TiedDense` then
  hands over nothing.
- Use: the `TiedDense` layer must come after its source in the same model. The
  constructor refuses a `source` that is not an `Embedding`; `build` refuses a source that
  is not built yet and an input whose last axis is not `source.output_dim` (section 9).

### Embedding (`ztlearn/dl/layers/embedding.py`)

- New attribute `tied_gradient`, `None` except between the `backward` of a `TiedDense`
  that uses the layer and the layer's own `backward` in the same pass.
- No other change: arguments, parameter name, forward values and, without a `TiedDense`,
  gradients are as before.

### GPT (`ztlearn/dl/models/gpt.py`)

```text
GPT(vocab_size, max_length, embedding_dim, num_layers, num_heads, units = None,
    activation = 'gelu', dropout = 0.0, normalization = 'layer', positional = 'learned',
    init_method = 'glorot_uniform', model_name = 'ztlearn_gpt', layer_prefix = '',
    num_experts = None, expert_top_k = None, tie_weights = False)

    tie_weights   False (the model ends in Dense(vocab_size), as before) or True (it ends in
                  TiedDense(<the model's Embedding layer>))
```

- `tie_weights = True`: the last `add` is `TiedDense(embedding)` where `embedding` is the
  `Embedding` instance added first. The layer is named `<prefix>tieddense_1`; the model has
  no `<prefix>dense_1/weights` and no `<prefix>dense_1/bias`, so it has `V * D + V` fewer
  parameters. All other layers are the same.
- Attribute `model.tie_weights` (a bool).
- A weight file of a tied model does not load into an untied one and the other way round
  (the existing `load_weights` error for missing or unknown names).

### The example (`examples/text/shakespeare/shakespeare_gpt.py`)

| Option | Default | Meaning |
|---|---|---|
| `--tie-weights` | off | a flag (no value): use the embedding matrix as the output matrix |

It maps to `tie_weights = args.tie_weights`. The three kinds of output line and their
format are unchanged; `parameters=` in the run line is the smaller count.

## 5. Inputs, outputs and state changes

| Input | Expected output |
|---|---|
| `Sequential` of `Embedding(10, 4, input_length = 5)` then `TiedDense(embedding)` | output `(N, 5, 10)`; one parameter `embedding_1/weights`; after a `manual` backward its gradient equals the `auto` gradient and finite differences |
| `GPT(10, 8, 16, 2, 4)` | exactly as at `c42e7ff` |
| `GPT(10, 8, 16, 2, 4, tie_weights = True)` | same layers except the last, which is a `TiedDense` whose `source` is `model.layers[0]`; logits `(N, T, 10)`; `10 * 16 + 10` fewer parameters |
| `GPT(..., num_experts = 3, tie_weights = True)` | works; experts and tying together |
| the example with `--tie-weights` and small options | exit 0; the usual lines; `parameters=` equals the count of the same `GPT` built by hand |
| the example without the flag | the same lines as before this task for the same options and seed |

State: `Embedding.tied_gradient` (section 4). Nothing is saved to weight files for it.

## 6. Architectural constraints

- Files that may change: `ztlearn/dl/layers/embedding.py` (the new class; in `Embedding`
  the `tied_gradient` attribute and the lines of `forward` and `backward` that clear and
  add it), `ztlearn/dl/layers/__init__.py` (the export), `ztlearn/dl/models/gpt.py` (the
  signature, the check, the import, the last `add`, the attribute, the docstring),
  `examples/text/shakespeare/shakespeare_gpt.py` (the flag, the `GPT` call, comments),
  `.rst` files under `docs/source/`, `CLAUDE.md`, `tests/unit/NUMPY_ONLY.md`, new unit,
  integration and regression tests, and the locked test files of section 7. Any other file
  only with a reason in the implementation report.
- No file under `ztlearn/backend/`, `ztlearn/autodiff/` or `ztlearn/differentiation/`
  changes. `generate` and `models/decisions.py` do not change. `ztlearn/dl/layers/core.py`
  does not change.
- `TiedDense` is written against the backend (`B.matmul`, `B.transpose`, `B.reshape`), with
  no in-place write. `gpt.py` still defines exactly one class and no layer.
- The example keeps the rules of FEAT-008.
- No test file under `tests/unit/` contains the text `skip` or `xfail`. No existing test
  file changes except those of section 7.
- Code style of `CLAUDE.md`.

## 7. Changes to locked tests of earlier tasks

These need the human's approval at Gate A and a re-lock of each suite named.

| Suite | File | Change | Why |
|---|---|---|---|
| REFAC-004 | `tests/acceptance/REFAC-004/test_float_type.py`, `layer_cases()` | Inserted lines only: a float32 case for `TiedDense` (an `Embedding` followed by a `TiedDense` on it). | The suite requires a case for every layer class exported from `ztlearn.dl.layers`. |
| REFAC-006 | `tests/acceptance/REFAC-006/a6common.py`, `layer_cases()` | Inserted lines only: a configuration for `TiedDense` (on a built `Embedding`). | The suite requires a configuration for every exported layer class with its own `backward`. |
| FEAT-007 | `tests/acceptance/FEAT-007/test_structure.py`, `test_ac01_the_constructor_signature_and_defaults_are_those_of_section_4` | The test compares the first 15 argument names and their defaults with the present lists, instead of the whole list, so arguments added after `expert_top_k` are tolerated; the docstring says so. No expected name or default is removed. | The test pins the exact argument list of `GPT`; FR-04 adds an argument. Comparing the first 15 means later tasks that add an argument need no further change here. |
| FEAT-010 | `tests/acceptance/FEAT-010/test_changed_tests.py`, the test that reads the body of the FEAT-007 test above | The text it looks for (`assert names == [`) is changed to the new form of that line. Nothing else. | It pins the wording of the FEAT-007 test that this task changes. |

Before Gate A the acceptance-test author searches every acceptance suite (REFAC-004 to
REFAC-010, FEAT-001 to FEAT-010) and the unit, integration, regression and verification
tests for anything else that reacts to: a changed `embedding.py` (digests, line pins,
scans); a new exported layer class; one more argument on `GPT`; one more option in the
example; and any digest that pins the four files above (changes to the two guard files
must be insertions only). Each is reported; any further change to a locked file is added
to this table for approval. A new row is worded plainly; if a locked check rejects plain
wording, the check is reported for amendment, not worked around.

## 8. Edge cases and failure paths

- `TiedDense` on rank 2, 3 and 4 inputs; a token used several times in a batch; a token of
  the vocabulary that does not occur in the batch (its row still gets the output-side
  gradient).
- Two `TiedDense` layers on one `Embedding`: the three gradients are summed.
- A frozen `Embedding`: no gradient is set, `tied_gradient` is `None` after the pass, and
  the input gradient of `TiedDense` is still returned.
- Two passes in a row: the second gradient does not contain the first.
- A forward pass without a backward pass (`predict`, `generate`) leaves `tied_gradient`
  `None`.
- `GPT` with `tie_weights = True` together with `dropout > 0`, `normalization = 'rms'`,
  `positional = 'sinusoidal'`, experts, `num_layers = 1`; two models with different
  `layer_prefix` in one process; `generate` (greedy, sampling, long prompt); freezing.
- Save and load of a tied model, with optimizer state, across backends; tied and untied
  files are refused in both directions with the target unchanged.
- Errors: section 9.

## 9. Error handling requirements

`ValueError`:

- `TiedDense(source)` when `source` is not an `Embedding` instance (at construction; the
  message names `source`);
- `TiedDense.build` when the source has not been built (it has no weights yet), and when
  the last axis of the input shape is not `source.output_dim` (the message gives both
  sizes);
- `GPT(..., tie_weights = x)` when `x` is not a bool (the message names `tie_weights`),
  before any layer is added.

The example: `--tie-weights` takes no value; argparse's own error applies to a misuse.

## 10. Acceptance criteria

Tests are in `tests/acceptance/FEAT-011/`. "Both backends" means numpy and torch; "both
modes" means `manual` and `auto`.

| ID | Criterion | Level | Test type |
|---|---|---|---|
| AC-01 | `TiedDense` is exported from `ztlearn.dl.layers`, is a `Layer`, takes exactly one argument `source`; built after its source it has no parameter, the `output_shape` of section 4, and `source` is the layer given. | MANDATORY | acceptance |
| AC-02 | Forward: for ranks 2, 3 and 4 the output equals `x @ E^T` computed by the test (float64, `1e-12`), on both backends; after the `Embedding` weights are replaced the next forward uses the new values. | MANDATORY | acceptance |
| AC-03 | Gradients: in a model `Embedding`, `TiedDense` (and with layers between them), the `manual` gradient of the embedding weights equals the sum of the two parts computed by the test, the `auto` gradient within `1e-10`, torch within `1e-10`, and central finite differences (relative error below `1e-5`); the returned input gradient of `TiedDense` is `G @ E`. Covered: repeated tokens, an unused token, two `TiedDense` layers on one `Embedding`. | MANDATORY | acceptance |
| AC-04 | State: `tied_gradient` is `None` before any pass, after a forward pass, and after a complete backward pass; two passes in a row give the gradient of the second pass only; with a frozen `Embedding` no gradient is set and `tied_gradient` is `None` after the pass. | MANDATORY | acceptance |
| AC-05 | `Embedding` unchanged: without a `TiedDense`, from formula-set weights, forward values and gradients equal values stored from commit `c42e7ff` (numpy, float64) within `1e-12`, in both modes. | MANDATORY | acceptance |
| AC-06 | `GPT` signature and structure: `tie_weights` is the argument after `expert_top_k`, default `False`; the attribute holds the value; with `True` the last layer is a `TiedDense` whose `source` is the model's first layer, there is no `dense_1` parameter, and the parameter count is `V * D + V` less; `summary` runs. | MANDATORY | acceptance |
| AC-07 | Default unchanged: for `tie_weights = False`, from formula-set weights, the logits, the loss and every parameter gradient equal values stored from `c42e7ff` within `1e-12`, the parameter names equal the stored names, and a weight file written at `c42e7ff` (stored in the suite) loads and gives the stored logits. | MANDATORY | acceptance |
| AC-08 | Equivalence and modes: a tied `GPT` and a `Sequential` assembled by the test from the same layers give the same logits and gradients within `1e-10` (float64) for both normalizations, both positional layers and with experts, on both backends; `manual` and `auto` agree within `1e-8` on each backend and torch agrees with numpy within `1e-8`; gradients of chosen entries of the embedding weights agree with finite differences. | MANDATORY | acceptance |
| AC-09 | Training and generation: a small tied `GPT` trained on a fixed toy sequence lowers its loss by a stated factor in a stated number of epochs on both backends and in both modes; greedy `generate` continues the sequence; sampling returns tokens in range, also for a long prompt; the logits at a position do not change when later tokens change; a frozen tied model does not change in `fit`. | MANDATORY | acceptance |
| AC-10 | Errors: every case of section 9 raises `ValueError` with the stated content; a `GPT` whose construction failed on `tie_weights` leaves the next model with the same `layer_prefix` named normally. | MANDATORY | acceptance |
| AC-11 | Persistence: a tied `GPT` saved (with and without optimizer state) and loaded into a fresh tied model gives the same logits and continues training identically; a file written on one backend loads on the other; the file holds no array for the `TiedDense` layer; tied and untied files are refused in both directions with the target unchanged. | MANDATORY | acceptance |
| AC-12 | The example: with small options and `--tie-weights` it exits 0 on both backends and in both modes and prints the three kinds of line; `parameters=` equals the count the test computes; the first epoch line equals what the test obtains by running the same steps itself (tolerances of FEAT-008 AC-05); a run without the flag prints the lines of the test's own untied run; the static rules of FEAT-008 still hold for the file. No stored printed text is compared. | MANDATORY | acceptance |
| AC-13 | Static and docs: `embedding.py` and `gpt.py` pass the static rules; `gpt.py` defines exactly one class; `.rst` files under `docs/source/` name `TiedDense`, `tie_weights` and `--tie-weights`; the `TiedDense` docstring gives the forward formula and says where the gradient goes; both backend `__all__` lists are unchanged. | MANDATORY | acceptance |
| AC-14 | Changed locked tests: each file of section 7 differs from `c42e7ff` only as section 7 says (the two guard files by insertion only; the other two only inside the named tests); the sets of test functions are unchanged; the task's rows are present; the named tests pass. | MANDATORY | acceptance |
| AC-15 | Suites (`slow`): `tests/unit` and `tests/regression` pass in the four configurations; `tests/integration` and `tests/test_conv_pool.py` pass; `tests/acceptance/FEAT-010` passes in the default configuration (it runs the earlier suites). | MANDATORY | acceptance |
| V-01 | The tied run: the orchestrator runs the example with `--tie-weights` and otherwise default options on numpy with 4 threads, and the verifier repeats it. Both record the wall time, the load average, the run line, the epoch lines and the generated text. Pass: under 25 minutes; the last `valid loss/token` is below the first, below the unigram loss per token (3.3186) and below 2.0. The comparison with the untied run (1.7535 after 5 epochs, FEAT-008) is reported, with no pass condition on it. | MANDATORY | orchestrator run, repeated by the verifier |
| V-02 | Changes are confined to the files of section 6; in `Embedding` only the lines section 6 lists changed; in `gpt.py` and the example only the places section 6 lists changed; no existing test file changed except those of section 7. | MANDATORY | verifier reading |

## 11. Testing strategy

- **Acceptance**: the gradient of the shared matrix is checked three ways (the test's own
  formula, `auto` mode, finite differences); stored values protect the untied `Embedding`
  and the default `GPT`; the example runs as a subprocess with small options.
- **Unit** (implementer): the layer and the constructor on numpy. **Integration**
  (implementer): torch.
- **Regression**: all earlier suites (AC-15).
- **Manual, with recorded output**: V-01. **Reading**: V-02.
- No criterion is `formal`: no decision over numbers and flags is computed. No criterion is
  `eval`.

## 12. Security and privacy

No file, network or user data is touched beyond what the example already reads. Weight
files keep the existing `.npz` format without unpickling.

## 13. Risk assessment *(high risk only)*

Not high risk.

## 14. Rollback / recovery plan *(high risk only)*

Not high risk. One commit on its own branch.

## 15. Assumptions and open questions

Decisions put to the human with a recommendation and accepted on 2026-12-17 ("yes"):

- D1: the layer is named `TiedDense` and takes the `Embedding` instance as its one
  argument.
- D2: the tied output has no bias (as in GPT-2).
- D3: the two gradients are combined by the `Embedding` layer (`tied_gradient`), so the
  layer works in any `Sequential`, not only in `GPT`. This changes a few lines of
  `Embedding`.
- D4: `GPT(tie_weights = False)`, off by default so the default model stays identical; the
  example flag is `--tie-weights`.
- D5: the locked-test changes of section 7 (re-locks of REFAC-004, REFAC-006, FEAT-007 and
  FEAT-010).
- D6: the order of the remaining tasks of step 6 after this one: RoPE, then the KV cache,
  then cross-attention.

Other assumptions:

- The tied layer must come after its source in the same model; this is documented, not
  checked.
- The V-01 bounds are those of the untied run. A trial of 2026-12-17 with a throw-away
  reference (scratch copy of `c42e7ff`, numpy, 4 threads, load average 0.7 at the start, no
  evidence log) ran the example with `--tie-weights` in 158 s: 108,160 parameters (4,030
  fewer than untied), validation loss per token 2.2860, 2.0088, 1.8683, 1.8231, 1.7888
  (perplexity 5.98). The untied run ended at 1.7535, so tying is slightly worse at this
  size and number of epochs; V-01 puts no condition on that comparison.

- Result of the search of section 7 (2026-12-17): beyond the four files of section 7 no
  locked or existing test file needs a change. FEAT-003, FEAT-004, FEAT-005, FEAT-006 and
  FEAT-009 hold per-line digests of the two guard files and accept the insertions; nothing
  pins `embedding.py` (the FEAT-006 whole-tree test was removed in FEAT-007) or `ztlearn/dl/`;
  FEAT-008 and FEAT-010 tolerate a further example option; FEAT-010 pins FEAT-007
  `test_structure.py` per line outside the named test, which the change respects.
- Changes made to the locked files (2026-12-17): REFAC-004 `test_float_type.py` +3 lines;
  REFAC-006 `a6common.py` +10 lines (a helper that builds the `Embedding`, and the row);
  FEAT-007 `test_structure.py`: `names == [` became `names[:15] == [`, `names[5:]` became
  `names[5:15]`, docstring; FEAT-010 `test_changed_tests.py`: the one text it looks for.
- Interpretations made by the acceptance tests (recorded before Gate A):
  - AC-01 to AC-04: sizes V 7, D 4, T 5, N 3; the value of `source.tied_gradient` after
    `TiedDense.backward` (`transpose(G) @ X`, accumulated) is tested as public behaviour.
  - Tolerances: forward and the test's own formula `1e-12`; `auto` or torch against
    `manual` `1e-10` for small models and `1e-8` for `GPT`; finite-difference step `1e-6`.
  - AC-06: the first 15 `GPT` arguments as in FEAT-007, `tie_weights` the 16th with default
    `False`; later arguments are tolerated.
  - AC-08 also runs a tied `GPT` in `auto` mode with every hand-written `backward`
    forbidden.
  - AC-09: cyclic counting over 10 symbols, length 8, dimension 16, 1 block, 2 heads, units
    16, Adam 0.02, 12 epochs, batch 32; last-epoch loss at most 0.25 times the first,
    accuracy and greedy continuation at least 0.9.
  - AC-10: anything that is not a `bool` instance is refused for `tie_weights` (1, 0,
    `'yes'`, `None`, 1.0, a list). For an unbuilt source only `ValueError` is required; the
    wrong-width message must contain both sizes.
  - AC-12: `--tie-weights` is a `store_true` flag passed as `tie_weights = args.tie_weights`;
    `--tie-weights 1` is argparse's exit 2. Printed values are compared with an in-process
    run on numpy in `manual` mode only; the other configurations check lines and counts.
  - AC-13: the docstring checks are by words: a product with `@` or `matmul` and a
    transpose, `tied_gradient`, `Embedding`, `backward`, and that it owns no parameter; the
    `TiedDense` docstring is longer than 200 characters.
- Not specified and not tested: `numpy.bool_` for `tie_weights`; which message comes first
  when `tie_weights` and another argument are both bad; a paper citation in the docstring.
- Check before Gate A (orchestrator, no evidence log, not part of the delivery): the suite
  and the four changed locked files were run against a throw-away reference implementation
  in a scratch copy of `c42e7ff`, deleted afterwards and not shown to the implementer.
  FEAT-011 quick set: `406 passed, 6 deselected`. The quick sets of the seventeen earlier
  suites passed (REFAC-004 `1275 passed`, FEAT-007 `620 passed`, FEAT-010 `297 passed`,
  the others as in FEAT-010's report), as did the unit, integration and regression tests
  with `tests/test_conv_pool.py` (`812 passed`) and the verifiers' tests of FEAT-007 to
  FEAT-010 (`102`, `53`, `110`, `40 passed`). The six slow AC-15 tests were not executed.
  The test author's own prototype under `.work/FEAT-011/` was deleted as well.
  On the real tree (feature missing) the quick set printed `346 failed, 60 passed, 6
  deselected` (`.work/FEAT-011/evidence/20261217T053411Z-run-acceptance.log`).

## 16. Approvals

| Gate | By | Date | Notes |
|---|---|---|---|
| A: spec + acceptance tests locked | | | via `scripts/lock-acceptance.sh` for REFAC-004, REFAC-006, FEAT-007, FEAT-010 and FEAT-011 |
| B: human acceptance (if required) | | | Not required (medium risk) |

## 17. Traceability (filled during delivery)

| Req | AC | Implementation files | Tests | Evidence log | Verdict |
|---|---|---|---|---|---|
| FR-01 | AC-01, AC-02 | | | | |
| FR-02 | AC-03, AC-04, AC-08 | | | | |
| FR-03 | AC-05 | | | | |
| FR-04 | AC-06, AC-07, AC-10 | | | | |
| FR-05 | AC-08, AC-09, AC-11 | | | | |
| FR-06 | AC-12, V-01 | | | | |
| FR-07 | AC-13 | | | | |
| FR-08 | AC-05, AC-07, AC-13 to AC-15, V-02 | | | | |
