# FEAT-013: KV cache for GPT.generate

| Field | Value |
|---|---|
| Task ID | FEAT-013 |
| Risk class | medium |
| Created | 2026-12-17 |
| Status | DRAFT |
| Source | Human request of 2026-12-13 (LLM building blocks as layers), step 6 of the plan, fifth task. Order accepted on 2026-12-17 (FEAT-011 decision D6). |
| Builds on | commit `60c0b41` (branch `feat-012-rope`) |

## 1. Problem statement

`GPT.generate` produces one token per step. At every step it runs the whole context
through the model again, although the result for the earlier positions cannot have
changed: attention is causal, so a position never sees later tokens. For a sequence of
length `T` each step costs a full pass over `T` positions, and attention alone grows with
`T * T`.

Language models avoid this with a key-value cache (KV cache): every attention layer keeps
the keys and values of the positions it has already seen. A step then feeds only the new
token; its query attends over the cached keys plus its own.

This task adds the cache to the layers that depend on the position, and an argument of
`generate` that uses it.

## 2. Functional requirements

| ID | Requirement |
|---|---|
| FR-01 | `MultiHeadAttention`, `PositionalEmbedding` and `PositionalEncoding` get an incremental mode: `start_cache()`, `stop_cache()` and the attribute `cached_length` (section 4). While it is on, `forward` treats its input as the continuation of the positions seen since `start_cache()`. |
| FR-02 | In incremental mode the outputs for the new positions equal the outputs the same layer gives for those positions when it is run on the whole sequence at once (causal attention), for every way of cutting the sequence into pieces. This holds with and without `rotary`. |
| FR-03 | `GPT.generate` takes a new last argument `use_cache = False`. With `True` it feeds the prompt once and then one token per step, using the incremental mode of the model's layers, for as long as the whole sequence fits in `max_length`. From the step at which the context window starts to slide it continues exactly as without the cache. |
| FR-04 | `generate` returns the same tokens with and without the cache (section 3, exactness). It always leaves every layer out of incremental mode, also when it raises. |
| FR-05 | With `use_cache = False`, and for every use of the layers without `start_cache()`, everything is exactly as before. |
| FR-06 | A benchmark script `benchmarks/gpt_generate.py` times `generate` with and without the cache and checks that the tokens are equal. |
| FR-07 | Docs describe the cache, the layer methods and the argument. |
| FR-08 | Nothing else changes. No backend function is added. |

Out of scope: a cache that survives the sliding of the context window (after a slide
every cached value is stale for learned and sinusoidal positions, and for rotary positions
the deeper layers are stale too, so an exact result needs a full pass); the single-head
`Attention` layer; training in incremental mode; a cache on `Sequential` models other than
`GPT`; an option in the Shakespeare example; cross-attention.

## 3. Non-functional requirements

- **Exactness.** With and without the cache the logits of each step agree to floating
  point rounding (the products are taken over arrays of different shapes): within `1e-10`
  in float64. The tokens returned by `generate` are the same in float64 for the tested
  models, greedy and sampled with the same seed. In float32 the logits agree within
  `1e-4`; a token can differ only where two candidates are closer than that.
- **Speed.** For a model whose `max_length` covers the whole generated sequence, generation
  with the cache is faster than without (V-01).
- **Compatibility.** Every existing call works unchanged; the new argument is last and
  defaults to `False`. Weight files are unaffected (nothing cached is saved). Version stays
  2.0.0.
- **Import and write rules.** As for every library file (CLAUDE.md).

## 4. Public interface

### The incremental mode of a layer

On `MultiHeadAttention`, `PositionalEmbedding` and `PositionalEncoding`:

```text
layer.start_cache()     turn the incremental mode on, with no position seen (drops anything cached before)
layer.stop_cache()      turn it off and drop everything cached; calling it when it is off does nothing
layer.cached_length     None when the mode is off; otherwise the number of positions seen since start_cache()
```

While the mode is on, each `forward(inputs, training)` with an input of `t` positions
`(N, t, D)`, `t >= 1`, stands for the positions `L .. L + t - 1`, where `L` is
`cached_length` before the call; afterwards `cached_length` is `L + t`.

- `PositionalEmbedding`: adds the rows `L .. L + t - 1` of its table. `L + t` above
  `max_length` raises the existing `ValueError` for a sequence that is too long, and
  changes nothing.
- `PositionalEncoding`: adds the rows `L .. L + t - 1` of the sinusoidal table.
- `MultiHeadAttention`: computes query, key and value for the `t` new positions; with
  `rotary = True` rotates query and key by the angles of the positions `L .. L + t - 1`;
  appends the new keys and values (per head) to the cached ones; the query of new position
  `L + i` attends to the keys of the positions `0 .. L + i` when `causal = True`, and to
  all `L + t` cached positions when `causal = False`. The output is `(N, t, D)`.
  `attention_weights` is then `(N, h, t, L + t)`.
  - The cached arrays are plain arrays kept out of any gradient (`B.detach`).
  - The batch size must not change between `start_cache()` and `stop_cache()`
    (`ValueError`, section 9).
  - With `causal = False` the incremental outputs are not those of a full pass (an earlier
    position would see later ones in a full pass); the mode is meant for causal layers and
    FR-02 is stated for them.
- `backward` of any of the three layers while its mode is on raises `RuntimeError`: the
  mode is for inference.
- Nothing cached is a parameter or a buffer: `parameters()`, `buffers()`, `save_weights`
  and `load_weights` are unaffected, and building the layer again turns the mode off.
- Layers that do not depend on the position (`Embedding`, `Dense`, `TiedDense`, the norms,
  `FeedForward`, `MixtureOfExperts`, `Dropout`, `TransformerBlock` apart from its attention
  sublayer) need no mode: they are simply given the new positions. `TransformerBlock` gets
  no new method; its `attention` sublayer is reached through `sublayers()` or
  `Sequential.all_layers()`.

### GPT.generate (`ztlearn/dl/models/gpt.py`)

```text
generate(tokens, max_new_tokens, temperature = 1.0, top_k = None, use_cache = False)
```

- `use_cache` must be a bool.
- `use_cache = False`: as before.
- `use_cache = True`, for a prompt of `T0` tokens:
  1. If `T0 > max_length`, the window slides from the first step: no cache is used and the
     call proceeds as without it.
  2. Otherwise `start_cache()` is called on every layer of the model that has it
     (`all_layers()`), the whole prompt is fed once, and the logits of its last position
     give the first new token.
  3. Each later step whose sequence still fits (`context_start(length, max_length) == 0`,
     the proved function of `decisions.py`) feeds only the newest token.
  4. At the first step whose sequence no longer fits, `stop_cache()` is called on those
     layers and this and every later step run as without the cache.
  5. Before returning, and when an error is raised, `stop_cache()` has been called on
     every layer that was started.
- The choice of the token (greedy, temperature, `top_k`) and the draws from the backend
  generator are unchanged: one draw per step in both paths.
- Works with every `positional` value, with experts and with `tie_weights`.

### The benchmark (`benchmarks/gpt_generate.py`)

```text
.venv/bin/python benchmarks/gpt_generate.py [--backend {numpy,torch}] [--floatx {float32,float64}]
        [--length N] [--embedding N] [--layers N] [--heads N] [--positional {learned,sinusoidal,rotary}]
        [--prompt N] [--new N] [--repeats N] [--json PATH]
```

It builds a `GPT` with `max_length = --length` (default 256) from a fixed seed, generates
`--new` tokens (default: `length - prompt`) greedily from a fixed prompt of `--prompt`
tokens (default 8) without and with the cache, `--repeats` times each (default 3,
alternating), and prints the best time of each, their ratio, and whether the two token
arrays are equal. It exits non-zero when they differ. `--json` writes the numbers to a
file. It follows the layout of `benchmarks/rnn_batch.py`.

## 5. Inputs, outputs and state changes

| Input | Expected output |
|---|---|
| a causal `MultiHeadAttention`, `start_cache()`, then `forward` on positions `0..3` and on position `4` | the second output equals row 4 of the full pass on positions `0..4`; `cached_length` is 4, then 5 |
| the same, cut as `1 + 1 + 1 + 1 + 1` or `2 + 3` | the same rows |
| `stop_cache()` then `forward` on the 5 positions | the full pass, as before this task; `cached_length` is `None` |
| `model.generate(prompt, 10, temperature = 0, use_cache = True)` | the same array as with `use_cache = False` |
| the same with a prompt and `max_new_tokens` that cross `max_length` | the same array; after the call no layer is in incremental mode |
| `benchmarks/gpt_generate.py` with small sizes | exit 0, two times, a ratio, `tokens equal: True` |

State: the cached keys and values and the position counts, only between `start_cache()`
and `stop_cache()`.

## 6. Architectural constraints

- Files that may change: `ztlearn/dl/layers/attention/multihead.py`,
  `ztlearn/dl/layers/attention/functions.py` (new functions, or an optional argument
  with a default on the three rotary functions; the six functions named in section 15 do
  not change at all), `ztlearn/dl/layers/transformer/positional.py`,
  `ztlearn/dl/models/gpt.py` (`generate` and its docstring, a helper method if needed),
  new `benchmarks/gpt_generate.py`, `.rst` files under `docs/source/`, `CLAUDE.md`,
  `tests/unit/NUMPY_ONLY.md`, new unit, integration and regression tests, and the locked
  test files of section 7. Any other file only with a reason in the implementation report.
- No file under `ztlearn/backend/`, `ztlearn/autodiff/` or `ztlearn/differentiation/`
  changes. `ztlearn/dl/layers/base.py`, `block.py`, `attention.py` (single head),
  `models/decisions.py`, `models/sequential.py` and the Shakespeare example do not change.
- `generate` keeps calling `context_start` and `top_k_count` from `decisions.py` and does
  not repeat them; no new decision function is added.
- No in-place write: the cache grows by `B.concatenate`, rebinding the result.
- No test file under `tests/unit/` contains the text `skip` or `xfail`. No existing test
  file changes except those of section 7.
- Code style of `CLAUDE.md`.

## 7. Changes to locked tests of earlier tasks

This needs the human's approval at Gate A and a re-lock of the suite named.

| Suite | File | Change | Why |
|---|---|---|---|
| FEAT-007 | `tests/acceptance/FEAT-007/test_generate_greedy.py`, the test that compares `inspect.signature(model.generate)` | It compares the first four argument names (`tokens`, `max_new_tokens`, `temperature`, `top_k`), so arguments added after `top_k` are tolerated; the docstring says so. | The test pins the exact argument list of `generate`; FR-03 adds an argument. |

Before Gate A the acceptance-test author searches every acceptance suite (REFAC-004 to
REFAC-010, FEAT-001 to FEAT-012) and the unit, integration, regression and verification
tests for anything else that reacts to: changed `multihead.py`, `functions.py`,
`positional.py` or `gpt.py` (digests, line pins, scans, per-function digests of
`functions.py` in FEAT-012); new public methods or attributes on the three layers; one more
argument on `generate`; a new file under `benchmarks/`; and any digest that pins the file
above. Each is reported; any further change to a locked file is added to this table for
approval. If a locked check rejects a plain change, the check is reported for amendment,
not worked around.

## 8. Edge cases and failure paths

- Cuts: the whole sequence at once after `start_cache()`; one position at a time; uneven
  pieces; a first piece of length 1.
- `start_cache()` twice (the second drops what was cached); `stop_cache()` twice;
  `stop_cache()` without `start_cache()`; a full pass after `stop_cache()` equals a full
  pass on a fresh layer.
- `PositionalEmbedding` reaching exactly `max_length` positions, and one more (error,
  `cached_length` unchanged).
- Head counts and sizes; `rotary` on and off; float32 and float64; both backends; batch
  sizes 1 and more.
- `generate` with the cache: `max_new_tokens = 0`; a prompt of length 1; a prompt of exactly
  `max_length` (the prompt is fed with the cache, the first step still fits, the second
  does not); a prompt longer than `max_length`; a run that crosses `max_length` in the
  middle; 1-D and 2-D prompts; greedy and sampling with `top_k`; every `positional`;
  experts; `tie_weights`; dropout in the model (off in `generate`).
- After `generate` with the cache: `fit`, `evaluate` and `predict` work as before; no
  layer is in incremental mode; a second `generate` gives the same result as on a fresh
  model.
- `generate` raising inside a step (the test makes a layer fail): every layer is out of
  incremental mode afterwards.
- `auto` mode: `generate` with the cache works in both modes on both backends.
- Errors: section 9.

## 9. Error handling requirements

- `generate(..., use_cache = x)` with `x` not a bool: `ValueError` naming `use_cache`,
  before anything else is done.
- `backward` of `MultiHeadAttention`, `PositionalEmbedding` or `PositionalEncoding` while
  its incremental mode is on: `RuntimeError` whose message names the cache.
- `MultiHeadAttention.forward` in incremental mode with a batch size different from the
  cached one: `ValueError` giving both sizes; the cache is unchanged.
- `PositionalEmbedding.forward` in incremental mode beyond `max_length`: the existing
  `ValueError`; `cached_length` unchanged.

## 10. Acceptance criteria

Tests are in `tests/acceptance/FEAT-013/`. "Both backends" means numpy and torch; "both
modes" means `manual` and `auto`.

| ID | Criterion | Level | Test type |
|---|---|---|---|
| AC-01 | Interface: the three layer classes have `start_cache`, `stop_cache` and `cached_length` with the meaning of section 4 (`None` when off, the count when on, updated by each `forward`); no other layer class exported from `ztlearn.dl.layers` has them; `generate` has `use_cache` after `top_k`, default `False`. | MANDATORY | acceptance |
| AC-02 | Incremental attention: for a causal `MultiHeadAttention`, with `rotary` off and on, the outputs of incremental passes over every cut of section 8 equal the corresponding rows of one full pass within `1e-10` (float64), on both backends; `attention_weights` of an incremental pass equal the corresponding rows of the full pass's weights (columns `0 .. L + t - 1`); float32 within `1e-4`. | MANDATORY | acceptance |
| AC-03 | Incremental positions: for `PositionalEmbedding` and `PositionalEncoding` the incremental outputs equal the rows of the full pass (`1e-12`, float64), on both backends; the learned layer raises at `max_length + 1` positions and keeps `cached_length`. | MANDATORY | acceptance |
| AC-04 | Mode off is unchanged: for the three layers, and for `GPT` with each `positional`, outputs and gradients without `start_cache()`, and after a `start_cache()` / `stop_cache()` pair, equal values stored from `60c0b41` (numpy, float64) within `1e-12`; `parameters()`, `buffers()` and saved weight files are the same with the mode on and off. | MANDATORY | acceptance |
| AC-05 | Whole model, incremental: for a `GPT` with each `positional` (and with experts and `tie_weights`), after `start_cache()` on every layer of `all_layers()` that has it, feeding a sequence in pieces gives logits for the new positions equal to those of a full `forward` within `1e-10` (float64), on both backends and in both modes. | MANDATORY | acceptance |
| AC-06 | `generate` equality: with `use_cache = True` and `False`, `generate` returns identical arrays in float64 for the cases of section 8 (greedy; sampling with the same seed, with and without `top_k`; prompts shorter than, equal to and longer than `max_length`; runs that cross `max_length`; 1-D and 2-D prompts; every `positional`; experts; `tie_weights`), on both backends and in both modes; the backend generator is in the same state afterwards (the next draw is equal). | MANDATORY | acceptance |
| AC-07 | The cache is used: with `use_cache = True` and a sequence that fits, the model's `forward` is given the whole prompt once and then inputs of one token per step; from the step at which the sequence no longer fits it is given the sliding window as without the cache; with `use_cache = False` the inputs are those of before (observed by wrapping `forward` in the test). | MANDATORY | acceptance |
| AC-08 | Clean state: after `generate` with the cache (also with `max_new_tokens = 0`, and when a layer raises inside a step) every layer has `cached_length` `None`; `fit`, `evaluate`, `predict` and a second `generate` then behave as on a model that never used the cache; the model's parameters and gradients are not changed by `generate`. | MANDATORY | acceptance |
| AC-09 | Errors: every case of section 9 raises the stated exception with the stated content and leaves the stated state. | MANDATORY | acceptance |
| AC-10 | The benchmark: `benchmarks/gpt_generate.py` with small sizes exits 0 on both backends, prints the two times, the ratio and that the tokens are equal, accepts the options of section 4, and writes the `--json` file with those numbers; it imports numpy only as the existing benchmarks do. | MANDATORY | acceptance |
| AC-11 | Static and docs: the changed library files pass the static rules; the functions of `functions.py` that existed at `60c0b41` give the same results (stored values) for their existing calls; `gpt.py` still calls `context_start` and `top_k_count` and defines neither; `decisions.py` is unchanged (digest); `.rst` files under `docs/source/` name `use_cache`, `start_cache`, `stop_cache` and `cached_length`; the docstring of `generate` describes `use_cache` and the sliding window; both backend `__all__` lists are unchanged. | MANDATORY | acceptance |
| AC-12 | Changed locked test: `tests/acceptance/FEAT-007/test_generate_greedy.py` differs from `60c0b41` only inside the named test; the set of its test functions is unchanged; the named test passes. | MANDATORY | acceptance |
| AC-13 | Suites (`slow`): `tests/unit` and `tests/regression` pass in the four configurations; `tests/integration` and `tests/test_conv_pool.py` pass; `tests/acceptance/FEAT-012` passes in the default configuration (it runs the earlier suites). | MANDATORY | acceptance |
| V-01 | Speed: the orchestrator runs `OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 .venv/bin/python benchmarks/gpt_generate.py` with its defaults on numpy, on a machine that is otherwise idle, and the verifier repeats it. Both record the load average and the printed lines. Pass: the tokens are equal and the cached time is below the uncached time. The ratio is reported, with no bound on it beyond that. | MANDATORY | orchestrator run, repeated by the verifier |
| V-02 | Changes are confined to the files of section 6 and to the places it lists; `decisions.py`, `base.py`, `block.py` and the Shakespeare example are untouched; no existing test file changed except that of section 7. | MANDATORY | verifier reading |

## 11. Testing strategy

- **Acceptance**: the incremental passes are compared with full passes of the same layers
  (the full pass was verified in earlier tasks); `generate` is compared with itself with
  the cache off; stored values protect the layers with the mode off; that the cache is
  really used is observed on the inputs given to `forward`.
- **Unit** (implementer): the layer modes on numpy. **Integration** (implementer): torch.
- **Regression**: all earlier suites (AC-13).
- **Manual, with recorded output**: V-01. **Reading**: V-02.
- No criterion is `formal`: the one integer decision involved (does the sequence still fit)
  is the existing `context_start`, proved in FEAT-007 and reused unchanged. No criterion is
  `eval`.

## 12. Security and privacy

No file, network or user data is touched. The benchmark writes only the file named by
`--json`.

## 13. Risk assessment *(high risk only)*

Not high risk.

## 14. Rollback / recovery plan *(high risk only)*

Not high risk. One commit on its own branch.

## 15. Assumptions and open questions

Decisions put to the human with a recommendation and accepted on 2026-12-17 ("yes"):

- D1: `generate(..., use_cache = False)`, off by default.
- D2: the cache is used only while the whole sequence fits in `max_length`; from the first
  slide `generate` continues uncached, so the result is the same as without the cache.
- D3: the layer interface is `start_cache()`, `stop_cache()` and `cached_length` on
  `MultiHeadAttention`, `PositionalEmbedding` and `PositionalEncoding`; inference only;
  the single-head `Attention` layer does not get it.
- D4: the Shakespeare example is not changed; a benchmark script
  `benchmarks/gpt_generate.py` shows the speed, and V-01 records it.
- D5: the locked-test change of section 7 (re-lock of FEAT-007).

Other assumptions:

- The V-01 defaults are sized so that the difference is clear. A trial of 2026-12-17 with a
  throw-away reference (scratch copy of `60c0b41`, numpy, float32, default threads, the
  test author working at the same time, one run each, no evidence log), `GPT(64, 256, 64,
  2, 4)`, a prompt of 8 tokens and 248 greedy tokens: learned positions 0.54 s without the
  cache and 0.08 s with it (ratio 6.9); rotary 0.75 s and 0.10 s (ratio 7.5); the tokens
  were equal in both cases. In float64 on small models the tokens were equal for greedy and
  seeded sampling with every `positional`, for prompts shorter than, equal to and longer
  than `max_length`.

- Result of the search of section 7 (2026-12-17): beyond the file of section 7 no locked or
  existing test file needs a change. No suite pins `multihead.py`, `positional.py` or
  `gpt.py` by digest; nothing enumerates the methods or attributes of the three layers;
  nothing scans `benchmarks/`; no suite pins FEAT-007 `test_generate_greedy.py`.
- Constraints found by the search (the implementation must respect them):
  - FEAT-012 pins the source text of six functions of `functions.py` by digest
    (`swap_last_axes`, `causal_mask`, `masked_softmax`, `attend`, `attend_backward`,
    `scale_of`): they cannot change at all, not even by an optional argument, so section 6
    is narrowed for them. `rotary_tables`, `rotate_pairs` and `rotate_pairs_back` are not
    pinned by digest; this suite pins their results for the existing calls.
  - The static scan of FEAT-012 forbids every augmented assignment (also on integers) and
    every subscript assignment (also on a dict) in `functions.py`, `multihead.py`,
    `block.py` and `gpt.py`; this suite applies it to `positional.py` too.
  - FEAT-007 expects, on the path without the cache, `context_start` called exactly once
    per step and `self.forward(<array>, training = False)` called once per step with the
    last `max_length` tokens; its scan of `vars(layer)` after `generate` must find no traced
    value. The constructor signatures of the three layers are pinned (FEAT-005, FEAT-006):
    no constructor argument is added.
  - `gpt.py` must not contain `pytest`, `FEAT-0`, `acceptance` or `hello`.
- Interpretations made by the acceptance tests (recorded before Gate A):
  - Sizes: generation model with vocabulary 7, `max_length` 6, dimension 8, 2 blocks, 2
    heads; six `GPT` configurations (learned; sinusoidal with rms; rotary; rotary with
    experts and `tie_weights`; learned with experts; sinusoidal with dropout and
    `tie_weights`); prompts of 1, 3, `max_length` and `max_length + 2` tokens with 0, 1, 5
    and 9 new tokens; cuts of 7 positions `[7]`, `[1]*7`, `[2,3,2]`, `[1,6]`, `[2,5]`,
    `[3,1,3]`.
  - Tolerances: as in section 10; float32 positional layers `1e-6`; float32 comparisons are
    with the float32 full pass.
  - The non-causal incremental layer is compared with a non-causal full pass over the
    prefix seen so far.
  - AC-07 reads `cached_length` of every layer before each call of `forward`: 0 when the
    prompt is fed (so `start_cache()` is called before the prompt is fed), then the number
    of positions fed, then `None` from the first step that slides. `generate` must call
    `self.forward` (the test wraps it on the instance).
  - `max_new_tokens = 0` with the cache: only the returned array and the clean state are
    tested; whether the prompt is fed is not.
  - AC-02 "kept out of any gradient": every attribute of the layer other than those a full
    pass sets is scanned for traced values.
  - AC-09: the `backward` message contains the word `cache`; the batch-size message
    contains both sizes as whole numbers; a non-bool `use_cache` is refused before any
    `forward` call, draw or `start_cache()`.
  - AC-10, what the benchmark must print (case-insensitive): a line with `ratio` and a
    decimal number; a line with `tokens equal` and `True` (or `False`, with a non-zero
    exit, when they differ); at least two other lines that each contain `cache` and a
    decimal number. The `--json` object has a key containing `ratio` (positive number), a
    key containing `equal` (true), and at least two keys containing `ms`, `time` or `sec`
    with positive numbers. `--help` names the 11 options; a bad choice exits 2. The script
    imports only the standard library, numpy and ztlearn. No time or ratio size is
    asserted.
  - AC-11 docs: the four names appear as whole words in `.rst` pages; one page has
    `MultiHeadAttention` with `start_cache` and `cached_length`; one has `GPT` with
    `use_cache` and `generate`; the page naming `use_cache` also has `window` or `slide`
    and `max_length`; the `generate` docstring names `use_cache`, `cache`, `window` or
    `slide`, and `max_length`.
- Not specified and not tested: whether `start_cache()` and `stop_cache()` return anything;
  whether `cached_length` can be assigned; the direction of the benchmark's ratio and its
  JSON key names; `numpy.bool_` for `use_cache`; equality of sampled tokens between the two
  backends.
- Check before Gate A (orchestrator, no evidence log, not part of the delivery): the suite
  and the changed FEAT-007 file were run against a throw-away reference implementation in
  a scratch copy of `60c0b41`, deleted afterwards and not shown to the implementer. FEAT-013
  quick set: `663 passed, 6 deselected` (657 before the reference had docs; the six others
  were docs tests). The quick sets of the nineteen earlier suites passed (FEAT-007
  `620 passed`, FEAT-012 `462 passed`), as did the unit, integration and regression tests
  with `tests/test_conv_pool.py` (`837 passed`) and the verifiers' tests of FEAT-007 to
  FEAT-012 (`102`, `53`, `110`, `40`, `55`, `126 passed`). The reference's benchmark with
  its defaults and 4 threads printed 440 ms without the cache, 67 ms with it (ratio 6.6),
  tokens equal, at a load average of 9. The six slow AC-13 tests were not executed. On the
  real tree (feature missing) the quick set printed `618 failed, 45 passed, 6 deselected`
  (`.work/FEAT-013/evidence/20261217T112042Z-run-acceptance.log`).

## 16. Approvals

| Gate | By | Date | Notes |
|---|---|---|---|
| A: spec + acceptance tests locked | | | via `scripts/lock-acceptance.sh` for FEAT-007 and FEAT-013 |
| B: human acceptance (if required) | | | Not required (medium risk) |

## 17. Traceability (filled during delivery)

| Req | AC | Implementation files | Tests | Evidence log | Verdict |
|---|---|---|---|---|---|
| FR-01 | AC-01, AC-03, AC-09 | | | | |
| FR-02 | AC-02, AC-03, AC-05 | | | | |
| FR-03 | AC-01, AC-07 | | | | |
| FR-04 | AC-06, AC-08 | | | | |
| FR-05 | AC-04 | | | | |
| FR-06 | AC-10, V-01 | | | | |
| FR-07 | AC-11 | | | | |
| FR-08 | AC-04, AC-11 to AC-13, V-02 | | | | |
