# FEAT-007: GPT model, generate and CharTokenizer

| Field | Value |
|---|---|
| Task ID | FEAT-007 |
| Risk class | medium |
| Created | 2026-12-16 |
| Status | DRAFT |
| Source | Human request of 2026-12-13 (LLM building blocks as layers), step 5 of the plan, second of three tasks. |
| Builds on | commit `bafcd41` (branch `feat-006-transformer-block`) |

## 1. Problem statement

FEAT-005 and FEAT-006 added every layer of a decoder-only transformer. A user still has to
assemble the model by hand, has no way to produce text from it, and has no helper to turn
text into the integer tokens the model reads.

This task adds the model and the two text helpers:

- `GPT`, a `Sequential` that builds the standard decoder-only stack from a few sizes;
- `GPT.generate`, which extends a prompt one token at a time, greedily or by sampling;
- `CharTokenizer`, which maps characters to integers and back, and `next_token_pairs`,
  which cuts a token sequence into training windows.

The Shakespeare example, with per-token loss and perplexity, follows in FEAT-008.

## 2. Functional requirements

| ID | Requirement |
|---|---|
| FR-01 | `GPT(vocab_size, max_length, embedding_dim, num_layers, num_heads, ...)` is a `Sequential` whose constructor adds the layers of section 4. It maps integer tokens `(N, T)` to logits `(N, T, vocab_size)`. |
| FR-02 | `GPT` is causal: the logits at position `t` do not depend on the tokens after `t`. |
| FR-03 | `GPT.compile` uses `sparse_categorical_crossentropy` when no loss is given. `fit`, `evaluate`, `predict`, `summary`, `save_weights`, `load_weights` and the `trainable` setter work as for any `Sequential`, in `manual` and `auto` mode on both backends. |
| FR-04 | `GPT.generate(tokens, max_new_tokens, temperature = 1.0, top_k = None)` returns the prompt followed by `max_new_tokens` generated tokens, as section 4 defines. |
| FR-05 | `generate` changes no parameter, sets no gradient, runs with dropout off, needs no `compile`, and draws random numbers only from the backend generator (`B.seed`). |
| FR-06 | The two integer decisions inside `generate` (where the context window starts, how many candidates top-k keeps) are pure functions in one module, proved for every input. |
| FR-07 | `CharTokenizer(text)` builds a character vocabulary; `encode` and `decode` convert between text and token ids. |
| FR-08 | `next_token_pairs(tokens, length, step = 1)` returns input windows and the same windows shifted by one token. |
| FR-09 | `GPT` is exported from `ztlearn.dl.models`; `CharTokenizer` and `next_token_pairs` from `ztlearn.utils` (and its `__all__`). The docs describe them; each class has a docstring with a reference where one applies. |
| FR-10 | Nothing else changes. No backend function is added. |

Out of scope: the example and perplexity reporting (FEAT-008); a key-value cache (every
generation step runs the whole context); weight tying between the token table and the
output layer; top-p sampling, repetition penalties, beam search, stop tokens; sub-word
tokenizers; saving the tokenizer to a file; a `seed` argument on `generate`.

## 3. Non-functional requirements

- **Compatibility.** Existing names and behaviour stay; both backend `__all__` lists are
  unchanged. Version stays 2.0.0.
- **Accuracy.** `GPT` logits equal those of the same layers assembled by hand within `1e-12`
  (float64).
- **Determinism.** Greedy generation gives the same tokens in the four configurations from
  the same weights. Sampling repeats after `B.seed(n)` on the same backend; the two backends
  draw differently, as everywhere in the library.
- **Float type.** Parameters follow `B.floatx()`. Tokens returned by `generate` and arrays
  returned by `next_token_pairs` are numpy `int64` arrays on both backends.
- **Speed.** No speed criterion: no existing code path changes.
- **Import rules.** As before. `ztlearn/dl/models/decisions.py` has no import at all.

## 4. Public interface

### GPT (`ztlearn/dl/models/gpt.py`)

```text
GPT(vocab_size, max_length, embedding_dim, num_layers, num_heads,
    units = None, activation = 'gelu', dropout = 0.0, normalization = 'layer',
    positional = 'learned', init_method = 'glorot_uniform',
    model_name = 'ztlearn_gpt', layer_prefix = '')
```

The constructor adds, in this order, with `Sequential.add`:

| # | Layer | Present |
|---|---|---|
| 1 | `Embedding(vocab_size, embedding_dim, input_length = max_length)` | always |
| 2 | `PositionalEmbedding(max_length)` for `positional = 'learned'`, `PositionalEncoding()` for `'sinusoidal'` | always |
| 3 | `Dropout(dropout)` | only when `dropout > 0` |
| 4 | `num_layers` times `TransformerBlock(num_heads, units, activation, dropout, causal = True, normalization = normalization)` | always |
| 5 | `LayerNormalization()` for `normalization = 'layer'`, `RMSNorm()` for `'rms'` | always |
| 6 | `Dense(vocab_size)`, no activation | always |

- Layer names are those `Sequential.add` gives: `embedding_1`, `positionalembedding_1` (or
  `positionalencoding_1`), `transformerblock_1` to `transformerblock_<num_layers>`,
  `layernormalization_1` (or `rmsnorm_1`), `dense_1`, each after `layer_prefix`.
- The output is logits, not probabilities: the model does not end in a softmax.
- `compile(loss = 'sparse_categorical_crossentropy', optimizer = {})`: only the default loss
  differs from `Sequential.compile`.
- A forward pass takes any sequence length from 1 to `max_length`. With
  `positional = 'learned'` a longer sequence raises the `ValueError` of
  `PositionalEmbedding`.
- The attributes `vocab_size`, `max_length`, `embedding_dim`, `num_layers`, `num_heads` hold
  the constructor's values. `add` stays available, as on any `Sequential`.

### generate

```text
model.generate(tokens, max_new_tokens, temperature = 1.0, top_k = None)

tokens          1-D (T0,) or 2-D (N, T0) integers in [0, vocab_size), T0 >= 1: a list, a numpy
                array or a backend array
returns         a numpy int64 array of the same rank with T0 + max_new_tokens columns; the
                first T0 are the prompt

repeat max_new_tokens times, with L the current length:
    start   = context_start(L, max_length)            the last max_length tokens are the context
    logits  = forward(tokens[:, start:], training = False)[:, -1, :]
    if temperature == 0:   next = the index of the largest logit (the first one on a tie)
    else:                  k    = top_k_count(top_k is not None, top_k or 0, vocab_size)
                           keep the logits that are >= the k-th largest logit of their row
                           p    = softmax(kept logits / temperature), 0 for the others
                           next = one draw per row from p, using the backend generator
    append next
```

- Generation continues past `max_length`: the context window slides.
- Rows of a 2-D prompt are generated independently; a row's result does not depend on the
  other rows when `temperature == 0`.

### Decisions (`ztlearn/dl/models/decisions.py`)

Pure functions over integers and flags, with full type hints and no imports. `generate`
calls them and does not repeat their logic.

```python
def context_start(length: int, max_length: int) -> int
def top_k_count(has_top_k: bool, top_k: int, vocab_size: int) -> int
```

- `context_start`: the index of the first token of the context. `0` when
  `length <= max_length`, otherwise `length - max_length`.
- `top_k_count`: how many candidates are kept. `vocab_size` when `has_top_k` is false,
  otherwise the smaller of `top_k` and `vocab_size`.

### CharTokenizer and next_token_pairs (`ztlearn/utils/tokenizer.py`)

```text
CharTokenizer(text)
    chars        the distinct characters of text, sorted (a list of 1-character strings)
    vocab_size   len(chars)
    encode(text) -> list of int            the index in chars of each character
    decode(tokens) -> str                  tokens: a 1-D list, numpy array or backend array of integers

next_token_pairs(tokens, length, step = 1) -> (x, y)
    n = (len(tokens) - length - 1) // step + 1
    x[i] = tokens[i * step : i * step + length]
    y[i] = tokens[i * step + 1 : i * step + length + 1]         both numpy int64, shape (n, length)
```

### Arguments

- `GPT`: `vocab_size`, `max_length`, `embedding_dim`, `num_layers`, `num_heads` are integers
  of at least 1; `num_heads` divides `embedding_dim`; `positional` is `'learned'` or
  `'sinusoidal'`; `units`, `activation`, `dropout`, `normalization` as in `TransformerBlock`.
- `generate`: `max_new_tokens` is an integer of at least 0; `temperature` a real number of
  at least 0 (not `nan`, not infinite); `top_k` is `None` or an integer of at least 1.
- A bool is not accepted where an integer or a real number is expected.
- Violations raise `ValueError` naming the argument.

## 5. Inputs, outputs and state changes

| Input | Expected output |
|---|---|
| `GPT(10, 8, 16, 2, 4)` | 6 top-level layers; logits `(N, T, 10)` for `T` from 1 to 8; `T = 9` raises `ValueError` |
| `GPT(10, 8, 16, 2, 4, dropout = 0.1)` | 7 top-level layers, the third a `Dropout` |
| `GPT(10, 8, 16, 2, 3)` | `ValueError` (3 does not divide 16) |
| `generate([1, 2, 3], 5, temperature = 0)` | shape `(8,)`, starts with `1, 2, 3` |
| `generate([[1, 2], [3, 4]], 0)` | the prompt, as an int64 array of shape `(2, 2)` |
| `generate(prompt, n, top_k = 1)` at any `temperature > 0` | equal to `generate(prompt, n, temperature = 0)` when no row has tied largest logits |
| `generate` on a prompt of length 8 with `max_length = 8`, 4 new tokens | works; each step reads the last 8 tokens |
| `context_start(5, 8)`, `context_start(8, 8)`, `context_start(11, 8)` | `0`, `0`, `3` |
| `top_k_count(False, 0, 10)`, `top_k_count(True, 3, 10)`, `top_k_count(True, 50, 10)` | `10`, `3`, `10` |
| `CharTokenizer('hello')` | `chars == ['e', 'h', 'l', 'o']`, `vocab_size == 4`, `encode('hello') == [1, 0, 2, 2, 3]`, `decode([1, 0, 2, 2, 3]) == 'hello'` |
| `next_token_pairs([0, 1, 2, 3, 4, 5], 3)` | `x == [[0,1,2],[1,2,3],[2,3,4]]`, `y == [[1,2,3],[2,3,4],[3,4,5]]` |
| `next_token_pairs([0, 1, 2, 3, 4, 5], 3, step = 2)` | `x == [[0,1,2],[2,3,4]]`, `y == [[1,2,3],[3,4,5]]` |

State: `generate` changes nothing but the backend generator's position (when it samples).
Weight files of a `GPT` have the format of any `Sequential`.

## 6. Architectural constraints

- Files that may change: `ztlearn/dl/models/gpt.py` (new), `ztlearn/dl/models/decisions.py`
  (new), `ztlearn/dl/models/__init__.py` (inserted lines only), `ztlearn/utils/tokenizer.py`
  (new), `ztlearn/utils/__init__.py` (inserted lines only, including the `__all__` entries),
  `.rst` files under `docs/source/`, `CLAUDE.md`, `tests/unit/NUMPY_ONLY.md`, new unit,
  integration and regression tests. Any other file only with a reason in the implementation
  report.
- No other file under `ztlearn/` changes: not `Sequential`, `Trainer`, any layer, or anything
  under `ztlearn/backend/`, `ztlearn/autodiff/` or `ztlearn/differentiation/`.
- `GPT` adds no layer class and holds no parameter of its own; it only adds existing layers.
- `generate` uses the model's own `forward` and backend functions that exist (`argmax`,
  `argsort` or `max`, `cumsum`, `uniform`, `where`, `exp`, `concatenate`).
- `decisions.py`: pure functions, full type hints, no imports, the exact signatures of
  section 4. `generate` calls them; it does not repeat a decision as its own `if`.
- No in-place write, no numpy or torch import, no question about the backend or the mode,
  outside the backend. The tokenizer module uses plain Python and `B`.
- No test file under `tests/unit/` contains the text `skip` or `xfail`. No existing test file
  changes other than the one of section 7.
- Code style of `CLAUDE.md`.

## 7. Changes to locked tests of earlier tasks

FEAT-006's AC-14 pinned the whole library: two of its locked tests require that no file
under `ztlearn/` differs from `69cd74e` and that every new `.py` file is in
`ztlearn/dl/layers/transformer/`. That was true when FEAT-006 was delivered and verified
(`bafcd41`), and it stops being true with the first library change of any later task. The
human's lock of this task and re-lock of FEAT-006 is the approval; the acceptance-test author
makes the change before Gate A, and nothing else in that suite changes.

| Suite and file | Why it breaks | Change |
|---|---|---|
| FEAT-006 `tests/acceptance/FEAT-006/test_static_docs.py` | `test_ac14_no_file_that_existed_at_69cd74e_differs_from_it_except_the_layers_export_list` and `test_ac14_the_only_new_python_files_are_in_the_new_package` fail as soon as this task adds `gpt.py` or inserts an export line. | Remove these two tests, leaving a comment in their place that names FEAT-007 and says the criterion was verified at `bafcd41`. Helpers they alone use may stay. |

The rest of FEAT-006's AC-14 stays: the export list of `ztlearn/dl/layers/__init__.py`
changed by inserted lines only, the backend `__all__` lists, and the scans of the
transformer package. This task's own "nothing else changes" requirement (FR-10) is checked
by the verifier's reading (V-01), not by a locked test, so it does not block later tasks.

Before Gate A the acceptance-test author also searches every acceptance suite (REFAC-004 to
REFAC-010, FEAT-001 to FEAT-006) and the existing unit, integration and regression tests for
anything else that reacts to: a new module or exported name in `ztlearn/dl/models/` or
`ztlearn/utils/`; inserted lines in either `__init__.py` or in the `__all__` list of
`ztlearn.utils`; a new subclass of `Sequential`; new docs pages; a stored digest of
`FEAT-006/test_static_docs.py`. Each is reported; a further change to a locked file needs the
human's approval and is added to this table.

## 8. Edge cases and failure paths

- `GPT`: `num_layers` of 1 and 3; `num_heads` of 1 and `embedding_dim`; both `positional`
  values; both `normalization` values; `dropout` of 0 and above 0; sequence lengths 1 and
  `max_length`; batch of 1; a non-empty `layer_prefix`; two `GPT` models with different
  prefixes in one process.
- `generate`: 1-D and 2-D prompts; a list, a numpy array and a backend array as prompt;
  `max_new_tokens` of 0, 1 and more than `max_length`; a prompt longer than `max_length`;
  `temperature` of 0, a small value (0.01), 1 and 2; `top_k` of `None`, 1, a middle value,
  `vocab_size` and more than `vocab_size`; a model with `dropout > 0`; a model that was
  never compiled; a call in `auto` mode; a frozen model.
- Sampling: every sampled token is one of the kept candidates of its step; a token with
  probability 0 is never drawn; with the same seed the same tokens, with another seed other
  tokens; on a model made to give fixed logits, the frequencies of many draws match the
  softmax probabilities.
- `CharTokenizer`: one distinct character; repeated characters; spaces, newlines and
  non-ASCII characters; `encode('')` is `[]` and `decode([])` is `''`; a round trip of the
  training text; `decode` of a list, a numpy array and a backend array.
- `next_token_pairs`: exactly `length + 1` tokens (one pair); `step` larger than 1 and larger
  than `length`; a list, a numpy array and a backend array as input.
- Errors: every case of section 9.

## 9. Error handling requirements

`ValueError`, with a message naming the argument or the offending value, for:

- every violation of "Arguments" in section 4;
- `generate`: an empty prompt, a prompt of rank other than 1 or 2, a token outside
  `[0, vocab_size)`, a prompt with non-integer values;
- `CharTokenizer('')`; a `text` that is not a `str`; `encode` of a character not in the
  vocabulary (the message shows the character); `decode` of an id outside `[0, vocab_size)`;
- `next_token_pairs`: fewer than `length + 1` tokens; `length` or `step` that is not an
  integer of at least 1.

## 10. Acceptance criteria

Tests are in `tests/acceptance/FEAT-007/`. Reference values for `GPT` come from the same
layers assembled by the test in a plain `Sequential` with the same weights (those layers are
pinned by FEAT-003, FEAT-005 and FEAT-006). Reference generations are computed by the test
with its own loop over `model.forward`, in plain Python on the logits.

| ID | Criterion | Level | Test type |
|---|---|---|---|
| AC-01 | `GPT` structure: exported from `ztlearn.dl.models`, a subclass of `Sequential`; constructor defaults (`inspect.signature`); the layer classes, order and names of section 4 for every combination of `positional`, `normalization` and `dropout` of 0 and above; blocks are causal and receive `num_heads`, `units`, `activation`, `dropout`, `normalization`; parameter names are unique; the attributes of section 4; the rows of section 5. | MANDATORY | acceptance |
| AC-02 | `GPT` forward: logits equal those of the hand-assembled `Sequential` with the same weights within `1e-12` (float64), for the cases of section 8; output shape `(N, T, vocab_size)` for `T` of 1 and `max_length`; the length error for `'learned'`. | MANDATORY | acceptance |
| AC-03 | Causality: changing the tokens after position `t` leaves the logits up to `t` exactly unchanged, for both `positional` values, in both modes. | MANDATORY | acceptance |
| AC-04 | Training: `compile()` without a loss uses `sparse_categorical_crossentropy`. On a fixed next-token task the loss falls and held-out next-token accuracy reaches 0.9, in the four configurations (numpy and torch, `manual` and `auto`); greedy generation from a held-out prompt then continues the sequence correctly. Manual and auto gradients of one batch agree within `1e-8` with `dropout = 0.0`. | MANDATORY | acceptance |
| AC-05 | Greedy generation (`temperature = 0`): equals the reference loop for the cases of section 8; the result is a numpy int64 array of the shape of section 4 that starts with the prompt; identical in the four configurations from the same weights; rows of a 2-D prompt equal their 1-D results. | MANDATORY | acceptance |
| AC-06 | Sampling: the properties of section 8; `top_k = 1` equals greedy; with `temperature = 0.01` and distinct logits the result equals greedy; on a model made to give fixed logits, the frequencies of at least 4,000 seeded draws are within 0.03 of the softmax probabilities at `temperature` 1 and 2 and with `top_k`; numpy's global random state is not touched. | MANDATORY | acceptance |
| AC-07 | Side effects of `generate`: every parameter is unchanged and no parameter has a gradient afterwards; a model with `dropout > 0` generates greedily what the same weights give with `dropout = 0`; it works before `compile`; in `auto` mode it works and leaves no traced value; a later `fit` step still works. | MANDATORY | acceptance |
| AC-08 | `context_start`: for every `length >= 1` and `max_length >= 1`, the result is `0` when `length <= max_length` and `length - max_length` otherwise; hence `0 <= result < length` and `length - result <= max_length`. | MANDATORY | formal |
| AC-09 | `top_k_count`: for every `vocab_size >= 1` (and `top_k >= 1` when `has_top_k`), the result is `vocab_size` when `has_top_k` is false, `top_k` when `has_top_k` and `top_k <= vocab_size`, and `vocab_size` when `has_top_k` and `top_k > vocab_size`; hence `1 <= result <= vocab_size`. | MANDATORY | formal |
| AC-10 | Wiring: `generate` calls `context_start` and `top_k_count` (replacing either function changes what `generate` reads or keeps); the values of section 5 for both functions; `decisions.py` has no import statement. | MANDATORY | acceptance |
| AC-11 | Errors: every case of section 9 for `GPT` and `generate`, raised before any token is generated. | MANDATORY | acceptance |
| AC-12 | `CharTokenizer`: the cases of sections 5 and 8 and its errors of section 9. | MANDATORY | acceptance |
| AC-13 | `next_token_pairs`: the cases of sections 5 and 8, the count formula of section 4, dtype and shape, and its errors of section 9; its output trains a `GPT` through `fit` on both backends. | MANDATORY | acceptance |
| AC-14 | Persistence and freezing: `save_weights` / `load_weights` into a fresh `GPT` of the same sizes give identical logits and identical greedy generation; files written on one backend load on the other; a frozen `GPT` is unchanged by a training step. | MANDATORY | acceptance |
| AC-15 | Static and docs: the `.rst` files under `docs/source/` name `GPT`, `generate`, `CharTokenizer` and `next_token_pairs` in prose; `GPT` and `CharTokenizer` have docstrings, `GPT`'s with a reference line and a URL; the three new modules import neither numpy nor torch, contain no in-place write and do not ask about the backend or the mode; both backend `__all__` lists are unchanged; `CharTokenizer` and `next_token_pairs` are in `ztlearn.utils.__all__`. | MANDATORY | acceptance |
| AC-16 | The changed locked test (section 7): `FEAT-006/test_static_docs.py` differs from `bafcd41` only by the removal of the two tests and the comment in their place; the rest of that file's tests are collected and pass. | MANDATORY | acceptance |
| AC-17 | Suites (`slow`): `tests/unit` and `tests/regression` pass in the four configurations; `tests/integration` and `tests/test_conv_pool.py` pass; `tests/acceptance/FEAT-006` passes in the default configuration (it runs the earlier suites). | MANDATORY | acceptance |
| V-01 | Changes are confined to the files of section 6; the two `__init__.py` files changed by inserted lines only; no existing test file changed other than the one of section 7, and that as section 7 says. | MANDATORY | verifier reading |
| V-02 | The `GPT` docstring lists the layers it adds, says the output is logits, and cites Radford et al. (GPT) and Vaswani et al. 2017; the `generate` docstring explains `temperature` and `top_k`. | OPTIONAL | verifier reading |

## 11. Testing strategy

- **Acceptance**: the model against a hand-assembled reference (AC-01, AC-02), structural
  properties (AC-03), a task it must learn (AC-04), generation against a reference loop and
  statistical checks with a fixed seed (AC-05 to AC-07), the text helpers (AC-12, AC-13).
- **Formal**: AC-08 and AC-09. Criteria with test type `formal` follow
  `docs/verified-delivery/formal-contracts.md`. They are reported as *proved*, the others as
  *tested*, never merged. A proof covers the two functions of `decisions.py` only; AC-10
  tests that `generate` uses them.
- **Unit** (implementer): the model, `generate`, the helpers, on numpy; a wiring test for
  each decision function.
- **Integration** (implementer): torch-specific behaviour.
- **Regression**: all earlier suites (AC-17).
- **Not tested automatically**: V-01, V-02.
- No criterion is `eval`.

## 12. Security and privacy

N/A: array maths and string handling only; no I/O beyond the existing weight files, whose
format is unchanged. `decode` and `encode` handle arbitrary text as data.

## 13. Risk assessment *(high risk only)*

Not high risk.

## 14. Rollback / recovery plan *(high risk only)*

Not high risk. One commit on its own branch.

## 15. Assumptions and open questions

- Assumption: `GPT` is a subclass of `Sequential` that adds its layers in the constructor,
  so everything a `Sequential` offers works unchanged and the layer list can be inspected.
- Assumption: the default `init_method` of `GPT` is `'glorot_uniform'` (a `Sequential`
  defaults to `'he_normal'`, which is meant for ReLU networks).
- Assumption: `positional` selects between the two positional layers of FEAT-006;
  `normalization` also selects the final normalisation after the last block.
- Assumption: `generate` returns numpy integers on both backends, prompt included, so the
  result can be passed straight to `decode`.
- Assumption: `temperature = 0` means greedy. Top-k keeps every logit that ties with the
  k-th largest, so it can keep more than `k` candidates on a tie.
- Assumption: sampling uses the backend generator; there is no `seed` argument. The two
  backends give different samples from the same seed.
- Assumption: no key-value cache; a generation step costs one full forward pass.
- Assumption: `CharTokenizer` takes its vocabulary from the text given to the constructor
  and can be rebuilt from `''.join(chars)`; it has no unknown-character token.
- Assumption: `next_token_pairs` belongs with the tokenizer and returns numpy arrays, which
  `fit` accepts on both backends.
- Assumption: the AC-04 task and threshold are checked by the orchestrator against a
  throw-away reference implementation before Gate A and adjusted then if a correct
  implementation cannot meet them.
- Proof assumptions (the `requires` clauses of `test_proofs.py`, word for word; callers must
  guarantee them and nothing proves them): `context_start`: `length >= 1` and
  `max_length >= 1`; `top_k_count`: `vocab_size >= 1` and `implies(has_top_k, top_k >= 1)`.
  `generate` guarantees them by validating its arguments and the prompt before the first
  step. When `top_k` is `None` the middle argument of `top_k_count` is an integer that does
  not matter (the pseudo-code of section 4 passes 0).
- Limitation: Nagini is not installed, so the proofs rest on Z3's model of the two
  functions, cross-checked on random inputs; neither function has a loop.
- Human decision of 2026-12-16 ("go with your recommended actions"): `GPT` as a `Sequential`
  subclass; `'glorot_uniform'` as its default `init_method`; `generate` returning numpy
  integers with the prompt; `temperature` and `top_k` as the only sampling controls, with
  `temperature = 0` greedy and no `seed` argument; `next_token_pairs` in this task; the two
  formal criteria AC-08 and AC-09 with the module `decisions.py`; no speed criterion; and
  the removal of the two FEAT-006 tests of section 7 is accepted as written. The assumptions
  above that cover them are decisions.
- Result of the search of section 7 (2026-12-16): no locked file other than the one needs a
  change, and no existing unit, integration or regression test does. No test enumerates the
  modules or names of `ztlearn/dl/models/` or `ztlearn/utils/`, or the subclasses of
  `Sequential`; the only stored digest of `FEAT-006/test_static_docs.py` is its lock file.
- Formal contracts (AC-08, AC-09): four `ensures` clauses per function, split by case, and
  nine wrong implementations under `mutants/` (four for `context_start`, five for
  `top_k_count`), each with a witness input. The mutants avoid `min` and `max`, which the
  prover's subset does not support.
- Interpretations made by the acceptance tests (recorded before Gate A):
  - AC-10 expects one `context_start(T0 + i, max_length)` call per step and, when sampling,
    at least one `top_k_count` call whose first argument is `top_k is not None` and whose
    last is `vocab_size`; no `top_k_count` call is required when `temperature == 0`. A second
    hidden copy of a decision inside `generate` cannot be detected by a test; `MANUAL.md` has
    a reading step for it.
  - AC-04 task: cyclic counting over 10 tokens from a random start, sequences of length 8,
    embedding size 16, 2 blocks, 2 heads, 128 training and 128 held-out sequences, 8 epochs,
    batches of 32, Adam at 0.01, float64, weights seeded by parameter name. Greedy
    continuation: at least 0.9 of 10 generated tokens are right.
  - AC-06: 8,000 seeded draws (1,000 rows by 8 new tokens), tolerance 0.03, from a model
    whose final `Dense` has zero weights and the logits `[2, 1, 1, 0, -1, 0.5, -2]` in its
    bias (the tie is deliberate), at 10 settings of temperature and `top_k`. Python's and
    torch's global random states are also required to be untouched; greedy generation must
    draw no random number.
  - AC-07 "no traced value": no layer attribute, parameter value or gradient is a tape
    variable or a tensor with a graph after `generate`; `objective` and `optimizer` stay
    `None` on a model that was never compiled.
  - AC-11: the message for a bad prompt contains "token" or "prompt"; for another argument
    its name; for `num_heads` not dividing `embedding_dim`, "head". numpy integers count as
    integers. Not tested: integral floats (`2.0`) for integer arguments or prompt values, a
    ragged prompt, `encode` of a non-`str`, `decode` of a 2-D input.
  - AC-15: `GPT` and `generate` are named in one `.rst` file, `CharTokenizer` and
    `next_token_pairs` in one; `gpt.py` defines exactly one class; `GPT` has a docstring with
    the word "reference" and a URL, `generate` and `CharTokenizer` docstrings of more than
    100 characters; the classes' `__module__` is the module of section 4; a star import of
    `ztlearn.utils` gives the two new names.
  - AC-16: only blank or comment lines may stand in the place of the two removed tests, and
    a comment must name FEAT-007 and `bafcd41`.
- Constraints found by the search (the implementation must respect them): the locked scans
  over library files (no numpy or torch import in any form; `from ztlearn import backend as
  B` only; no augmented assignment, even on an integer; no subscript assignment; no `out=`;
  no `.T`; no array method call such as `.tolist()` or `.reshape()` on anything but `B`;
  none of the words `get_backend`, `set_backend`, `get_differentiation`,
  `set_differentiation`, `get_auto_engine`, `autodiff`, `ZTLEARN_BACKEND`, `ZTLEARN_DIFF`;
  no `random.seed(`, `eval`, `exec` or pickle); `ztlearn.utils` importable without torch; the
  docs must not use the removed names of REFAC-004.
- Two test defects found by the check below and corrected by the acceptance-test author
  before Gate A: a wrong count of test functions in the AC-16 data test (20 for 15), and a
  spot check of `LogIfBusy` in a star import of `ztlearn.utils`, which never provided it.
- Check before Gate A (orchestrator, no evidence log, not part of the delivery): the suite
  was run against a throw-away reference implementation in a scratch copy of `bafcd41`,
  deleted afterwards and not shown to the implementer. FEAT-007 quick set:
  `620 passed, 6 deselected` in about 32 seconds, including the 25 proof cases (clauses
  proved on a correct `decisions.py`, all nine mutants rejected) and the AC-04 training in
  the four configurations with both positional layers, so the 0.9 threshold stands as
  written. The quick sets of REFAC-004 to REFAC-010 and FEAT-001 to FEAT-006 passed, as did
  the unit, regression and integration tests. The six slow AC-17 tests were not executed.

## 16. Approvals

| Gate | By | Date | Notes |
|---|---|---|---|
| A: spec + acceptance tests locked | | | via `scripts/lock-acceptance.sh FEAT-007`; includes section 7 (re-lock of FEAT-006) |
| B: human acceptance (if required) | | | Not required (medium risk) |

## 17. Traceability (filled during delivery)

| Req | AC | Implementation files | Tests | Evidence log | Verdict |
|---|---|---|---|---|---|
| FR-01 | AC-01, AC-02 | | | | |
| FR-02 | AC-03 | | | | |
| FR-03 | AC-04, AC-14 | | | | |
| FR-04 | AC-05, AC-06, AC-11 | | | | |
| FR-05 | AC-06, AC-07 | | | | |
| FR-06 | AC-08 to AC-10 | | | | |
| FR-07 | AC-12 | | | | |
| FR-08 | AC-13 | | | | |
| FR-09 | AC-01, AC-15, V-02 | | | | |
| FR-10 | AC-15 to AC-17, V-01 | | | | |
