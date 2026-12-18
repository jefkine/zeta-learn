# FEAT-015: Encoder-decoder Transformer model and sequence-to-sequence example

| Field | Value |
|---|---|
| Task ID | FEAT-015 |
| Risk class | medium |
| Created | 2026-12-18 |
| Status | DRAFT |
| Source | Human request of 2026-12-13 (LLM building blocks as layers), step 6 of the plan, last task. Decisions D1 to D6 accepted on 2026-12-18. |
| Builds on | commit `5182212` (branch `feat-014-cross-attention`) |

## 1. Problem statement

FEAT-014 added cross-attention and the decoder block, but nothing uses them: the library
has no model that reads one sequence and writes another. This task adds the encoder-decoder
transformer of Vaswani et al. (2017) as a layer (`EncoderDecoder`) and a model
(`Transformer`), a helper that prepares its training data, a `translate` method, and a
small example that trains it.

`fit` takes one input array. The model therefore takes the source tokens and the decoder
input tokens side by side in one array and splits it itself, so `Trainer` is not changed.

## 2. Functional requirements

| ID | Requirement |
|---|---|
| FR-01 | A composite layer `EncoderDecoder` takes integer tokens `(N, S + T)`, the `S` source tokens followed by `T` decoder input tokens, and returns `(N, T, D)`: an encoder (embedding, positions, non-causal `TransformerBlock`s, a final normalisation) whose output is the context of a decoder (embedding, positions, `DecoderBlock`s) (section 4). It has `encode` and `decode` methods and a hand-written `backward`. |
| FR-02 | A model `Transformer` (a `Sequential` subclass) adds an `EncoderDecoder`, a final normalisation and `Dense(target_vocab)`; it outputs logits `(N, T, target_vocab)` and `compile` defaults to `sparse_categorical_crossentropy`. |
| FR-03 | `Transformer.translate(source, start_token, max_new_tokens = None, temperature = 0.0, top_k = None)` encodes the source once and then produces one token per step. |
| FR-04 | A helper `seq2seq_pairs(source, target, start_token)` in `ztlearn.utils` builds the model input and the labels from source and target token arrays. |
| FR-05 | An example `examples/text/seq2seq/seq2seq_transformer.py` trains the model on a generated task (`--task sort`, `reverse` or `add`; default `sort`) and prints loss per token and exact-match accuracy. |
| FR-06 | Everything works on both backends and in both differentiation modes with the same results. |
| FR-07 | Docs describe the layer, the model, `translate`, the helper and the example. |
| FR-08 | Nothing else changes. No backend function is added. `Trainer`, `Sequential`, `GPT` and the existing layers are unchanged. |

Out of scope: padding masks and sequences of different lengths in one batch; an end token
that stops `translate` early; a KV cache; `rotary` positions, experts and weight tying in
this model; beam search; real translation data.

## 3. Non-functional requirements

- **Correctness.** Forward equals the composition of the sublayers stated in section 4;
  the hand-written gradients agree with finite differences and with `auto` mode; torch
  agrees with numpy from the same weights.
- **Speed of the example.** The default run finishes within 5 minutes on this machine
  (V-01).
- **Compatibility.** Every existing call works unchanged. Version stays 2.0.0.
- **Import and write rules.** As for every library file (CLAUDE.md).

## 4. Public interface

### EncoderDecoder (`ztlearn/dl/layers/transformer/encoder_decoder.py`)

```text
EncoderDecoder(source_vocab, target_vocab, source_length, embedding_dim, num_layers, num_heads,
               units = None, activation = 'gelu', dropout = 0.0, normalization = 'layer',
               positional = 'learned', input_shape = None)
```

- Input: tokens `(N, S + t)` with `S = source_length` and `1 <= t <= T`, where the layer is
  built on the per-sample shape `(S + T,)`. Values are whole numbers (a float array of
  whole numbers is accepted, as `Embedding` does: `Trainer` passes floats). Output
  `(N, t, D)` with `D = embedding_dim`; `output_shape` is `(T, D)`.
- `positional` is `'learned'` (`PositionalEmbedding`) or `'sinusoidal'`
  (`PositionalEncoding`). `normalization` is `'layer'` or `'rms'`.
- Sublayers, registered in this order with these names (`n = num_layers`):
  `source_embedding` (`Embedding(source_vocab, D)`), `source_positions`,
  `encoder_1 .. encoder_n` (`TransformerBlock(num_heads, units, activation, dropout,
  causal = False, normalization = normalization)`), `encoder_norm`,
  `target_embedding` (`Embedding(target_vocab, D)`), `target_positions`,
  `decoder_1 .. decoder_n` (`DecoderBlock(num_heads, units, activation, dropout,
  normalization = normalization)`, causal). The layer owns no parameter.
- `encode(source, training = False)`: `source` `(N, S)` tokens; returns the memory
  `(N, S, D)`: `encoder_norm(encoder_n(... encoder_1(source_positions(source_embedding(source)))))`.
- `decode(target, memory, training = False)`: `target` `(N, t)` tokens; returns `(N, t, D)`:
  `h = target_positions(target_embedding(target))`, then `h = decoder_i([h, memory])` for
  each `i`.
- `forward(inputs, training = False)` is `decode(inputs[:, S:], encode(inputs[:, :S]))`.
- `backward(grad)`: runs the decoder blocks in reverse, adds their context gradients, and
  sends the sum back through `encoder_norm` and the encoder; sets every parameter
  gradient. Its return value is the gradient for integer inputs and is not specified
  beyond having the shape of the input.
- The docstring describes the structure and cites Vaswani et al., 2017.

### Transformer (`ztlearn/dl/models/transformer.py`)

```text
Transformer(source_vocab, target_vocab, source_length, target_length, embedding_dim, num_layers, num_heads,
            units = None, activation = 'gelu', dropout = 0.0, normalization = 'layer', positional = 'learned',
            init_method = 'glorot_uniform', model_name = 'ztlearn_transformer', layer_prefix = '')
```

- Layers, in order: `EncoderDecoder(..., input_shape = (source_length + target_length,))`,
  the final normalisation (`LayerNormalization` or `RMSNorm`), `Dense(target_vocab)`.
- Attributes `source_vocab`, `target_vocab`, `source_length`, `target_length`,
  `embedding_dim`, `num_layers`, `num_heads`.
- `compile(loss = 'sparse_categorical_crossentropy', optimizer = {})`.
- `fit`, `evaluate`, `predict`, `save_weights` and `load_weights` are those of
  `Sequential`. The loss reported by `fit` is summed over the `T` target positions (as for
  `GPT`); divide by `T` for loss per token.

### Transformer.translate

```text
translate(source, start_token, max_new_tokens = None, temperature = 0.0, top_k = None)
```

- `source`: integer tokens, 1-D `(S,)` or 2-D `(N, S)`, values in `[0, source_vocab)`.
- `start_token`: an integer in `[0, target_vocab)`, the first decoder input.
- `max_new_tokens`: `None` means `target_length`; otherwise an integer from 0 to
  `target_length`.
- Returns a numpy int64 array of the generated tokens, without the start token:
  `(max_new_tokens,)` for a 1-D source, `(N, max_new_tokens)` for a 2-D one.
- The source is encoded once (`encode`); each step runs `decode` on the tokens so far
  (the start token and the tokens generated), then the model's remaining layers, and takes
  the logits of the last position.
- The choice of a token is that of `GPT.generate`: greedy (the first largest logit) when
  `temperature = 0`, otherwise one draw per step from the backend generator with the
  softmax of `logits / temperature` over the `top_k` largest (all when `None`). The integer
  decision of how many logits are kept is `top_k_count` of `models/decisions.py`, called
  and not repeated. `gpt.py` does not change.
- The model's parameters and gradients are not changed; the model need not be compiled.

### seq2seq_pairs (`ztlearn/utils/tokenizer.py`, exported from `ztlearn.utils`)

```text
seq2seq_pairs(source, target, start_token) -> (inputs, labels)
```

`source` `(N, S)` and `target` `(N, T)` are integer arrays (lists, numpy or backend
arrays). Returns two numpy int64 arrays: `inputs` `(N, S + T)` with
`inputs[i] = source[i] ++ [start_token] ++ target[i, :T - 1]`, and `labels` equal to
`target`: the decoder input is the target shifted right by one (teacher forcing).

### The example (`examples/text/seq2seq/seq2seq_transformer.py`)

Run from its directory. It needs no dataset file. Options (`--help` lists them):
`--task {sort,reverse,add}` (default `sort`), `--digits N` (default 6 for `sort` and
`reverse`: the number of digits in the source; for `add` the digits of each of the two
numbers, default 3), `--samples`, `--embedding`, `--layers`, `--heads`, `--epochs`,
`--batch-size`, `--lr`, `--positional {learned,sinusoidal}`, `--show N` (examples printed
at the end), `--seed`.

- Tasks, on digit tokens: `sort` (the source digits in ascending order), `reverse` (the
  source reversed), `add` (source `a+b`, target the sum with one more digit, leading
  zeros kept). The help text of `--task` says that `add` needs many more epochs.
- 90% of the samples train, 10% are held out.
- It prints a run line with the task, the sizes and the parameter count, then per epoch
  `epoch i/n: train loss/token ... | valid loss/token ... | valid exact match ...`, where
  exact match is the fraction of held-out sources whose greedy `translate` output equals
  the target in every position, then `--show` lines `source -> output (target)`.
- Invalid option values end with a one-line `error: ...` message and a non-zero exit.
- It writes no file.

### Exports

`EncoderDecoder` from `ztlearn.dl.layers.transformer` and `ztlearn.dl.layers`;
`Transformer` from `ztlearn.dl.models`; `seq2seq_pairs` from `ztlearn.utils` (also in its
`__all__`).

## 5. Inputs, outputs and state changes

| Input | Expected output |
|---|---|
| `Transformer(12, 12, 6, 6, 32, 2, 4)`, `forward` on tokens `(4, 12)` | logits `(4, 6, 12)` |
| the same model, `translate(source (4, 6), start_token = 11)` | int64 `(4, 6)`, values in `[0, 12)` |
| `translate(source (6,), 11, max_new_tokens = 2)` | int64 `(2,)` |
| `seq2seq_pairs([[1, 2, 3]], [[3, 2, 1]], 9)` | `([[1, 2, 3, 9, 3, 2]], [[3, 2, 1]])` |
| the example with its defaults | exact match of at least 0.95 on held-out data within 5 minutes (V-01) |

State: what the sublayers keep for `backward`. `translate` leaves no traced value and no
gradient.

## 6. Architectural constraints

- New files: `ztlearn/dl/layers/transformer/encoder_decoder.py`,
  `ztlearn/dl/models/transformer.py`, the example, unit and integration tests; a small new
  module under `ztlearn/dl/models/` is allowed if the token choice is shared code. Changed:
  `ztlearn/utils/tokenizer.py` (the new function only), `ztlearn/utils/__init__.py`, the
  `__init__.py` files of `layers/transformer`, `layers` and `models` (lines added), `.rst`
  files under `docs/source/`, `CLAUDE.md` (by the orchestrator on the human's instruction,
  if a hook refuses the implementer), `tests/unit/NUMPY_ONLY.md` if needed, and the locked
  files of section 7. Any other file only with a reason in the implementation report.
- `gpt.py`, `decisions.py`, `sequential.py`, `trainer.py`, every existing layer file, and
  the backend, autodiff and differentiation packages do not change.
- `EncoderDecoder` and `Transformer` do not have `start_cache`, `stop_cache` or
  `cached_length`.
- The layer keeps nothing that the engines' `release` cannot clear (no list or tuple
  attribute holding traced arrays).
- No test file under `tests/unit/` contains the text `skip` or `xfail`. No existing test
  file changes except those of section 7.
- Code style of `CLAUDE.md`; the example follows the layout of
  `examples/text/shakespeare/shakespeare_gpt.py`.

## 7. Changes to locked tests of earlier tasks

These need the human's approval and a re-lock of each suite named (approved as D6).

| Suite | File | Change | Why |
|---|---|---|---|
| REFAC-004 | `tests/acceptance/REFAC-004/test_float_type.py` | Inserted lines only: a float32 case for `EncoderDecoder`, looked up when the case is built. | The test requires a case for every layer class exported from `ztlearn.dl.layers`. |
| REFAC-006 | `tests/acceptance/REFAC-006/a6common.py` | Inserted lines only: a case for `EncoderDecoder` (integer inputs, as the `Embedding` case). | The same guard. |
| FEAT-008 | `tests/acceptance/FEAT-008/test_perplexity.py`, the test `test_ac01_the_only_name_added_to_utils_all_is_perplexity_and_none_is_removed` | It keeps "no name of `88a3e4a` is removed" and "`perplexity` was added", and tolerates names added by later tasks; the docstring says so. Nothing else in the file changes. | The test asserts that `perplexity` is the only name ever added to `ztlearn.utils.__all__`; this task adds `seq2seq_pairs`. Found by the search below and approved as D7. |

Before Gate A the acceptance-test author searches every acceptance suite (REFAC-004 to
REFAC-010, FEAT-001 to FEAT-014) and the unit, integration, regression and verification
tests for anything else that reacts to: one more class exported from `ztlearn.dl.layers`
and `ztlearn.dl.layers.transformer`; one more class exported from `ztlearn.dl.models` and
a new file there; one more name in `ztlearn.utils` and its `__all__`, and a changed
`tokenizer.py` (digests, line pins, scans); a new directory under `examples/text/`;
changed `__init__.py` files. Each is reported; any further change to a locked file is
brought to the human before it is made. If a locked check rejects a plain change, the
check is reported for amendment, not worked around.

## 8. Edge cases and failure paths

- `S` and `T` equal and different; `T = 1`; a pass with fewer target tokens than `T`;
  1 and more layers; head counts; both `positional` values; both `normalization` values;
  `units` given and default; `dropout` 0 and above 0.
- Source and target vocabularies of different sizes.
- float32 and float64; both backends; both modes; batch 1 and more.
- The decoder is causal: logits at position `t` do not depend on decoder inputs after `t`;
  every position depends on every source token.
- `translate`: 1-D and 2-D source; `max_new_tokens` 0, 1, `target_length`; greedy equals
  feeding the model step by step by hand; sampling repeatable with `B.seed`; the encoder is
  run once per call; after it `fit` works and the parameters are unchanged; dropout is off.
- `seq2seq_pairs`: `T = 1` (inputs are the source and the start token); lists, numpy and
  backend arrays.
- `fit` lowers the loss; a trained small model sorts held-out sequences; `save_weights` /
  `load_weights` into a fresh model give equal outputs; frozen model (`trainable = False`).
- Errors: section 9.

## 9. Error handling requirements

All `ValueError`, raised by the constructor unless stated, each naming the argument.

- `source_vocab`, `target_vocab`, `source_length`, `target_length`, `embedding_dim`,
  `num_layers`, `num_heads`: not an integer of at least 1 (a bool is refused).
- `num_heads` not dividing `embedding_dim`: both numbers.
- `positional` not `'learned'` or `'sinusoidal'`; `normalization` not `'layer'` or `'rms'`;
  `units`, `activation`, `dropout` as in `TransformerBlock`.
- `EncoderDecoder` built on a shape that is not `(L,)` with `L > source_length`: at build,
  the message gives `source_length` and the shape.
- `EncoderDecoder.forward` with fewer than `source_length + 1` or more than `S + T`
  tokens per row: both numbers.
- `translate`: `source` not an integer array, not 1-D or 2-D, its last axis not
  `source_length`, or values outside `[0, source_vocab)`; `start_token` not an integer in
  `[0, target_vocab)`; `max_new_tokens` not `None` or an integer in `[0, target_length]`;
  `temperature` not a finite real number of at least 0; `top_k` not `None` or an integer of
  at least 1. All are raised before the model is run or a number is drawn.
- `seq2seq_pairs`: arrays that are not 2-D integer arrays, different numbers of rows, a
  target with no column, `start_token` not an integer of at least 0.

## 10. Acceptance criteria

Tests are in `tests/acceptance/FEAT-015/`. "Both backends" means numpy and torch; "both
modes" means `manual` and `auto`.

| ID | Criterion | Level | Test type |
|---|---|---|---|
| AC-01 | Interface and structure: the exports of section 4; constructor arguments (leading names and defaults); the sublayers of `EncoderDecoder` by name, order, type and settings; no own parameter; the three layers of `Transformer`; attributes; `output_shape`; parameter names unique; `compile` default loss; neither class has the cache interface. | MANDATORY | acceptance |
| AC-02 | Forward: `encode`, `decode` and `forward` of `EncoderDecoder` equal the compositions of section 4 computed in the test from the layer's own sublayers, and the model's logits equal that followed by its two last layers, within `1e-10` (float64) on both backends for the cases of section 8; a pass with fewer target tokens equals the leading positions of the full pass; float32 within `1e-4`. | MANDATORY | acceptance |
| AC-03 | Causality and dependence: logits at target position `t` are unchanged when decoder inputs after `t` change, and change when any source token changes. | MANDATORY | acceptance |
| AC-04 | Gradients: in `manual` mode every parameter gradient of the model after `objective.backward` agrees with central finite differences of the loss (float64, relative `1e-6`, every parameter, sampled entries); `auto` mode and torch give the same gradients within `1e-9`; with dropout above 0, `manual` and `auto` agree from the same seed. | MANDATORY | acceptance |
| AC-05 | Training: `fit` in the four configurations lowers the loss; a small model trained on the sorting task reaches exact match of at least 0.9 on held-out sequences with greedy `translate` (numpy, `manual`, fixed seed, within the time of an ordinary test); `save_weights` / `load_weights` restore outputs; after a training step no traced value is found on any layer; `trainable = False` sets no gradient. | MANDATORY | acceptance |
| AC-06 | `translate`: shapes and dtype of section 4; greedy output equals a step-by-step loop written in the test with the model's `forward`; `encode` is called once per call and `decode` once per step; `max_new_tokens` 0, 1 and `None`; sampling is repeatable with `B.seed`, draws once per step, and with the same logits and seed chooses the tokens `GPT` chooses; parameters and gradients unchanged; works uncompiled; on both backends and in both modes. | MANDATORY | acceptance |
| AC-07 | `seq2seq_pairs`: the arrays of section 4 for the cases of section 8, numpy int64; the pair fed to the model gives labels aligned so that position `t` of the logits predicts `target[:, t]`. | MANDATORY | acceptance |
| AC-08 | Errors: every case of section 9 raises `ValueError` naming the argument, with the stated content, before any pass or draw where stated. | MANDATORY | acceptance |
| AC-09 | The example: with small sizes it exits 0 on both backends and in both modes, prints the run line, one line per epoch with the three fields, and the `--show` lines; `--help` lists the options; each `--task` runs; invalid values give a one-line `error:` and a non-zero exit; it writes no file; it imports numpy only for making the data. | MANDATORY | acceptance |
| AC-10 | Unchanged: `gpt.py`, `decisions.py`, `sequential.py`, `trainer.py` and the layer files of `layers/attention/` and `layers/transformer/` that existed at `5182212` are byte-identical (digests); outputs and gradients of a `GPT` and of a `DecoderBlock` equal values stored from `5182212` within `1e-12`; the functions of `tokenizer.py` that existed give the same results; both backend `__all__` lists are unchanged. | MANDATORY | acceptance |
| AC-11 | Static and docs: the new library files pass the static rules; the model calls `top_k_count` and does not define it; docstrings describe the structure and cite Vaswani et al., 2017; `.rst` pages name `EncoderDecoder`, `Transformer`, `translate`, `seq2seq_pairs` and the example. | MANDATORY | acceptance |
| AC-12 | Changed locked tests: the REFAC-004 and REFAC-006 files of section 7 differ from `5182212` by inserted lines only; the FEAT-008 file differs only inside the named test; the sets of test functions are unchanged; the named test passes and the two REFAC suites' quick sets pass. | MANDATORY | acceptance |
| AC-13 | Suites (`slow`): `tests/unit` and `tests/regression` pass in the four configurations; `tests/integration` and `tests/test_conv_pool.py` pass; `tests/acceptance/FEAT-014` passes in the default configuration (it runs the earlier suites). | MANDATORY | acceptance |
| V-01 | The example: the orchestrator runs `cd examples/text/seq2seq && OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MPLBACKEND=Agg ../../../.venv/bin/python seq2seq_transformer.py` with its defaults, and the verifier repeats it. Pass: it finishes within 5 minutes; the last valid loss/token is below the first; the last exact match is at least 0.95. The printed lines and the wall time are recorded. | MANDATORY | orchestrator run, repeated by the verifier |
| V-02 | Changes are confined to the files of section 6; the files it lists as unchanged are untouched; no existing test file changed except those of section 7. | MANDATORY | verifier reading |

## 11. Testing strategy

- **Acceptance**: compositions of already verified sublayers computed in the tests; finite
  differences; agreement of modes and backends; a trained small model; a hand-written
  decoding loop; the example as a subprocess; stored values for the unchanged code.
- **Unit** (implementer): numpy. **Integration** (implementer): torch.
- **Regression**: all earlier suites (AC-13).
- **Manual, with recorded output**: V-01. **Reading**: V-02.
- No criterion is `formal`: the one integer decision involved (`top_k_count`) is proved in
  FEAT-007 and reused unchanged. No criterion is `eval`: exact match on a generated task
  with a fixed seed is a deterministic test, not a measured rate of model output quality.

## 12. Security and privacy

No file, network or user data is touched. The example generates its data.

## 13. Risk assessment *(high risk only)*

Not high risk.

## 14. Rollback / recovery plan *(high risk only)*

Not high risk. One commit on its own branch.

## 15. Assumptions and open questions

Decisions accepted by the human on 2026-12-18 ("yes", twice):

- D1: the model input is one array of tokens `(N, S + T)`, split by the model; a helper
  builds it; `Trainer` does not change.
- D2: a composite layer `EncoderDecoder` and a model `Transformer`.
- D3: `translate` encodes once and decodes one token per step.
- D4: no KV cache.
- D5 (revised after trials): one example with `--task {sort,reverse,add}`, default `sort`.
- D6: the locked-test changes of section 7 (re-lock of REFAC-004 and REFAC-006).
- D7 (accepted 2026-12-18, "yes"): the FEAT-008 change of section 7 (re-lock of FEAT-008).

Trials of 2026-12-18 behind D5 (throw-away reference in a scratch copy of `5182212`, no
evidence log; 20,000 samples, embedding 64, 2 layers, 4 heads, 236,748 parameters, numpy,
float32, 3 threads, four runs at once): adding two 3-digit numbers reached exact match
0.088 after 20 epochs at lr 0.001 (158 s), 0.398 with the answer reversed, 0.222 at lr
0.0005 and batch 32; sorting six digits reached 1.000 at epoch 3 (26 s) at lr 0.001. The
reference's hand-written gradients agreed with finite differences to 1.3e-9.

A later trial of the reference's example at the defaults suggested below (sort, 6 digits,
20,000 samples, 4 epochs, lr 0.001, 4 threads, load average 2): 29 s, valid loss/token
0.0214, 0.0062, 0.0016, 0.0009, exact match 0.997, 0.998, 1.000, 1.000 on 2,000 held-out
sequences, 236,812 parameters.

Other assumptions:

- `translate` has no end token: it always produces `max_new_tokens` tokens.
- `rotary`, experts and weight tying are not offered in this model.
- The example's defaults are chosen by the implementer within section 4 so that V-01
  holds; the trial suggests 20,000 samples, embedding 64, 2 layers, 4 heads, lr 0.001 and
  a handful of epochs.

- Result of the search of section 7 (2026-12-18): beyond the three files of section 7 no
  locked or existing test file needs a change. The FEAT-008 test was found by the search
  and approved as D7. The inserts in the two REFAC files (3 and 2 lines) satisfy the
  per-line pins and the added-line caps of FEAT-003 to FEAT-014.
- Constraints found by the search (the implementation must respect them):
  - `layers/__init__.py` and `layers/transformer/__init__.py` are pinned insert-only
    (FEAT-006, FEAT-009): add lines, change none.
  - FEAT-013 forbids `start_cache`, `stop_cache` and `cached_length` on `EncoderDecoder`.
  - The scanners of FEAT-005 to FEAT-008 read `layers/transformer/*.py` and
    `tokenizer.py`: library rules apply to the new code there.
  - The verifier's test of FEAT-007 greps `tokenizer.py` (and `gpt.py`, `decisions.py`) for
    `pytest`, `FEAT-0`, `acceptance` and `hello`: the new function avoids those words.
  - REFAC-004 forbids the removed names `pass_forward`, `pass_backward`, `prep_layer`,
    `backward_pass`, `weight_optimizer` in every example and requires it to compile.
- Interpretations made by the acceptance tests (recorded before Gate A):
  - `translate` calls `encode` and `decode` as methods of the model's first layer
    (the tests wrap them on that instance): `encode` once per call, `decode` once per step.
  - The new model file(s) call `top_k_count` and define neither it nor `context_start`.
  - Every constructor argument error is a `ValueError`, also for a value of a wrong type
    (`source_length = '3'` or `None`); messages name the argument and the number at fault.
  - `seq2seq_pairs` returns arrays that do not share memory with the caller's arrays.
  - The example refuses `--digits 0` (and other invalid values) with a one-line `error:`;
    its run line contains the task name and a parameter count; epoch lines start
    `epoch i/n:` with `train loss/token`, `valid loss/token` and `valid exact match`, each
    followed by a number; `--show` lines contain `->`.
  - Docstrings: `EncoderDecoder` names the sublayers (`source_embedding`,
    `source_positions`, `encoder_1`, `encoder_norm`, `target_embedding`,
    `target_positions`, `decoder_1`), says what `encode`, `decode` and `forward` do, that
    the input is the source tokens followed by the decoder input tokens, that the encoder
    is not causal and the decoder is, names `positional` and `normalization`, and cites
    Vaswani et al., 2017 with the arXiv link. `Transformer` names its three layers, the
    logits, the default loss, the loss summed over the target positions, the input of
    `S + T` tokens, `translate` and `seq2seq_pairs`, with the same citation. `translate`
    and `seq2seq_pairs` name each of their arguments; the latter names `inputs` and
    `labels`.
  - Docs: `.rst` pages name `EncoderDecoder`, `Transformer`, `translate`, `seq2seq_pairs`
    and `seq2seq_transformer.py`; one page has `Transformer` with `translate` and
    `seq2seq_pairs`; one has `EncoderDecoder` with `encode`, `decode`, "source" and
    "target".
  - AC-05's sorting test uses a small model and a fixed seed on numpy in `manual` mode.
- Limits of the test author's own validation: a hook refused its prototype file, so it
  validated only part of the suite in memory, ran no mutation check and did not calibrate
  the sorting test over several seeds. The orchestrator's reference run below is the check
  that the tests are sound; the mutation check was not done by anyone.
- Check before Gate A (orchestrator, no evidence log, not part of the delivery): the suite
  and the three changed locked files were run against a throw-away reference
  implementation in a scratch copy of `5182212`, deleted afterwards and not shown to the
  implementer. FEAT-015 quick set: `546 passed, 7 failed, 6 deselected`; the seven are
  shortcomings of the reference (five docs and docstring tests, `--digits 0` treated as a
  default, `seq2seq_pairs` returning a view), not faults of the tests. The quick sets of
  the twenty-one earlier suites passed (REFAC-004 `1278 passed`, REFAC-006 `541 passed`,
  FEAT-008 `91 passed` with the D7 change, FEAT-014 `374 passed`), as did the unit,
  integration and regression tests with `tests/test_conv_pool.py` (`930 passed`) and the
  verifiers' tests of FEAT-007 to FEAT-014 (`102`, `53`, `110`, `40`, `55`, `126`, `103`,
  `53 passed`). The six slow AC-13 tests were not executed. On the real tree (feature
  missing) the quick set printed `497 failed, 56 passed, 6 deselected`
  (`.work/FEAT-015/evidence/20261218T040830Z-run-acceptance.log`).

## 16. Approvals

| Gate | By | Date | Notes |
|---|---|---|---|
| A: spec + acceptance tests locked | | | via `scripts/lock-acceptance.sh` for REFAC-004, REFAC-006, FEAT-008 and FEAT-015 |
| B: human acceptance (if required) | | | Not required (medium risk) |

## 17. Traceability (filled during delivery)

| Req | AC | Implementation files | Tests | Evidence log | Verdict |
|---|---|---|---|---|---|
| FR-01 | AC-01 to AC-04, AC-08 | | | | |
| FR-02 | AC-01, AC-02, AC-05 | | | | |
| FR-03 | AC-06, AC-08 | | | | |
| FR-04 | AC-07, AC-08 | | | | |
| FR-05 | AC-09, V-01 | | | | |
| FR-06 | AC-02, AC-04 to AC-06 | | | | |
| FR-07 | AC-11 | | | | |
| FR-08 | AC-10, AC-12, AC-13, V-02 | | | | |
