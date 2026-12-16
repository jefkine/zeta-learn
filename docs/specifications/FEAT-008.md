# FEAT-008: Shakespeare GPT example with per-token loss and perplexity

| Field | Value |
|---|---|
| Task ID | FEAT-008 |
| Risk class | medium |
| Created | 2026-12-16 |
| Status | DRAFT |
| Source | Human request of 2026-12-13 (LLM building blocks as layers), step 5 of the plan, third of three tasks. |
| Builds on | commit `88a3e4a` (branch `feat-007-gpt-model`) |

## 1. Problem statement

FEAT-007 added the `GPT` model, `generate`, `CharTokenizer` and `next_token_pairs`. Nothing
yet shows them working together on real text, and the numbers `fit` reports are hard to
read for a language model: `sparse_categorical_crossentropy` sums the loss over the
positions of a sequence, so the reported loss grows with the sequence length and cannot be
compared with the usual "loss per token" or with perplexity.

This task adds a runnable example that trains a character-level GPT on the Shakespeare text
already in the repository and prints generated text, and a small helper that turns a
summed loss into perplexity.

## 2. Functional requirements

| ID | Requirement |
|---|---|
| FR-01 | `perplexity(loss, length)` in `ztlearn.utils` returns `exp(loss / length)`: the perplexity of a loss that was summed over `length` tokens. It accepts one number or a list of numbers (as in `fit`'s statistics). |
| FR-02 | `examples/text/shakespeare/shakespeare_gpt.py` trains a `GPT` on text from `ztlearn/datasets/text/` and, after each epoch, prints the training and validation loss per token and the validation perplexity. |
| FR-03 | After training the example prints text generated from a prompt. |
| FR-04 | The example takes its settings from command-line options with defaults (section 4), runs on either backend and in either differentiation mode through the usual environment variables, and is repeatable for a given `--seed` on one backend. |
| FR-05 | The example needs no download and no plotting window: it reads only files in the repository and writes nothing. |
| FR-06 | The docs describe per-token loss and perplexity and say how to run the example. |
| FR-07 | Nothing else changes. No backend function, layer or model changes. |

Out of scope: a dataset loader with a download; sub-word tokenizers; saving and resuming a
trained model from the example; plots; a learning-rate schedule; changing what `fit`
reports; perplexity inside `Trainer`.

## 3. Non-functional requirements

- **Compatibility.** Existing names and behaviour stay. Version stays 2.0.0.
- **Run time.** With the default options on the numpy backend with 4 threads the example
  finishes in under 10 minutes on the development machine (V-01).
- **Quality.** With the default options the validation loss per token ends below that of
  the unigram model of the training text and below 2.0 (V-01). The automated test uses a
  smaller, fixed setting with its own bound (AC-06).
- **Output.** Plain text on standard output, in the format of section 4, so that a test and
  a reader can find the numbers.
- **Import rules.** As before for library files. The example is not library code, but it
  imports only `ztlearn` and the standard library.

## 4. Public interface

### perplexity (`ztlearn/utils/tokenizer.py`)

```text
perplexity(loss, length = 1)
    loss     a real number, or a list or tuple of real numbers: a loss summed over `length` tokens
             (a 0-d backend array, which `fit` returns on torch, counts as a real number)
    length   an integer of at least 1: the number of tokens the loss was summed over
    returns  exp(loss / length) as a Python float, or a list of floats for a list or tuple
```

Exported from `ztlearn.utils` and in its `__all__`. Plain Python (`math.exp`); a result too
large for a float is `inf`, not an error.

### The example

Run from its own directory, as every example is:

```text
cd examples/text/shakespeare
../../../.venv/bin/python shakespeare_gpt.py [options]
```

| Option | Default | Meaning |
|---|---|---|
| `--text` | `tinyshakespeare.txt` | file name inside `ztlearn/datasets/text/` |
| `--chars` | `200000` | number of leading characters of the file to use (`0`: all) |
| `--length` | `64` | sequence length, also the model's `max_length` |
| `--step` | `8` | distance between training windows |
| `--embedding` | `64` | `embedding_dim` |
| `--layers` | `2` | `num_layers` |
| `--heads` | `4` | `num_heads` |
| `--dropout` | `0.0` | `dropout` |
| `--epochs` | `5` | training epochs |
| `--batch-size` | `32` | batch size |
| `--lr` | `0.003` | Adam learning rate |
| `--validation` | `0.1` | fraction of the characters, taken from the end, kept for validation |
| `--prompt` | `ROMEO:` | generation prompt (its characters must be in the vocabulary) |
| `--generate` | `300` | number of characters to generate (`0`: none) |
| `--temperature` | `0.8` | sampling temperature |
| `--top-k` | `20` | top-k (`0`: no top-k) |
| `--seed` | `1` | seed of the backend generator |

What it does, in order:

1. Reads the text, keeps the first `--chars` characters, builds a `CharTokenizer` on them.
2. Splits the tokens by position: the last `int(len(tokens) * validation)` tokens are the
   validation text.
   Training windows come from `next_token_pairs(train, length, step)`, validation windows
   from `next_token_pairs(validation, length, length)` (no overlap).
3. Seeds the backend, builds `GPT(vocab_size, length, embedding, layers, heads, dropout =
   dropout)`, compiles it with Adam, and prints one line describing the run.
4. For each epoch calls `fit(..., epochs = 1, validation_data = ...)` and prints one line.
5. Prints the generated text between two marker lines.

Output lines the tests and readers rely on (other lines, such as `fit`'s progress bar, may
appear between them):

```text
shakespeare gpt: chars=<n> vocab=<v> train_windows=<a> valid_windows=<b> parameters=<p>
epoch <i>/<n>: train loss/token <x.xxxx> | valid loss/token <y.yyyy> | valid perplexity <z.zz>
--- generated ---
<prompt followed by the generated characters>
--- end ---
```

- `train loss/token` is the mean training loss of the epoch divided by `length`;
  `valid loss/token` is the validation loss divided by `length`; `valid perplexity` is
  `perplexity(validation loss, length)`.
- An option with a bad value (for example a `--prompt` character that is not in the
  vocabulary, too little text for one window, `--heads` not dividing `--embedding`) ends the
  run with a non-zero exit status and a message, before training starts.

## 5. Inputs, outputs and state changes

| Input | Expected output |
|---|---|
| `perplexity(0.0)` | `1.0` |
| `perplexity(math.log(4))` | `4.0` (within `1e-12`) |
| `perplexity(64 * math.log(10), 64)` | `10.0` (within `1e-9`) |
| `perplexity([0.0, math.log(2)], 1)` | `[1.0, 2.0]` |
| `perplexity(1e6)` | `inf` |
| the example with `--epochs 2 --generate 50` | exit 0; one run line, two epoch lines, the markers with a line of `len(prompt) + 50` characters between them (newlines inside the generated text count as characters) |
| the example twice with the same options and `--seed` on one backend | identical epoch lines and generated text |
| the example with `--prompt @` when `@` is not in the text | non-zero exit, a message naming the character, no epoch line |

State: none. The example writes no file.

## 6. Architectural constraints

- Files that may change: `ztlearn/utils/tokenizer.py` (the new function only, added at the
  end; no existing line altered), `ztlearn/utils/__init__.py` (inserted lines only),
  `examples/text/shakespeare/shakespeare_gpt.py` (new), `.rst` files under `docs/source/`,
  `README.rst` (inserted lines only, optional), `CLAUDE.md`, `tests/unit/NUMPY_ONLY.md`, new
  unit, integration and regression tests. Any other file only with a reason in the
  implementation report.
- No other file under `ztlearn/` changes. The existing examples do not change.
- The example uses only the public API: `GPT`, `CharTokenizer`, `next_token_pairs`,
  `perplexity`, `register_opt`, `B.seed`. It sets neither the backend nor the mode itself.
- The example reads its text relative to its own directory
  (`../../../ztlearn/datasets/text/`), as the existing text examples do.
- No in-place write, no numpy or torch import in the library file. No test file under
  `tests/unit/` contains the text `skip` or `xfail`. No existing test file changes.
- Code style of `CLAUDE.md`.

## 7. Changes to locked tests of earlier tasks

None expected. Before Gate A the acceptance-test author searches every acceptance suite
(REFAC-004 to REFAC-010, FEAT-001 to FEAT-007) and the existing unit, integration and
regression tests for anything that reacts to: a new function in
`ztlearn/utils/tokenizer.py` or a new name in `ztlearn.utils.__all__`; a new file under
`examples/`; inserted lines in `README.rst` or the docs. Each is reported; a change to a
locked file needs the human's approval and is added here.

## 8. Edge cases and failure paths

- `perplexity`: a loss of 0; an integer loss; a negative loss (allowed: the result is below
  1); a very large loss (`inf`); an empty list (an empty list back); a tuple; nested lists
  are not accepted; numpy floats and the float values `fit` returns are accepted.
- The example: `--chars 0` (the whole file); `--generate 0` (no marker lines); `--top-k 0`;
  `--dropout` above 0; a text so short that there is no training window or no validation
  window; a prompt longer than `--length`; the torch backend; `auto` mode.
- Errors: section 9.

## 9. Error handling requirements

- `perplexity`: `ValueError` naming the argument for a `length` that is not an integer of at
  least 1 (a bool is not accepted), and for a `loss` that is not a real number or a list or
  tuple of real numbers (a bool, `None`, a string, a nested list), or that is `nan`.
- The example: non-zero exit status and a one-line message on standard error, before
  training, for a text file that does not exist, a text too short for one training window
  and one validation window, a prompt character outside the vocabulary, an empty prompt
  when `--generate` is above 0, and for model sizes that `GPT` rejects (its `ValueError`
  message is shown). Unknown options are rejected by the option parser.

## 10. Acceptance criteria

Tests are in `tests/acceptance/FEAT-008/`. The example is run as a subprocess from its own
directory with `MPLBACKEND=Agg` and small options, one run at a time.

| ID | Criterion | Level | Test type |
|---|---|---|---|
| AC-01 | `perplexity`: exported from `ztlearn.utils` and in its `__all__`; the values of section 5 and the cases of section 8; equal to `math.exp(loss / length)` within `1e-12` relative for a grid of losses and lengths; the result types of section 4. | MANDATORY | acceptance |
| AC-02 | `perplexity` errors: every case of section 9. | MANDATORY | acceptance |
| AC-03 | `perplexity` agrees with the model: for a small `GPT` and a batch of windows, `perplexity(test_on_batch loss, length)` equals the exponential of the mean, over every token of the batch, of the negative log-probability the model gives the right next token (computed by the test from the logits), within `1e-9` in float64. | MANDATORY | acceptance |
| AC-04 | The example runs: with small options (a short text, few windows, 2 epochs) it exits 0 on numpy and on torch, in `manual` and `auto` mode, and prints the run line, one epoch line per epoch and the generated block in the format of section 4; the counts in the run line equal what the test computes from the options; the generated line starts with the prompt, has the requested number of characters and uses only characters of the vocabulary; `--generate 0` prints no block. | MANDATORY | acceptance |
| AC-05 | The printed numbers are consistent: in every epoch line `valid perplexity` equals `exp(valid loss/token)` to the printed precision; and for one small setting the three numbers of the first epoch line equal those the test obtains by running the same steps itself with the public API from the same seed (within `1e-3`). | MANDATORY | acceptance |
| AC-06 | The example learns: with a fixed small setting that runs in under a minute on numpy, the validation loss per token falls from the first to the last epoch and ends below the per-token loss of the unigram model of the training text, measured on the same validation text (computed by the test). | MANDATORY | acceptance |
| AC-07 | Repeatable: two runs with the same options and seed on the numpy backend print identical epoch lines and generated text; another seed gives another generated text. | MANDATORY | acceptance |
| AC-08 | Failure paths of the example: each case of section 9 gives a non-zero exit status, a message on standard error, and no epoch line. | MANDATORY | acceptance |
| AC-09 | Static and docs: the example imports only `ztlearn` and standard-library modules, reads only from `ztlearn/datasets/text/`, opens no file for writing and calls no plotting function; `tokenizer.py` imports neither numpy nor torch and has no in-place write; `.rst` files under `docs/source/` name `perplexity` and the example file and explain per-token loss; both backend `__all__` lists are unchanged; the existing three Shakespeare examples are unchanged (stored digests). | MANDATORY | acceptance |
| AC-10 | Suites (`slow`): `tests/unit` and `tests/regression` pass in the four configurations; `tests/integration` and `tests/test_conv_pool.py` pass; `tests/acceptance/FEAT-007` passes in the default configuration (it runs the earlier suites). | MANDATORY | acceptance |
| V-01 | The default run: the orchestrator runs the example with its default options on numpy with 4 threads, and the verifier repeats it. Both record the wall time, the load average, the epoch lines and the generated text. Pass: under 10 minutes; the last `valid loss/token` is below the first, below the unigram loss per token of the training text, and below 2.0. | MANDATORY | orchestrator run, repeated by the verifier |
| V-02 | Changes are confined to the files of section 6; `tokenizer.py` and the two inserted-lines files changed only as section 6 says; no existing test file changed. | MANDATORY | verifier reading |
| V-03 | The example reads top to bottom as a lesson: short comments say what each step does and why; the docs say what perplexity means (a perplexity of `k` is the uncertainty of a fair choice among `k` characters). | OPTIONAL | verifier reading |

## 11. Testing strategy

- **Acceptance**: the helper against `math.exp` and against the model's own probabilities
  (AC-01 to AC-03); the example as a subprocess with small options (AC-04 to AC-08).
- **Unit** (implementer): `perplexity` on numpy.
- **Integration** (implementer): one small example run on torch.
- **Regression**: all earlier suites (AC-10).
- **Manual, with recorded output**: V-01. **Reading**: V-02, V-03.
- No criterion is `formal`: the task has no decision over integers and flags (the helper is
  floating-point arithmetic, the example is I/O). No criterion is `eval`.

## 12. Security and privacy

The example reads a text file from a fixed directory of the repository; `--text` is a file
name joined to that directory, and a name containing a path separator is rejected. Nothing
is downloaded, written or executed. No personal data.

## 13. Risk assessment *(high risk only)*

Not high risk.

## 14. Rollback / recovery plan *(high risk only)*

Not high risk. One commit on its own branch.

## 15. Assumptions and open questions

- Assumption: the example uses the two Shakespeare files already tracked in
  `ztlearn/datasets/text/` (`tinyshakespeare.txt`, 1,115,390 characters, 65 distinct;
  `tinyshakespeare_short.txt`, 13,672 characters). No loader and no download are added.
- Assumption: `perplexity` is a small helper in `ztlearn.utils`, next to the tokenizer;
  `fit` and `Trainer` keep reporting the summed loss.
- Assumption: the example takes command-line options, unlike the older examples, so that a
  test can run it small and a reader can scale it up.
- Assumption: validation text is the end of the text, not a random sample of windows, so no
  validation character is seen in training.
- Assumption: the default options of section 4 come from a trial of 2026-12-16 (100,000
  characters, `length` 64, `embedding` 64, 2 layers, 4 heads, `step` 16: about 7 seconds an
  epoch on numpy, validation loss per token 2.19 after 3 epochs). The orchestrator runs the
  defaults against a throw-away reference before Gate A and adjusts the defaults, the AC-06
  setting or the V-01 bounds then if a correct implementation cannot meet them.
- Assumption: the example draws no plot. The older examples call `plot_metric`; this one
  prints numbers so that it can be tested.
- Human decision of 2026-12-16 ("all, go with the recommendations"): the text files already
  in the repository and no download; `perplexity` as a helper in `ztlearn.utils` with `fit`
  unchanged; command-line options on the example; validation text taken from the end; no
  plot; and the three layers of testing (AC-04 to AC-08, AC-06, V-01) are accepted. The
  assumptions above that cover them are decisions.
- Result of the search of section 7 (2026-12-16): no locked or existing test file needs a
  change. Locked scans that apply to the new code are listed below as constraints.
- Clarifications made before Gate A, from the acceptance-test author's report:
  - The split is `int(len(tokens) * validation)` tokens from the end (section 4).
  - `fit` returns 0-d backend arrays in its statistics on torch; `perplexity` accepts them
    (section 4).
  - AC-05 "within `1e-3`": a perplexity printed to two decimals cannot be compared to
    `1e-3` absolute, so the tests allow the printed precision (0.0051) plus `1e-3` relative.
  - Section 9 "one-line message" applies to the example's own checks; a value the option
    parser rejects prints the parser's usage and error.
  - Not specified and not tested: `--chars` larger than the file (the whole file is the
    natural reading), `--validation` outside (0, 1), `--epochs 0`, a float or numpy integer
    `length`, a numpy array as `loss`.
- Interpretations made by the acceptance tests (recorded before Gate A):
  - Output is parsed as UTF-8; the three kinds of line are matched as whole lines. The
    generated block is the text between `--- generated ---` and `--- end ---` without the
    newline that ends the first marker line and the newline before the second; its length
    is `len(prompt) + generate`. There is exactly one of each marker, or none with
    `--generate 0`.
  - `parameters` in the run line is the total number of elements of `model.parameters()`.
  - AC-05 reproduces the first epoch in the test process, so the example must follow the
    order of section 4 exactly: read the text as UTF-8, tokenizer, split, windows,
    `B.seed(seed)`, `GPT(vocab_size, length, embedding, layers, heads, dropout = dropout)`
    with every other argument at its default, `compile(optimizer =
    register_opt(optimizer_name = 'adam', lr = lr))`, then `fit(train_x, train_y,
    batch_size = ..., epochs = 1, validation_data = (valid_x, valid_y))` with `shuffle_data`
    at its default; the float type is not changed; nothing draws a random number between
    the seed and the first `fit`.
  - AC-06 setting: 20,000 characters, `length` 32, `step` 8, `embedding` 32, 1 layer, 2
    heads, 4 epochs, batch 32, `lr` 0.003, seed 1; the unigram loss uses add-one smoothing
    and is evaluated on the targets of the validation windows; the whole run must take under
    60 seconds.
  - AC-08: an error is one non-blank line on standard error without a traceback; an empty
    prompt with `--generate 0` is accepted; a `--text` with a path separator is rejected.
  - AC-09: the docs test wants one `.rst` page that names `perplexity`, says "per token" or
    "per-token", mentions the sum and the division by the length; `shakespeare_gpt.py` is
    named in a page; `ztlearn.utils.__all__` gains `perplexity` and nothing else.
- Constraints found by the search (the implementation must respect them): the locked scans
  of FEAT-007 and earlier over `ztlearn/utils/tokenizer.py` (no numpy or torch import in
  any form, no augmented or subscript assignment, no `out=`, no `.T`, no array method call
  on anything but `B`, a standard-library module or a literal, none of the backend and mode
  words); REFAC-004 compiles every file under `examples/` and forbids the removed names
  there and in the docs; `tests/verification/FEAT-007/test_gaps.py` (not part of a standard
  suite) fails if `tokenizer.py` contains `pytest`, `FEAT-0`, `acceptance` or `hello`.
- Check of the defaults (orchestrator, 2026-12-16, scratch script outside the repository
  with the public API, numpy, 4 threads, load average 2.4 at the start; not delivery
  evidence): 200,000 characters gave 22,492 training and 312 validation windows; 5 epochs
  took 182 seconds; validation loss per token 2.159, 1.901, 1.803, 1.784, 1.754; unigram
  loss per token 3.319. The defaults and the V-01 bounds stand as written.
- Check before Gate A (orchestrator, no evidence log, not part of the delivery): the suite
  was run against a throw-away reference implementation in a scratch copy of `88a3e4a`,
  deleted afterwards and not shown to the implementer. FEAT-008 quick set:
  `91 passed, 6 deselected` in about 25 seconds. The quick sets of REFAC-004, REFAC-009,
  FEAT-001, FEAT-006 and FEAT-007 passed, as did the unit, regression and integration
  tests. The six slow AC-10 tests were not executed. The check showed one thing the spec
  had not said (0-d backend arrays from `fit` on torch), now in section 4.

## 16. Approvals

| Gate | By | Date | Notes |
|---|---|---|---|
| A: spec + acceptance tests locked | | | via `scripts/lock-acceptance.sh FEAT-008` |
| B: human acceptance (if required) | | | Not required (medium risk) |

## 17. Traceability (filled during delivery)

| Req | AC | Implementation files | Tests | Evidence log | Verdict |
|---|---|---|---|---|---|
| FR-01 | AC-01 to AC-03 | | | | |
| FR-02 | AC-04 to AC-06, V-01 | | | | |
| FR-03 | AC-04, AC-07 | | | | |
| FR-04 | AC-04, AC-07, AC-08 | | | | |
| FR-05 | AC-09 | | | | |
| FR-06 | AC-09, V-03 | | | | |
| FR-07 | AC-09, AC-10, V-02 | | | | |
