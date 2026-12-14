# FEAT-004: Sparse categorical cross-entropy on logits with integer labels

| Field | Value |
|---|---|
| Task ID | FEAT-004 |
| Risk class | medium |
| Created | 2026-12-14 |
| Status | DRAFT |
| Source | Human request of 2026-12-13 (LLM building blocks as layers), step 3 of the plan. |
| Builds on | commit `30df9ec` (branch `feat-003-activations-norms`) |

## 1. Problem statement

A language model predicts the next token out of a vocabulary. Its target for each position is
one integer, the token id. The library's only multi-class loss, `categorical_crossentropy`,
cannot be used for this:

- It needs one-hot targets, an array of shape `(batch, time, vocabulary)`. For a vocabulary
  of thousands of tokens that array is mostly zeros and larger than the model.
- It takes probabilities, so the model must end in a softmax layer, and the loss clips the
  probabilities to avoid `log(0)`. Computing the loss from the logits (the values before the
  softmax) is exact and cannot overflow.
- `Trainer` converts every label array to the float type, so integer labels do not reach an
  objective as integers.

This task adds one objective that takes logits and integer labels, and lets `Trainer` pass
integer labels to it. Nothing else changes.

## 2. Functional requirements

| ID | Requirement |
|---|---|
| FR-01 | The objective registry has `sparse_categorical_crossentropy` and the short name `scce`, both for the class `SparseCategoricalCrossEntropy`, usable in `compile(loss = ...)`. |
| FR-02 | Its loss is the cross-entropy between the softmax of the logits and the integer labels, as section 4 defines, for 2-D logits `(N, C)` with labels `(N,)` and for 3-D logits `(N, T, C)` with labels `(N, T)`. |
| FR-03 | It has a hand-written derivative with respect to the logits (`manual` mode); in `auto` mode its forward code is traced. It works on the numpy and on the torch backend with the same results. |
| FR-04 | Its accuracy is the fraction of positions whose largest logit is at the label. |
| FR-05 | `Trainer` (`fit`, `train_on_batch`, `test_on_batch`, `evaluate`) passes labels to this objective as int64 arrays; for every other objective labels are converted to the float type as before. Labels may be given as numpy integer arrays, float arrays holding whole numbers, or lists. |
| FR-06 | Called directly, the objective accepts integer labels and float labels holding whole numbers. |
| FR-07 | The docs name and describe the objective; its class has a docstring with the equations and a reference. |
| FR-08 | Nothing else changes: every existing objective, layer and model behaves as before. No backend function is added. |

Out of scope: an `ignore_index` or padding mask; label smoothing; class weights; a per-token
mean (see section 4 for the reduction); a logits form of the existing
`categorical_crossentropy` or `binary_crossentropy`; perplexity; any layer.

## 3. Non-functional requirements

- **Compatibility.** Existing names and behaviour stay. Both backend `__all__` lists are
  unchanged. Version stays 2.0.0.
- **Accuracy.** float64 loss and derivative within `1e-12` of the reference; float32 within
  `1e-5`.
- **Numerical safety.** Finite loss and derivative, and no floating-point warning, for logits
  from -1000 to 1000, including a row whose label has the smallest logit. No clipping of
  probabilities.
- **Float type.** The loss and the derivative have the dtype of the logits (float32 or
  float64), whatever the dtype of the labels.
- **Speed.** `benchmarks/cnn_batch.py` and `benchmarks/rnn_batch.py` (numpy, `manual`, 4
  threads): at most 1.05 times the time at `30df9ec`. Measured as the best minimum of at
  least 10 alternating rounds with no other job running on the machine; the load average is
  recorded with the files.
- **Import rules.** As before: no numpy or torch import outside the backend, no in-place
  write outside the backend, nothing under `ztlearn/dl/` asks for the backend or the mode.

## 4. Public interface

### The objective (`ztlearn/objectives.py`)

```text
names   'sparse_categorical_crossentropy', 'scce'      class SparseCategoricalCrossEntropy

z       logits, shape (N, C) or (N, T, C), float
y       labels, shape (N,)   or (N, T),    whole numbers in [0, C)

log p   = z - logsumexp(z over the last axis)          computed with the row maximum taken out
loss    = mean over the batch axis of the sum over the other axes of  -log p[..., y]
          (N, C):     -1/N * sum_n      log p[n, y_n]
          (N, T, C):  -1/N * sum_n,t    log p[n, t, y_nt]
d loss / d z = (softmax(z) - onehot(y)) / N            shape of z
accuracy     = mean over all positions of (argmax of z over the last axis == y)
```

- The class follows the existing pattern: `loss(predictions, targets, np_type)`,
  `derivative(predictions, targets, np_type)`, `accuracy(predictions, targets)`,
  `objective_name`. `ObjectiveFunction('scce').name` is `'SparseCategoricalCrossEntropy'`.
- **Reduction.** The loss follows the rule of the library's other objectives: sum over every
  axis but the batch, mean over the batch. For `(N, T, C)` logits it is therefore the mean
  over sequences of the summed token losses, `T` times the per-token mean.
- **The model ends in logits.** The last layer has no softmax (for example `Dense(C)` with no
  activation). `predict` returns logits.
- **Labels.** The objective converts its labels to int64 itself, so integer arrays of any
  width, float arrays holding whole numbers and lists give the same result. A label below 0
  or at or above `C` raises `IndexError` (a negative label does not count from the end).
  Labels whose shape is not the shape of the logits without the last axis raise `ValueError`.
  Logits with fewer than 2 or more than 3 dimensions raise `ValueError`. A float label that
  is not a whole number is not specified.
- With `C = 1` the loss is 0 and the derivative is 0.

### Trainer (`ztlearn/dl/models/trainer.py`)

- An objective class may state the dtype its labels need with a class attribute
  `label_dtype` (here `'int64'`); `ObjectiveFunction.label_dtype` gives it, and is `None` for
  the existing objectives.
- `train_on_batch` and `test_on_batch` convert the label batch to that dtype when it is
  given, and to `B.floatx()` otherwise (today's behaviour). The data batch is converted to
  `B.floatx()` as before.
- No new argument on any `Trainer` or `Sequential` method.

## 5. Inputs, outputs and state changes

| Input | Expected output |
|---|---|
| `forward([[0., 0.]], [0])` | `0.6931471805599453` (ln 2) |
| `forward([[1., 2., 3.]], [2])` | `0.40760596444438` (to 14 places) |
| `backward([[1., 2., 3.]], [2])` | `[[0.09003057, 0.24472847, -0.33475904]]` |
| `forward([[[0., 0.], [0., 0.]]], [[0, 1]])` (one sequence of two tokens) | `1.3862943611198906` (2 ln 2) |
| `forward([[1000., 0.]], [1])` | `1000.0`, no warning |
| `accuracy([[1., 3.], [2., 0.]], [1, 1])` | `0.5` |
| `forward([[1., 2.]], [2])` | `IndexError` |
| `ObjectiveFunction('scce').label_dtype`, `ObjectiveFunction('cce').label_dtype` | `'int64'`, `None` |

State: none. No file format changes.

## 6. Architectural constraints

- Files that may change: `ztlearn/objectives.py`, `ztlearn/dl/models/trainer.py`, `.rst`
  files under `docs/source/`, `CLAUDE.md` (the sentences on labels and on objectives become
  incomplete), `tests/unit/NUMPY_ONLY.md` (a row for each new unit test that uses the
  `numpy_only` fixture), `tests/unit/test_objective_gradients.py` (additions only: a data
  generator and one row of `CASES` for the new class; see section 15), new unit, integration
  and regression tests. Any other library file
  only with a reason in the implementation report.
- No file under `ztlearn/backend/`, `ztlearn/autodiff/` or `ztlearn/differentiation/`
  changes: the engines already pass the label batch through untouched, and the objective is
  written from existing backend functions (`max`, `exp`, `sum`, `log`, `take_along_axis`,
  `argmax`, `where`, `arange`, ...), which the tape already traces.
- The value taken out for numerical safety (the row maximum) must not change the gradient in
  `auto` mode.
- `Trainer` does not name this objective: it reads `label_dtype` only.
- No test file under `tests/unit/` contains the text `skip` or `xfail`. No existing test file
  changes other than those of section 7 and the addition to
  `tests/unit/test_objective_gradients.py` named above.
- Code style of `CLAUDE.md`.

## 7. Changes to locked tests of earlier tasks

Three locked files assume that every objective of the registry takes targets with the shape
of the predictions (one-hot or probabilities). The new objective takes integer labels with
one axis fewer, so it cannot run through those tests. The human's lock of this task and
re-lock of each suite below is the approval of these changes; the acceptance-test author
makes them before Gate A, and nothing else in those suites changes.

| Suite and file | Why it breaks | Change |
|---|---|---|
| REFAC-004 `tests/acceptance/REFAC-004/test_float_type.py` | `test_ac03_objective_backward_keeps_float_type` runs every registry name with 0/1 float targets of the shape of the predictions. | The two new names are left out of that test's list: two lines (a comment and a filtering `return`) are inserted in `objective_names()` before its existing `return`, which is kept unchanged and is no longer reached. FEAT-004's AC-08 checks the float type of the new objective. |
| REFAC-006 `tests/acceptance/REFAC-006/test_components.py` | `test_ac12_registry_is_covered` requires the registry to equal a fixed set of 15 names; the tests it guards use one-hot targets. | The guard compares the registry without the two new names, by the same two inserted lines in this file's `objective_names()`. FEAT-004's AC-04 and AC-05 make the same checks (tape against `backward` and finite differences) with integer labels. |
| REFAC-008 `tests/acceptance/REFAC-008/test_components.py` | `test_ac11_guard_the_registries_are_covered` requires the registry to equal `OBJ_NAMES`; the tests that use it have one-hot targets. | The same two inserted lines: the guard compares the registry without the two new names. FEAT-004's AC-06 checks numpy against torch and `torch.autograd`. |

The changes are insertions only, because FEAT-003's locked AC-13 holds per-line digests of
these three files and fails when one of their lines is altered or removed; that is why the
old `return` stays below the new one. Unlike in FEAT-003, the new names are not added to the earlier tests, because those tests
cannot express integer labels; the coverage they would have given is in this task's own
criteria, as named above. Before Gate A the acceptance-test author also searches every
acceptance suite (REFAC-004 to REFAC-010, FEAT-001 to FEAT-003) for any other test that
reacts to a new objective name or class, to `Trainer`'s label conversion, or to a new
attribute on `ObjectiveFunction`, and reports each one; a further change needs the human's
approval and is added to this table.

## 8. Edge cases and failure paths

- Logits: all equal; one very large (±1000); the label at the smallest logit; `C = 1`;
  `C = 2`; a large `C` (1,000); batch of 1; `T = 1`; float32 and float64.
- Labels: int32, int64, uint8, float32 and float64 holding whole numbers, a list; every
  class used; the same class everywhere.
- Label errors: -1, `C`, far out of range; wrong shape (`(N, 1)` for `(N, C)` logits, `(N,)`
  for `(N, T, C)` logits, one-hot `(N, C)`); logits with 1 or 4 dimensions.
- `Trainer`: labels given as an int64 array, an int32 array, a float array and a list reach
  the engine as int64; with another objective, labels still reach the engine as the float
  type; `fit` with shuffling, with validation data, and with a last batch smaller than the
  others.
- The same model object compiled first with `categorical_crossentropy` and then with `scce`.
- A model with no trainable parameter reaching the loss (every gradient zero, as today).

## 9. Error handling requirements

`IndexError` for a label outside `[0, C)`; `ValueError` for a label shape that does not match
and for logits that are not 2-D or 3-D. The errors are raised by `forward`, `backward` and
`accuracy` alike, on both backends, in both modes. An unknown objective name raises as
before, and its message lists the new names.

## 10. Acceptance criteria

Tests are in `tests/acceptance/FEAT-004/`. Expected values come from the definitions of
section 4, computed by the tests with Python's `math` module and plain Python loops (using
exact sums in float64), not from the library and not from a torch function alone.

| ID | Criterion | Level | Test type |
|---|---|---|---|
| AC-01 | Registry: both names are in `ObjectiveFunction._functions` with the class `SparseCategoricalCrossEntropy`; the 15 earlier names are still there with their classes; `name`; `label_dtype` is `'int64'` for the new names and `None` for each earlier name. | MANDATORY | acceptance |
| AC-02 | Loss values: `forward` equals a Python-loop reference within `1e-12` (float64) and `1e-5` (float32) for 2-D and 3-D logits over the cases of section 8; the values of section 5; the result has the dtype of the logits for every label dtype of section 8; inputs are not modified. | MANDATORY | acceptance |
| AC-03 | Numerical safety: finite and warning-free loss and derivative for logits in [-1000, 1000], including the label at the smallest logit (loss within `1e-9` relative of the exact value); `C = 1` gives 0. | MANDATORY | acceptance |
| AC-04 | Derivative (`manual`, float64): `backward` equals `(softmax - onehot) / N` from a Python-loop reference within `1e-12`, agrees with central differences of `forward` within `1e-6`, has the shape and dtype of the logits, and each row of it sums to 0 within `1e-12`; 2-D and 3-D. | MANDATORY | acceptance |
| AC-05 | `auto` mode on numpy: the tape gradient of `forward` with respect to the logits equals `backward` within `1e-9`, for 2-D and 3-D logits, also with one logit at ±1000. | MANDATORY | acceptance |
| AC-06 | Torch: `forward`, `backward` and `accuracy` equal numpy's within `1e-12` (float64) and `1e-5` (float32), with the same dtype names; the `torch.autograd` gradient of `forward` equals `backward` within `1e-9`; labels given as tensors, numpy arrays and lists are accepted. | MANDATORY | acceptance |
| AC-07 | Equivalence with the existing loss: for logits in [-5, 5], `forward(z, y)` equals `categorical_crossentropy` applied to `softmax(z)` and the one-hot of `y` within `1e-9`, and `backward(z, y)` equals that loss's derivative passed through the softmax activation's `backward` within `1e-9`; 2-D and 3-D. | MANDATORY | acceptance |
| AC-08 | Float type: under `floatx` float32 and float64, and for float32 and float64 logits, `forward` and `backward` return the dtype of the logits, on both backends. | MANDATORY | acceptance |
| AC-09 | Accuracy: equals a Python-loop count for 2-D and 3-D logits; the value of section 5; ties resolved as `argmax` does (first maximum); a Python `float` comes back from the engines. | MANDATORY | acceptance |
| AC-10 | Errors: every case of section 9 and of "label errors" in section 8 raises the stated type from `forward`, `backward` and `accuracy`, on both backends and in both modes; a negative label never gives a value. | MANDATORY | acceptance |
| AC-11 | `Trainer` label conversion: with this objective the engine receives the label batch as int64 for each label form of section 8, and the data batch as the float type; with `categorical_crossentropy` and `mse` the engine receives labels as the float type exactly as before; `test_on_batch` and `evaluate` do the same; the same model recompiled with another loss follows the new loss. | MANDATORY | acceptance |
| AC-12 | Same gradients as the one-hot route: from the same weights, a model ending in `Dense(C)` with `scce` and integer labels and a model ending in `Dense(C, activation = 'softmax')` with `categorical_crossentropy` and one-hot labels give the same loss within `1e-9` and the same parameter gradients within `1e-8` (float64), in each of the four configurations. | MANDATORY | acceptance |
| AC-13 | Training: (A) a classifier of `Dense` layers with integer labels `(N,)`, and (B) a sequence model `Embedding(V, C)` then `LayerNormalization` giving `(N, T, C)` logits with labels `(N, T)`, each trained with `fit` for a fixed number of epochs in each of the four configurations: the loss falls, the final accuracy of (A) is at least 0.9 on its separable task, `evaluate` returns the same kind of statistics as for other objectives, and loss and accuracy are Python floats. Manual and auto gradients of one batch agree within `1e-8` (float64). | MANDATORY | acceptance |
| AC-14 | Static and docs: the `.rst` files under `docs/source/` name `sparse_categorical_crossentropy` and say that it takes logits and integer labels; the class has a docstring with a reference line and a URL; no file under `ztlearn/backend/`, `ztlearn/autodiff/` or `ztlearn/differentiation/` differs from `30df9ec` (stored digests); both backend `__all__` lists equal the lists stored at `30df9ec`; `objectives.py` and `trainer.py` import neither numpy nor torch and contain no in-place write; `trainer.py` does not contain the text `sparse` or `scce`. | MANDATORY | acceptance |
| AC-15 | Existing objectives unchanged: `forward`, `backward` and `accuracy` of each of the 15 earlier names give bit-identical results to values stored at `30df9ec`, for 2-D inputs and, where defined, 3-D inputs. | MANDATORY | acceptance |
| AC-16 | The changed locked tests (section 7): each of the three guards passes; each still fails when a name other than the two new ones is added to or removed from a copy of the registry (checked by the test on perturbed copies); the REFAC-004 objective test is collected for exactly the 15 earlier names; no other line of the three files changed (digests of their content at `30df9ec`). | MANDATORY | acceptance |
| AC-17 | Suites (`slow`): `tests/unit` and `tests/regression` pass in the four configurations; `tests/integration` and `tests/test_conv_pool.py` pass; `tests/acceptance/FEAT-003` passes in the default configuration (it runs the earlier suites). | MANDATORY | acceptance |
| V-01 | Speed limit of section 3, measured as section 3 says, with the evidence files and the load average. | MANDATORY | orchestrator measurement, repeated by the verifier |
| V-02 | Changes are confined to the files of section 6; no existing test file changed other than the three of section 7, and those changed only as section 7 says. | MANDATORY | verifier reading |
| V-03 | The docstring gives the equations of section 4, says that the inputs are logits and that the model must not end in a softmax, and states the reduction. | OPTIONAL | verifier reading |

## 11. Testing strategy

- **Acceptance**: values and derivatives against references the tests compute themselves
  (AC-02 to AC-04), agreement between modes and backends (AC-05, AC-06), equivalence with the
  existing one-hot route at the level of the objective (AC-07) and of a model (AC-12), the
  path through `Trainer` (AC-11, AC-13).
- **Unit** (implementer): the objective on the numpy backend; `Trainer`'s label conversion.
- **Integration** (implementer): torch-specific behaviour.
- **Regression**: all earlier suites (AC-17); existing objectives bit-identical (AC-15).
- **Not tested automatically**: V-01, V-02, V-03.
- No criterion is `formal` or `eval`.

## 12. Security and privacy

N/A: array maths only; no I/O.

## 13. Risk assessment *(high risk only)*

Not high risk.

## 14. Rollback / recovery plan *(high risk only)*

Not high risk. One commit on its own branch.

## 15. Assumptions and open questions

- Assumption: the loss takes logits, not probabilities. The name follows Keras, where the
  same name takes probabilities unless `from_logits = True`; here there is no such switch,
  and the docs say so. The existing `categorical_crossentropy` keeps taking probabilities.
- Assumption: the reduction is the library's rule (sum over the non-batch axes, mean over
  the batch), so the loss of a sequence model grows with the sequence length. The common
  language-model figure, the mean per token, is this value divided by `T`; reporting it (and
  perplexity) is left to the model task.
- Assumption: `Trainer` learns the label dtype from the objective (`label_dtype`) and names
  no objective. The alternative, leaving `Trainer` alone and letting the objective convert
  float labels back to integers, was rejected: it is exact only up to 2^24 in float32 and
  hides the conversion.
- Assumption: the objective also converts labels itself, so that direct calls and tests with
  float whole-number labels work.
- Assumption: no `ignore_index`. Character-level data has no padding; a mask can be added
  with the tokenizer task if needed.
- Assumption: token ids given as model input keep going through `Trainer` as the float type,
  as today (`Embedding` converts them); this task changes labels only.
- Assumption: the three guards of section 7 are changed by leaving the new names out, not by
  adding them, for the reason given there.
- Human decision of 2026-12-14 ("all accepted"): logits as input, the library's reduction
  (sum over the non-batch axes, mean over the batch), `Trainer` reading `label_dtype` from
  the objective, strict labels, no `ignore_index`, smoothing or weights, and the three
  locked-file changes of section 7 are accepted as written. The assumptions above that cover
  them are decisions.
- Finding of the search of section 7 (2026-12-14): no further locked file needs a change.
  One existing unit test does: `tests/unit/test_objective_gradients.py` requires a
  finite-difference case for every class of the objective registry
  (`test_every_objective_class_has_a_case`), and locked REFAC-004 runs the unit suite. It is
  not a locked file; section 6 now lets the implementer add the case (additions only), so
  the new class gets that test too.
- Interpretations made by the acceptance tests (recorded before Gate A):
  - AC-11: "the engine receives" is checked by wrapping `gradients` of the engine class in
    use; for `test_on_batch` and `evaluate`, by wrapping `ObjectiveFunction.forward` and
    `accuracy`. A test objective with `label_dtype` `'int32'` or `'float64'` must get
    exactly that dtype, which is how "`Trainer` reads `label_dtype` only" is tested.
  - Lists as labels are tested in `train_on_batch` and `test_on_batch`; `fit` and `evaluate`
    need arrays, because `minibatches` reads `.shape` (existing behaviour).
  - Python floats (AC-13): `type(x) is float` for `train_on_batch`, `test_on_batch`, the
    engine results and the lists of `evaluate`; the per-epoch means of `fit` are only
    required to be finite, as today.
  - AC-14 docs: `sparse_categorical_crossentropy` with "logits" and "integer" within 800
    characters in one `.rst` file. Added beyond the spec: `scce` and
    `SparseCategoricalCrossEntropy` must appear in the docs too, and `trainer.py` must
    contain `label_dtype`. "`trainer.py` does not contain `sparse` or `scce`" is checked
    without regard to case, comments included. The in-place scan allows the integer counter
    `batch_num += 1`, which exists at `30df9ec`.
  - The loss is a numpy or torch scalar of the logits' dtype, not a Python float.
  - Tolerances: AC-02 float32 is `1e-5` absolute on cases with values below 40; AC-03 is
    relative (`1e-9` float64, `1e-6` float32 for the loss; `1e-12` and `1e-5` for the
    derivative), because float32 cannot hold `1e-5` absolute at a loss of 1000; accuracy is
    compared at `1e-6`.
  - AC-03 "no warning": warnings as errors, and numpy set to raise on overflow, invalid and
    divide; underflow is allowed.
  - AC-10: logits with 0, 1 or 4 dimensions raise `ValueError` whatever the labels; a scalar
    label for 2-D logits raises `ValueError`; the order of `ValueError` and `IndexError`
    when both apply is not specified and not tested.
  - AC-12 adds a 3-D variant (`Embedding`, `LayerNormalization`, softmax) and a comparison
    after one SGD step.
  - AC-13: model A is 3 clusters in 4 features, 60 samples, 30 epochs of Adam at 0.05; model
    B learns next token = token + 1 modulo 5, 25 epochs at 0.1. "The loss falls" is the last
    epoch below the first and the whole-set loss below its value before training.
  - AC-16: each of the three files may gain at most 6 inserted lines, and the added text
    must contain `FEAT-004` and both names.
  - Not specified and not tested: a float label that is not a whole number.
- Constraints found by the search (no test change needed; the implementation must respect
  them):
  - Locked REFAC-009 sabotages the exact line
    `return B.divide(predictions - targets, predictions.shape[0])` of `MeanSquaredError` in
    `objectives.py`; it must stay verbatim.
  - Locked REFAC-004 counts constructions of `ObjectiveFunction`: `Trainer` reads
    `self.objective.label_dtype` and builds no objective per batch.
  - Locked scans: no `torch` text, `get_backend`, `set_backend` or private backend attribute
    under `ztlearn/dl/`; no numpy import, no in-place write in `objectives.py` and
    `trainer.py`.
- Check before Gate A (orchestrator, no evidence log, not part of the delivery): the suite
  was run against a throw-away reference implementation in a scratch copy of `30df9ec`,
  deleted afterwards and not shown to the implementer. FEAT-004 quick set:
  `2063 passed, 9 deselected`; its three slow AC-16 tests ran and passed (`27 passed` for
  that file); the six slow AC-17 tests were not executed. Quick sets of REFAC-005 to
  REFAC-010 and FEAT-001 to FEAT-003 passed; REFAC-004 gave `1 failed, 1266 passed`, the
  failure being its run of the unit suite on `test_objective_gradients.py`, the finding
  above. The acceptance-test author's own in-memory stand-in (`.work/FEAT-004/stub/`) was
  deleted before implementation.
- Proof assumption: none.

## 16. Approvals

| Gate | By | Date | Notes |
|---|---|---|---|
| A: spec + acceptance tests locked | | | via `scripts/lock-acceptance.sh FEAT-004`; includes section 7 (re-locks of REFAC-004, REFAC-006 and REFAC-008) |
| B: human acceptance (if required) | | | Not required (medium risk) |

## 17. Traceability (filled during delivery)

| Req | AC | Implementation files | Tests | Evidence log | Verdict |
|---|---|---|---|---|---|
| FR-01 | AC-01 | | | | |
| FR-02 | AC-02, AC-03, AC-07 | | | | |
| FR-03 | AC-04 to AC-06, AC-08 | | | | |
| FR-04 | AC-09 | | | | |
| FR-05 | AC-11 to AC-13 | | | | |
| FR-06 | AC-02, AC-10 | | | | |
| FR-07 | AC-14, V-03 | | | | |
| FR-08 | AC-14 to AC-17 | | | | |
