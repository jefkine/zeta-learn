# FEAT-016: Padding masks for attention and the encoder-decoder model

| Field | Value |
|---|---|
| Task ID | FEAT-016 |
| Risk class | medium |
| Created | 2026-12-18 |
| Status | DRAFT (decisions accepted; awaiting acceptance tests and Gate A) |
| Base | `master` at `6b19be5` (was drafted at `103e62e`; see section 15) |

## 1. Problem statement
`Transformer` (FEAT-015) needs every source to have exactly `source_length` tokens and every
target exactly `target_length`: there are no padding masks, the loss counts every position and
`translate` has no end token. Real sequence-to-sequence data has sentences of different
lengths in one batch. Without masks, padded positions are attended to like real tokens and
the model is trained to predict padding. This task adds the three missing pieces: attention
that ignores padded keys, a loss that ignores padded labels, and a `translate` that can stop.

## 2. Functional requirements
| ID | Requirement |
|---|---|
| FR-01 | `MultiHeadAttention.forward` and `TransformerBlock.forward` take an optional `mask` `(N, T)` (non-zero: real token); key positions with mask 0 get attention weight exactly 0 for every query, combined with the causal mask when `causal = True`. |
| FR-02 | `CrossAttention.forward` and `DecoderBlock.forward` take an optional `context_mask` `(N, S)`; context positions with mask 0 get weight exactly 0. |
| FR-03 | A new objective `masked_sparse_categorical_crossentropy` (short name `masked_scce`): as `sparse_categorical_crossentropy`, but a label of `-1` marks a position that gives no loss, no gradient and is not counted in the accuracy. |
| FR-04 | `EncoderDecoder(..., pad_token = None)` and `Transformer(..., pad_token = None)`: with a pad token the source mask (`source != pad_token`) is built inside the layer and given to every encoder block and to the cross-attention of every decoder block; `Transformer.compile` then defaults to the masked loss. With `pad_token = None` nothing changes. |
| FR-05 | `seq2seq_pairs(source, target, start_token, pad_token = None)`: with a pad token the labels are `-1` where the target is the pad token; a target row with a real token after a pad token is refused (right padding only). |
| FR-06 | `Transformer.translate(..., end_token = None)`: a row that has produced the end token produces `pad_token` from then on; when every row has ended, no further pass is run. The result keeps the shape `(N, max_new_tokens)`. |
| FR-07 | The gradients are exact (finite differences) with masks, in `manual` mode, in `auto` mode and on torch. |
| FR-08 | The seq2seq example gets `--min-digits` (default: equal to `--digits`, i.e. off): sources of mixed lengths, padded on the right, trained with the masked loss and decoded with an end token. |

## 3. Non-functional requirements
- **Compatibility.** Every existing call works unchanged and gives bit-identical results when
  no mask and no pad token is given. Weight files are unchanged (a mask is not a parameter).
- **Performance.** Without a mask no extra array operation is done per pass; with one, one
  multiply of the mask per attention layer.
- No new backend function (the backend `__all__` is pinned at 119 names).

## 4. Public interface
```text
MultiHeadAttention.forward(inputs, training = False, mask = None)
TransformerBlock.forward(inputs, training = False, mask = None)
    mask: None or (N, T), any dtype; non-zero = real. Applies to the KEYS (which positions may be attended to).

CrossAttention.forward([x, context], training = False, context_mask = None)
DecoderBlock.forward([x, context], training = False, context_mask = None)
    context_mask: None or (N, S). The decoder's own attention gets no padding mask (see D2).

objectives:  'masked_sparse_categorical_crossentropy', 'masked_scce'  ->  MaskedSparseCategoricalCrossEntropy
    logits (N, C) or (N, T, C); labels (N,) or (N, T), whole numbers in [0, C) or -1 (ignored); label_dtype 'int64'
    loss        = -1/N * sum over the positions with label >= 0 of log p[..., y]
    derivative  = (softmax - onehot) / N at those positions, exactly 0 at ignored ones
    accuracy    = mean of (argmax == y) over those positions; 0.0 when there is none
    MaskedSparseCategoricalCrossEntropy.ignore_label = -1

EncoderDecoder(source_vocab, target_vocab, source_length, embedding_dim, num_layers, num_heads, units = None,
               activation = 'gelu', dropout = 0.0, normalization = 'layer', positional = 'learned',
               input_shape = None, pad_token = None)
    encode(source, training = False)                              -> memory; remembers the source mask
    decode(target, memory, training = False, source_mask = None)  -> uses the given mask, else the remembered one

Transformer(..., layer_prefix = '', pad_token = None)
    compile(loss = None, optimizer = ...)   default loss: masked when pad_token is set, else as today
    translate(source, start_token, max_new_tokens = None, temperature = 0.0, top_k = None, end_token = None)

seq2seq_pairs(source, target, start_token, pad_token = None) -> (inputs, labels)

examples/text/seq2seq/seq2seq_transformer.py   --min-digits N   (1 <= N <= --digits; default: --digits)
```
`pad_token` is a whole number in `[0, source_vocab)` and `[0, target_vocab)` (one id for both
sides). `end_token` is in `[0, target_vocab)`, differs from `pad_token`, and needs a model
built with `pad_token`.

## 5. Inputs, outputs and state changes
| Input | Expected output / state change |
|---|---|
| `MultiHeadAttention` pass with `mask` | `attention_weights[n, h, i, j] == 0` exactly where `mask[n, j] == 0`; rows still sum to 1 |
| the same pass with the masked positions' input values changed | outputs at real positions unchanged (bit-identical on one backend) |
| `mask` of all ones | results bit-identical to `mask = None` |
| a mask row with no real position | `ValueError` (the softmax would be 0/0) |
| `Transformer` with `pad_token`: a batch where one source is padded | its logits at real target positions equal those of the unpadded source in a model of the shorter source length with the same weights (tolerance `1e-5` float32, `1e-9` float64) |
| padded source positions, padded target positions | the gradient of every parameter is unchanged when the token values at those positions change; the embedding rows receive exactly 0 from them |
| `masked_scce` with no label `-1` | loss, derivative and accuracy equal `scce` |
| `translate(..., end_token = e)` | after the first `e` in a row every later token is `pad_token`; rows that have not ended are unaffected by the others |
| layer attributes after a pass | the mask is kept untraced (through `B.detach`) and released like other pass state; `attention_weights` as today |

## 6. Architectural constraints
- Reuse `masked_softmax` and `attend(query, key, value, mask)` of `attention/functions.py`
  unchanged (FEAT-012 pins six of those functions by source digest): the padding mask is
  broadcast to the scores (`(N, 1, 1, T)`) and multiplied with the causal mask before the call.
- The backward passes need no new arithmetic: masked weights are exactly 0, as with the
  causal mask. The mask gets no gradient.
- `Sequential.add`, `Stack` and `Residual` do not pass masks: a mask is given by a composite
  that calls its sublayers itself (`EncoderDecoder`). `Trainer`, `Sequential`, `GPT`,
  `decisions.py`, `choice.py` (except the end-token step in `translate`), the backend, autodiff
  and differentiation packages stay byte-identical.
- The cache interface of FEAT-013: a `mask` given while the cache is on raises `RuntimeError`
  (incremental decoding does not pad).
- Library rules: backend through `B`, no in-place writes, no augmented assignment, no numpy
  import outside the allowed places, no asking for the backend or the mode. The mask must not
  be kept in a list or tuple attribute.
- The existing `sparse_categorical_crossentropy` is not changed: FEAT-004 specifies and tests
  that a negative label raises `IndexError` there.

## 7. Affected components and dependencies
| Component | Change | Risk of side effects |
|---|---|---|
| `layers/attention/multihead.py`, `cross.py` | optional mask argument | the unmasked path must stay bit-identical |
| `layers/transformer/block.py`, `decoder.py` | pass the mask on | same |
| `layers/transformer/encoder_decoder.py` | `pad_token`, builds and passes the source mask | same |
| `models/transformer.py` | `pad_token`, default loss, `end_token` in `translate` | same |
| `ztlearn/objectives.py` | new class and two registry names | suites that walk the registry |
| `ztlearn/utils/tokenizer.py` | `pad_token` in `seq2seq_pairs` | none |
| `examples/text/seq2seq/seq2seq_transformer.py` | `--min-digits` | FEAT-015 example tests |
| `docs/source/*.rst`, `CLAUDE.md` (orchestrator, on the human's instruction) | prose | none |

Locked tests expected to need an approved change (grep, 2026-12-18; the search decides):
- `tests/acceptance/FEAT-015/test_interface.py`: exact signatures of `EncoderDecoder`,
  `Transformer`, `translate`, `seq2seq_pairs` (each gains one last argument).
- `tests/acceptance/FEAT-015/test_unchanged.py` and `tests/acceptance/FEAT-014/` stored file
  digests (`files_5182212.json`, `files_6b848b0.json`): they pin `multihead.py`, `block.py`,
  `cross.py`, `decoder.py` as unchanged.
- `tests/acceptance/FEAT-014/test_interface.py`, `FEAT-006/test_structure.py`: constructor
  signatures only (not expected to break: only `forward` gains an argument).
- Suites that walk `ObjectiveFunction._functions` (FEAT-004, FEAT-011, REFAC-008) and
  FEAT-004 `test_registry.py`: a new objective that takes integer labels with `-1`.
- FEAT-015 example tests (option list, `--help`).

**Before Gate A the acceptance-test author searches every locked suite and the verifiers'
tests for pins this feature breaks, reports each for approval, and changes only what was
approved.** No new exported layer class is added, so the REFAC-004 / REFAC-006 layer tables
need no row.

## 8. Edge cases and failure paths
- Invalid input: mask of the wrong shape; a mask row with no real token; `pad_token` not a
  whole number or outside either vocabulary; `end_token` without `pad_token`, equal to it, or
  outside the vocabulary; a source row made only of pad tokens; a label below `-1` or at
  or above `C`; a target with a real token after a pad token in `seq2seq_pairs`.
- Missing data: every label of a batch ignored: loss 0.0, gradient all zeros, accuracy 0.0.
- A source with no padding in a model with `pad_token`: identical to the unmasked result.
- `start_token == pad_token` is refused in `translate` and `seq2seq_pairs` when a pad token is used.
- Permissions / dependency failure / concurrency: n/a.

## 9. Error handling requirements
`ValueError` naming the argument and the value at fault, raised before any pass or draw, for
every invalid argument above; `IndexError` for a label outside `{-1} ∪ [0, C)` (as `scce`
for its range); `RuntimeError` for a mask given while the cache is on. The example prints a
one-line `error: ...` and exits non-zero for a bad `--min-digits`.

## 10. Acceptance criteria
| ID | Criterion (Given / When / Then) | Level | Test type | Test(s) |
|---|---|---|---|---|
| AC-01 | Interface: the signatures of section 4, the two registry names, `ignore_label`, defaults that leave today's behaviour. | MANDATORY | acceptance | `tests/acceptance/FEAT-016/test_interface.py` |
| AC-02 | Unmasked path: with no mask and no pad token, stored outputs, gradients, `generate` and `translate` tokens of `103e62e` are reproduced bit for bit; an all-ones mask equals no mask. | MANDATORY | acceptance | `test_unchanged.py` |
| AC-03 | `MultiHeadAttention` and `TransformerBlock` with `mask`: weights exactly 0 at masked keys and rows summing to 1; outputs at real positions equal an independent numpy computation and do not change when masked inputs change; with `causal = True` both masks hold; with `rotary = True` too. | MANDATORY | acceptance | `test_self_attention.py` |
| AC-04 | `CrossAttention` and `DecoderBlock` with `context_mask`: the same properties for the context; `cross_attention_weights` exactly 0 at masked positions. | MANDATORY | acceptance | `test_cross_attention.py` |
| AC-05 | Gradients with masks: finite differences for every parameter and for the inputs of the four layers and of the whole model, in `manual` and `auto` mode on numpy (float64, relative error below `1e-6`); torch `manual` and `auto` agree with numpy from the same weights. | MANDATORY | acceptance | `test_gradients.py` |
| AC-06 | `masked_scce`: values against an independent computation for `(N, C)` and `(N, T, C)`; equals `scce` when nothing is ignored; ignored positions give exactly zero gradient; accuracy over real positions; all-ignored batch; label errors; works through `Trainer` (labels converted to int64); differentiable in `auto` mode. | MANDATORY | acceptance | `test_masked_loss.py` |
| AC-07 | `EncoderDecoder` / `Transformer` with `pad_token`: a padded source gives, at real target positions, the logits of the unpadded source in a shorter model with the same weights; changing pad-position token values changes no logit at a real position and no parameter gradient under the masked loss; the default loss is the masked one. | MANDATORY | acceptance | `test_model.py` |
| AC-08 | `seq2seq_pairs` with `pad_token`: labels `-1` exactly at pad positions, inputs as before, copies, right-padding check and the other errors. | MANDATORY | acceptance | `test_pairs.py` |
| AC-09 | `translate` with `end_token`: per row the tokens up to and including the first end token equal those of a single-row call, the rest is `pad_token`; the number of `decode` calls is the longest unfinished length; without `end_token` the result is as today; one draw per step still. | MANDATORY | acceptance | `test_translate.py` |
| AC-10 | Training: a small model learns to sort sources of 2 to 6 digits (mixed in one batch, padded) to held-out exact match of at least 0.95 with a fixed seed (numpy, `manual`); `auto` mode and torch give the same first-batch loss; save and load reproduce the logits. | MANDATORY | acceptance | `test_training.py` |
| AC-11 | Errors of section 9, each raised before any pass or draw, and the cache `RuntimeError`. | MANDATORY | acceptance | `test_errors.py` |
| AC-12 | Example: `--min-digits` accepted and refused as specified; a tiny run prints the usual lines with padded samples shown without their padding; it writes no file. | MANDATORY | acceptance | `test_example.py` |
| AC-13 | Static and docs: library rules in every changed file; `functions.py`, `Trainer`, `Sequential`, `gpt.py`, `decisions.py` and the backend digests unchanged; docstrings name `mask`, `context_mask`, `pad_token`, `end_token`, the right-padding rule and the `-1` label; the `.rst` pages name them. | MANDATORY | acceptance | `test_static_docs.py` |
| AC-14 | Changed locked tests: only approved lines differ and each still fails on a wrong implementation of what it keeps pinning. | MANDATORY | acceptance | `test_changed_tests.py` |
| AC-15 | Unit, integration, regression, `tests/test_conv_pool.py` and the quick set of every earlier acceptance suite pass, each in its own subprocess (`slow`). | MANDATORY | acceptance | `test_suites.py` |
| V-01 | `seq2seq_transformer.py --min-digits 2` at its other defaults, 4 threads: finishes within 5 minutes, the last valid loss/token is below the first, the last valid exact match is at least 0.95. (Sizes to be confirmed by a trial before Gate A, as in FEAT-015.) | MANDATORY | manual | `MANUAL.md` |
| V-02 | Reading: the diff touches only the files of section 7. | MANDATORY | manual | `MANUAL.md` |

No criterion is `formal` (no new integer decision module; the end-token bookkeeping is array
code) or `eval`.

## 11. Testing strategy
Acceptance tests against independent numpy formulations and finite differences; implementer's
unit tests (numpy) and integration tests (torch); a trial of the example before Gate A to fix
V-01's numbers and AC-10's sizes; the orchestrator's throw-away reference run before the lock,
as in earlier tasks. Not tested: the Sphinx build.

## 12. Security and privacy
N/A: array code and a synthetic-data example; no file is written, nothing is downloaded.

## 13. Risk assessment *(high risk only)*
n/a

## 14. Rollback / recovery plan *(high risk only)*
n/a

## 15. Assumptions and open questions
| # | Decision | Recommendation | Why |
|---|---|---|---|
| D1 | How a mask reaches a layer | A keyword argument of `forward` (`mask`, `context_mask`), passed down by the composite that owns the layers | It is explicit and stateless, reads like Keras and PyTorch, and leaves `Sequential` and `Trainer` alone. The alternative, setting an attribute on the layer before the pass, hides the data flow from a learner. |
| D2 | Which attention gets a padding mask | Encoder self-attention and cross-attention (the source). The decoder's own attention gets none; targets must be padded on the right | With right padding the causal mask already stops every real position from seeing later padding, and the outputs at padded target positions are ignored by the loss. One mask instead of two, and the rule is easy to teach. |
| D3 | How the loss ignores padding | A new objective `masked_sparse_categorical_crossentropy` that ignores the label `-1` | Changing `scce` would break its locked rule that a negative label is an error, and objectives are built by name without arguments, so a fixed, documented ignore label is the simplest contract. `-1` cannot be a class id. |
| D4 | Where the user says "this id is padding" | `pad_token` on `EncoderDecoder` and `Transformer`; the masks are built inside | A beginner writes one argument; an expert can still call the layers with their own masks. |
| D5 | End token in `translate` | Yes, `end_token = None` | Without it mixed-length outputs cannot be decoded sensibly; it is ten lines and off by default. |
| D6 | Loss reduction of the masked loss | Sum over real positions, mean over the batch, like every other objective | Consistency. The example divides by the mean number of real tokens to print loss per token, and says so. |
| D7 | Out of scope | Single-head `Attention`, `GPT` (right-padded decoder-only data needs only the masked loss, which it can already use by name), left padding, per-head or `(N, T, T)` masks | Keeps the task the size of FEAT-015. Each can be added later without changing this interface. |
| D8 | One task or two | One | The layer masks have no user-visible effect without the model and the loss; splitting doubles the gates. |

- Assumption: one pad id is shared by the source and target vocabularies.
- The example's mixed-length task and V-01 thresholds were fixed after a trial (below): they stand as written in section 10.
- D1 to D8 accepted by the human as recommended, 2026-12-19. FEAT-016 and REFAC-011 are prepared
  together (one acceptance-test author, one Gate A) because they need the same locked
  "unchanged" tests relaxed; they are implemented and verified as two tasks, REFAC-011 first.
- Base moved to `6b19be5` (FEAT-017 merged): where this spec says `103e62e` for "unchanged"
  comparisons and stored results, read `6b19be5`. `Trainer.fit` now has `log`; the example
  already has the FEAT-017 defaults (`--lr 0.0003`, `--batch-size 32`, `log = False`).
- The "unchanged since a commit" tests now carry a `LATER_CHANGES` list
  (`tests/acceptance/REL-001/test_unchanged.py` pins every file under `ztlearn/`;
  `tests/acceptance/FEAT-015/test_unchanged.py` pins the model and layer files): this task's
  changed library files are added to those lists, with the human's approval at Gate A.
  `tests/acceptance/FEAT-017/test_static_docs.py` pins every file under `ztlearn/` and
  `examples/` to `ca25cee` except five: it needs the same.
- Unreleased changes are recorded under `### Unreleased` in `CHANGELOG.md` (the first `## `
  heading must stay equal to the installed version; the text must not contain a task id and
  every backticked identifier in it must exist in the library source).
- Result of the search (acceptance-test author, 2026-12-19). Eleven locked files in eight suites
  are changed, each prepared for the human's approval at Gate A (both tasks together):
  - `tests/acceptance/REL-001/test_unchanged.py`, `tests/acceptance/FEAT-015/test_unchanged.py`,
    `tests/acceptance/FEAT-017/test_static_docs.py`: the changed library and example files are
    added to `LATER_CHANGES`.
  - `tests/acceptance/FEAT-014/test_unchanged.py`: a `LATER_CHANGES` list with `multihead.py`
    and `block.py`.
  - `tests/acceptance/FEAT-017/test_changed_tests.py`: its record of those lists; its "other
    file" example is now `decisions.py`.
  - `tests/acceptance/FEAT-017/test_example_seq2seq.py`: tolerates the `--min-digits` option.
  - `tests/acceptance/FEAT-015/test_interface.py`: the `loss` default of `Transformer.compile`
    may be `'sparse_categorical_crossentropy'` or `None` (the other signatures are checked by
    prefix and already tolerate a last argument).
  - `tests/acceptance/REFAC-004/test_float_type.py`, `tests/acceptance/REFAC-006/test_components.py`,
    `tests/acceptance/REFAC-008/test_components.py`: the two names of the masked objective are
    left out of the lists of objectives that take one-hot or float targets (as the two sparse
    names already are).
  - `tests/acceptance/FEAT-004/conftest.py`: an autouse fixture shows that suite the registry
    without the two new names. Alternative not taken: changing FEAT-004's own tests, which
    FEAT-004, FEAT-006, FEAT-009 and FEAT-012 pin line by line (four more suites to change and
    re-lock). Cost of the fixture: no FEAT-004 test sees the new objective; AC-06 covers it.
- Interpretations by the acceptance-test author: the gradient of a padded source position is
  tested at layer level and through a shorter model with sinusoidal positions; the end-token
  step touches only `transformer.py`; this suite does not pin `gpt.py` or `choice.py`
  (REFAC-011 does).
- Constraints for the implementer found by the search and by the check below:
  - when no mask is given, `TransformerBlock`, `DecoderBlock` and `EncoderDecoder` call their
    sublayers' `forward` without the `mask` / `context_mask` keyword (the locked
    `tests/acceptance/FEAT-013/test_clean_state.py` replaces a sublayer's `forward` by a
    function without it);
  - `tests/unit/test_objective_gradients.py` needs a case for the new objective class (it
    requires one per class; REFAC-004, FEAT-014 and FEAT-015 re-run the unit suite);
  - `tokenizer.py` must not contain the words `pytest`, `FEAT-0`, `acceptance` or `hello`.
- Verifiers' tests expected to fail afterwards (not acceptance tests, run by no script; the
  human decides whether they are edited): `tests/verification/FEAT-017/test_gaps.py`
  (`test_only_expected_library_and_example_files_differ_from_base`,
  `test_relaxed_pins_still_fail_for_other_files`), `tests/verification/FEAT-015/test_example_unchanged.py`
  (`test_files_listed_unchanged_have_no_diff`), `tests/verification/REL-001/test_gaps.py`
  (`test_nothing_public_added_is_missing_from_changelog`, until the changelog entry exists;
  `test_ztlearn_byte_identical_except_version` already fails).
- Check before the lock (orchestrator, 2026-12-19): a throw-away reference implementation of
  both tasks in a scratch worktree outside the repository, removed afterwards, never shown to
  the implementer, no evidence log.
  - This suite's quick set against it: `189 passed, 2 failed`; the two are the docs tests of
    AC-13 (the reference had no docs). One test bug was found and corrected by the author
    (AC-06: the all-ignored step is now done on a fresh model with plain `sgd`, because Adam's
    moments move parameters on a zero gradient). On the real tree (feature missing):
    `146 failed, 45 passed, 34 deselected`
    (`.work/FEAT-016/evidence/20261219T122940Z-run-acceptance.log`).
  - Every earlier quick set against it passed, except one test in each of REFAC-004, FEAT-014
    and FEAT-015 that re-runs the unit suite (the missing unit case above).
  - AC-10 (sizes unchanged): passed with seeds 5, 6, 7 and 8, about 31 s.
  - V-01 trial, `--min-digits 2` at the other defaults, seeds 1 to 4: 45 to 50 s each; last
    valid exact match 0.9975, 1.0000, 1.0000, 1.0000; last valid loss/token below the first in
    all four. Dips in the middle of a run occur in this mode (seed 3: 0.8095 at epoch 3;
    seed 2: 0.9245 at epoch 2); only the last epoch counts.
  - The full suite against it (slow tests included): `2 failed, 220 passed`, the same two docs
    tests. The list of earlier suites now holds only folders that contain a test file
    (`tests/acceptance/REFAC-001` to `REFAC-003` hold none in a working tree).

## 16. Approvals
| Gate | By | Date | Notes |
|---|---|---|---|
| A: spec + acceptance tests locked | | | via `scripts/lock-acceptance.sh` for FEAT-016 and each changed suite |
| B: human acceptance (if required) | | | not required |

## 17. Traceability (filled during delivery)
| Req | AC | Implementation files | Tests | Evidence log | Verdict |
|---|---|---|---|---|---|
