# FEAT-012: Rotary position embeddings (RoPE)

| Field | Value |
|---|---|
| Task ID | FEAT-012 |
| Risk class | medium |
| Created | 2026-12-17 |
| Status | DRAFT |
| Source | Human request of 2026-12-13 (LLM building blocks as layers), step 6 of the plan, fourth task. Order accepted on 2026-12-17 (FEAT-011 decision D6). |
| Builds on | commit `ae180a0` (branch `feat-011-weight-tying`) |

## 1. Problem statement

`GPT` tells the model where a token is by adding a position vector to its embedding:
learned (`PositionalEmbedding`) or sinusoidal (`PositionalEncoding`). Most current language
models use rotary position embeddings instead (RoPE, Su et al. 2021): nothing is added to
the embeddings; inside every attention layer the query and key vectors are rotated by an
angle that grows with the position, so the attention score between two positions depends
on their distance. RoPE has no parameter.

This task adds the rotation to `MultiHeadAttention`, passes the choice through
`TransformerBlock`, and gives `GPT` and the example a third positional scheme.

## 2. Functional requirements

| ID | Requirement |
|---|---|
| FR-01 | `MultiHeadAttention` takes a new last argument `rotary = False`. With `True` the query and key of every head are rotated by position before the scores are computed (section 4). The values are not rotated. No parameter is added. |
| FR-02 | The hand-written `backward` handles the rotation; `manual` and `auto` mode and the two backends agree. |
| FR-03 | `TransformerBlock` takes a new last argument `rotary = False` and passes it to its `attention` sublayer. |
| FR-04 | `GPT` accepts `positional = 'rotary'`: no positional layer is added, and every block is built with `rotary = True`. `'learned'` and `'sinusoidal'` are as before. |
| FR-05 | With `rotary = False` and with the two existing `positional` values everything is exactly as before: same layers, names, outputs, gradients and weight files. |
| FR-06 | `examples/text/shakespeare/shakespeare_gpt.py` takes `--positional {learned,sinusoidal,rotary}` (default `learned`) and passes it to `GPT`. Without it the output is unchanged. |
| FR-07 | Docs describe the argument, the scheme and the option. |
| FR-08 | Nothing else changes. No backend function is added. |

Out of scope: `rotary` on the single-head `Attention` layer; a configurable base (it is
10000); learned or scaled frequencies; rotating with an offset (needed by the KV cache,
which is the next task and will add it); cross-attention.

## 3. Non-functional requirements

- **Compatibility.** Every existing call works unchanged; the new arguments are last and
  default to `False`. Weight files of existing models load. Version stays 2.0.0.
- **Numerical correctness.** The rotated attention equals the test's own numpy formula;
  gradients agree with finite differences, `manual` with `auto`, torch with numpy.
- **Relative positions.** With `rotary = True` the attention scores depend on positions
  only through their difference (section 4, property P).
- **Run time of the example.** With `--positional rotary` and otherwise default options,
  on numpy with 4 threads, the example finishes in under 25 minutes on the development
  machine (V-01).
- **Import and write rules.** As for every library file (CLAUDE.md).

## 4. Public interface

### The rotation (`ztlearn/dl/layers/attention/functions.py`)

For a head of size `d` (even) and a position `t` (0 for the first position of the
sequence), the features are taken in pairs `(2i, 2i + 1)`, `i = 0 .. d/2 - 1`, and pair `i`
is rotated by the angle `t * w_i`, with `w_i = 10000 ^ (-2i / d)`:

```text
x'[t, 2i]     = x[t, 2i] * cos(t * w_i) - x[t, 2i + 1] * sin(t * w_i)
x'[t, 2i + 1] = x[t, 2i] * sin(t * w_i) + x[t, 2i + 1] * cos(t * w_i)
```

- The rotation is applied to the query and the key of each head, after the heads are split
  (`(N, h, T, d)`), and before the scores `Q' K'^T / sqrt(d)`. The value is not rotated.
  The mask, the softmax, the output projection and `attention_weights` are as before.
- The cosine and sine tables are computed in float64 for the sequence length at hand, cast
  to the dtype of the input and kept out of the gradient (`B.detach`). Any sequence length
  from 1 works.
- Backward: the rotation is linear and orthogonal, so the gradient of `x` is the gradient
  of `x'` rotated by the opposite angle:

  ```text
  dx[t, 2i]     =  dx'[t, 2i] * cos(t * w_i) + dx'[t, 2i + 1] * sin(t * w_i)
  dx[t, 2i + 1] = -dx'[t, 2i] * sin(t * w_i) + dx'[t, 2i + 1] * cos(t * w_i)
  ```

- Property P (what RoPE is for): the score between a query at position `i` and a key at
  position `j` is a function of the two unrotated vectors and of `i - j` only. Shifting a
  whole sequence by any number of positions leaves the scores unchanged.
- The functions that compute the tables and apply the rotation and its inverse live in
  `functions.py` next to `attend`; their names are the implementer's choice and they are
  not exported from `ztlearn.dl.layers`.

### MultiHeadAttention (`ztlearn/dl/layers/attention/multihead.py`)

```text
MultiHeadAttention(num_heads, causal = False, rotary = False)
```

- `rotary` must be a bool. Attribute `rotary`.
- With `rotary = True` the head size `D / num_heads` must be even (checked when the layer
  is built).
- Sublayers, parameter names and shapes are the same for both values of `rotary`.

### TransformerBlock (`ztlearn/dl/layers/transformer/block.py`)

```text
TransformerBlock(num_heads, units = None, activation = 'gelu', dropout = 0.0, causal = False,
                 normalization = 'layer', feed_forward = None, rotary = False)
```

- `rotary` must be a bool; attribute `rotary`; the `attention` sublayer is
  `MultiHeadAttention(num_heads, causal = causal, rotary = rotary)`.

### GPT (`ztlearn/dl/models/gpt.py`)

- `positional` is `'learned'`, `'sinusoidal'` or `'rotary'`. The signature does not change.
- `positional = 'rotary'`: the second `add` (the positional layer) is left out; every block
  is built with `rotary = True`. The layers are then `Embedding`, optionally `Dropout`, the
  blocks, the final norm and the output layer. There is no `positionalembedding_1/weights`
  parameter, so the model has `max_length * embedding_dim` fewer parameters than with
  `'learned'`.
- `embedding_dim / num_heads` must be even with `'rotary'` (`ValueError` at construction,
  before any layer is added).
- `max_length` keeps its meaning: the `Embedding` input length and the context window of
  `generate`.
- Works together with `num_experts`, `expert_top_k` and `tie_weights`.

### The example (`examples/text/shakespeare/shakespeare_gpt.py`)

| Option | Default | Meaning |
|---|---|---|
| `--positional` | `learned` | `learned`, `sinusoidal` or `rotary` (argparse `choices`) |

It maps to `positional = args.positional`. Output formats are unchanged.

## 5. Inputs, outputs and state changes

| Input | Expected output |
|---|---|
| `MultiHeadAttention(2)` on `(N, T, 8)` | exactly as at `ae180a0` |
| `MultiHeadAttention(2, rotary = True)` on `(N, T, 8)` | output `(N, T, 8)` equal to the test's numpy formula; same parameter names as without |
| a sequence and the same sequence placed later inside a longer one, non-causal layer with the other positions masked out by the test's construction (or scores read directly) | equal scores (property P) |
| `GPT(10, 8, 16, 2, 4)` and `GPT(..., positional = 'sinusoidal')` | exactly as at `ae180a0` |
| `GPT(10, 8, 16, 2, 4, positional = 'rotary')` | layers: `Embedding`, 2 blocks, norm, `Dense`; each block's attention has `rotary` `True`; logits `(N, T, 10)` |
| the example with `--positional rotary` and small options | exit 0; the usual lines; `parameters=` equals the count of the same `GPT` built by hand |
| the example without the option | the same lines as before this task |

State: none.

## 6. Architectural constraints

- Files that may change: `ztlearn/dl/layers/attention/functions.py` (new functions; the
  existing ones unchanged), `ztlearn/dl/layers/attention/multihead.py`,
  `ztlearn/dl/layers/transformer/block.py` (the argument, its check, the attribute, the
  line that builds `attention`, the docstring), `ztlearn/dl/models/gpt.py` (the `positional`
  check, the even-head-size check, the line that adds the positional layer, the block
  lines, the docstring), `examples/text/shakespeare/shakespeare_gpt.py` (the option, the
  `GPT` call, comments), `.rst` files under `docs/source/`, `CLAUDE.md`,
  `tests/unit/NUMPY_ONLY.md`, new unit, integration and regression tests, and the locked
  test files of section 7. Any other file only with a reason in the implementation report.
- No file under `ztlearn/backend/`, `ztlearn/autodiff/` or `ztlearn/differentiation/`
  changes. `attention.py` (the single-head layer), `positional.py`, `generate` and
  `models/decisions.py` do not change. No layer class is added.
- The rotation is written against the backend with no in-place write.
- The example keeps the rules of FEAT-008.
- No test file under `tests/unit/` contains the text `skip` or `xfail`. No existing test
  file changes except those of section 7.
- Code style of `CLAUDE.md`.

## 7. Changes to locked tests of earlier tasks

These need the human's approval at Gate A and a re-lock of each suite named.

| Suite | File | Change | Why |
|---|---|---|---|
| FEAT-005 | `tests/acceptance/FEAT-005/test_attn_structure.py`, the test of the constructor parameters (AC-04) | For `MultiHeadAttention` the test compares the first two names (`num_heads`, `causal`) and their defaults, so arguments added after `causal` are tolerated; the docstring says so. The check for `Attention` is unchanged. | The test pins the exact argument list; FR-01 adds an argument. |
| FEAT-006 | `tests/acceptance/FEAT-006/test_structure.py`, `test_ac01_constructor_signatures_and_defaults` | For `TransformerBlock` the test compares the first seven names and defaults with the present list (two inserted lines cut the list read from the class to seven before the existing comparison), so later arguments are tolerated; the docstring says so. The other three classes are unchanged. | The test pins the exact argument list; FR-03 adds an argument. |

FEAT-009 `test_changed_tests.py` pins the wording of that FEAT-006 test (at most two old
lines altered, the expected list ends with `('feed_forward', None)`, the comparison line
present). The draft of this spec planned to amend it. With the form above every one of its
checks still holds, so FEAT-009 is not changed and not re-locked.

Before Gate A the acceptance-test author searches every acceptance suite (REFAC-004 to
REFAC-010, FEAT-001 to FEAT-011) and the unit, integration, regression and verification
tests for anything else that reacts to: changed `functions.py`, `multihead.py`, `block.py`
or `gpt.py` (digests, line pins, scans, sabotage tests); one more argument on
`MultiHeadAttention` and `TransformerBlock`; `'rotary'` as a valid `positional`; one more
option in the example; and any digest that pins the files above. Each is reported; any
further change to a locked file is added to this table for approval. If a locked check
rejects a plain change, the check is reported for amendment, not worked around.

## 8. Edge cases and failure paths

- Sequence length 1 (angle 0: the rotation is the identity); lengths up to and beyond the
  build length; head size 2; one head; `causal` true and false; float32 and float64.
- With `rotary = True` the output of a non-causal layer is no longer the same when the
  input positions are permuted (without rotation it is permuted the same way); with the
  rotation the layer can tell positions apart.
- `TransformerBlock(rotary = True)` with dropout, both normalizations and a
  `feed_forward` layer (`MixtureOfExperts`).
- `GPT(positional = 'rotary')` with `dropout > 0`, `normalization = 'rms'`, experts,
  `tie_weights`, `num_layers = 1`; `generate` (greedy, sampling, a prompt longer than
  `max_length`); causality; freezing; save and load, with files of another `positional`
  refused where the parameter names differ (`'learned'`) and loading where they are the
  same (`'sinusoidal'` and `'rotary'` have the same parameters: such a file loads, as any
  file with matching names and shapes does).
- Errors: section 9.

## 9. Error handling requirements

`ValueError`:

- `MultiHeadAttention(..., rotary = x)` and `TransformerBlock(..., rotary = x)` when `x` is
  not a bool (at construction; the message names `rotary`);
- building a `MultiHeadAttention` with `rotary = True` whose head size is odd (the message
  gives the head size);
- `GPT(..., positional = x)` when `x` is not one of the three names (the message names
  `positional` and the three values);
- `GPT(..., positional = 'rotary')` when `embedding_dim / num_heads` is odd, before any
  layer is added (the message names the head size).

The example: argparse's own error for a value outside the choices.

## 10. Acceptance criteria

Tests are in `tests/acceptance/FEAT-012/`. "Both backends" means numpy and torch; "both
modes" means `manual` and `auto`.

| ID | Criterion | Level | Test type |
|---|---|---|---|
| AC-01 | Signatures: `rotary` is the argument after `causal` of `MultiHeadAttention` and after `feed_forward` of `TransformerBlock`, default `False`; the attributes hold the value; the block's `attention` sublayer has the block's `rotary`; sublayers, parameter names and shapes are the same for both values. | MANDATORY | acceptance |
| AC-02 | Forward: for `rotary = True` the output and `attention_weights` equal the test's own numpy computation of section 4 (float64, `1e-10`), for several head counts and sizes, causal and not, lengths 1 to beyond the build length, on both backends; float32 input gives float32 output. | MANDATORY | acceptance |
| AC-03 | Property P: the attention weights of a layer with `rotary = True` for a sequence are unchanged when the test evaluates the same vectors at positions shifted by a constant (computed with the test's formula and compared with the layer through a construction the test documents); and permuting the input positions of a non-causal layer changes the output other than by the same permutation, while with `rotary = False` it does not. | MANDATORY | acceptance |
| AC-04 | Gradients: for `MultiHeadAttention(rotary = True)` and `TransformerBlock(rotary = True)`, the `manual` input gradient and parameter gradients agree with `auto` within `1e-8` on each backend, torch with numpy within `1e-8`, and with central finite differences (relative error below `1e-5`), float64. | MANDATORY | acceptance |
| AC-05 | Unchanged: with `rotary = False`, from formula-set weights, the outputs and gradients of `MultiHeadAttention` and `TransformerBlock`, and the logits, loss, gradients and parameter names of `GPT` with `'learned'` and `'sinusoidal'`, equal values stored from `ae180a0` (numpy, float64) within `1e-12`; weight files written at `ae180a0` load and give the stored logits. | MANDATORY | acceptance |
| AC-06 | `GPT` structure: with `positional = 'rotary'` the layer classes are those of section 4 (no positional layer), every block's attention has `rotary` `True`, the parameter names are those of the `'sinusoidal'` model with the layer numbering section 4 implies, the parameter count is as stated; `summary` runs; with the other two values no attention layer has `rotary` `True`. | MANDATORY | acceptance |
| AC-07 | Equivalence and modes: a rotary `GPT` and a `Sequential` assembled by the test from the same layers give the same logits and gradients within `1e-10`, for both normalizations, with experts and with `tie_weights`, on both backends; `manual` and `auto` agree within `1e-8` and torch with numpy within `1e-8`. | MANDATORY | acceptance |
| AC-08 | Training and generation: a small rotary `GPT` trained on a fixed toy sequence whose answer depends on position lowers its loss by a stated factor in a stated number of epochs on both backends and in both modes; greedy `generate` continues the sequence; sampling returns tokens in range, also for a long prompt; the logits at a position do not change when later tokens change. | MANDATORY | acceptance |
| AC-09 | Errors: every case of section 9 raises `ValueError` with the stated content; a `GPT` whose construction failed leaves the next model with the same `layer_prefix` named normally. | MANDATORY | acceptance |
| AC-10 | Persistence: a rotary `GPT` saved (with and without optimizer state) and loaded into a fresh rotary model gives the same logits and continues training identically; a file written on one backend loads on the other; a file of a `'learned'` model is refused by a rotary model and the other way round, with the target unchanged. | MANDATORY | acceptance |
| AC-11 | The example: with small options and `--positional rotary` it exits 0 on both backends and in both modes and prints the three kinds of line; `parameters=` equals the count the test computes; the first epoch line equals the test's own in-process run (tolerances of FEAT-008 AC-05); `--positional sinusoidal` works the same way; a run without the option prints the lines of the test's own `'learned'` run; a value outside the choices exits non-zero before training; the static rules of FEAT-008 still hold. No stored printed text is compared. | MANDATORY | acceptance |
| AC-12 | Static and docs: `functions.py`, `multihead.py`, `block.py` and `gpt.py` pass the static rules; the existing functions of `functions.py` are unchanged (stored source digests per function); `.rst` files under `docs/source/` name `rotary` and `--positional`; the `MultiHeadAttention` docstring gives the rotation and cites the RoPE paper; both backend `__all__` lists are unchanged; no new name is exported from `ztlearn.dl.layers`. | MANDATORY | acceptance |
| AC-13 | Changed locked tests: each file of section 7 differs from `ae180a0` only inside the named tests (FEAT-009 `test_changed_tests.py` is unchanged or changed only inside its tests that read the FEAT-006 test); the sets of test functions are unchanged; the named tests pass. | MANDATORY | acceptance |
| AC-14 | Suites (`slow`): `tests/unit` and `tests/regression` pass in the four configurations; `tests/integration` and `tests/test_conv_pool.py` pass; `tests/acceptance/FEAT-011` passes in the default configuration (it runs the earlier suites). | MANDATORY | acceptance |
| V-01 | The rotary run: the orchestrator runs the example with `--positional rotary` and otherwise default options on numpy with 4 threads, and the verifier repeats it. Both record the wall time, the load average, the run line, the epoch lines and the generated text. Pass: under 25 minutes; the last `valid loss/token` is below the first, below the unigram loss per token (3.3186) and below 2.0. The comparison with the learned-position run (1.7535 after 5 epochs, FEAT-008) is reported, with no pass condition on it. | MANDATORY | orchestrator run, repeated by the verifier |
| V-02 | Changes are confined to the files of section 6 and to the places it lists; `attend`, `attend_backward`, `masked_softmax`, `causal_mask` are untouched; no existing test file changed except those of section 7. | MANDATORY | verifier reading |

## 11. Testing strategy

- **Acceptance**: the rotated attention is compared with a numpy computation written from
  section 4 by the test; property P is tested directly; stored values protect the
  unrotated layers and the existing models; the example runs as a subprocess.
- **Unit** (implementer): the rotation functions and the layers on numpy. **Integration**
  (implementer): torch.
- **Regression**: all earlier suites (AC-14).
- **Manual, with recorded output**: V-01. **Reading**: V-02.
- No criterion is `formal`: the rotation is floating-point arithmetic, not a decision over
  integers and flags. No criterion is `eval`.

## 12. Security and privacy

No file, network or user data is touched beyond what the example already reads.

## 13. Risk assessment *(high risk only)*

Not high risk.

## 14. Rollback / recovery plan *(high risk only)*

Not high risk. One commit on its own branch.

## 15. Assumptions and open questions

Decisions put to the human with a recommendation and accepted on 2026-12-17 ("yes"):

- D1: the rotation is a `rotary = False` flag on `MultiHeadAttention`, passed through
  `TransformerBlock`; the single-head `Attention` layer does not get it.
- D2: `GPT` gets a third `positional` value, `'rotary'`, and no new argument; with it no
  positional layer is added.
- D3: the example gets `--positional {learned,sinusoidal,rotary}`, default `learned`.
- D4: the base is fixed at 10000 and the head size must be even with `rotary = True`.
- D5: the locked-test changes of section 7. Accepted with re-locks of FEAT-005, FEAT-006 and
  FEAT-009; the change as written needs only FEAT-005 and FEAT-006 (section 7).

Other assumptions:

- Positions count from 0 at the first position of the sequence given to the layer. The KV
  cache (next task) will need rotation from an offset and will add it.
- The V-01 bounds are those of the learned-position run. A trial of 2026-12-17 with a
  throw-away reference (scratch copy of `ae180a0`, numpy, 4 threads, load average 0.7 at
  the start, the test author working at the same time, no evidence log) ran the example
  with `--positional rotary` in 170 s: 108,094 parameters (4,096 fewer than with learned
  positions), validation loss per token 1.9819, 1.8011, 1.7228, 1.6975, 1.6980 (perplexity
  5.46). The learned-position run ended at 1.7535, so rotary positions are better here;
  V-01 puts no condition on that comparison.

- Result of the search of section 7 (2026-12-17): beyond the two files of section 7 no
  locked or existing test file needs a change. No suite pins `functions.py`,
  `multihead.py`, `block.py` or `gpt.py` by digest; no suite uses `'rotary'` as an invalid
  `positional`; FEAT-008, FEAT-010 and FEAT-011 tolerate a further example option; the
  guard files of REFAC-004 and REFAC-006 need no row (no new class).
- Constraints found by the search (the implementation must respect them): the whole-tree
  static scans of REFAC-004 and REFAC-005 and the scans of FEAT-007 to FEAT-011 over
  `gpt.py` and `block.py`; the docstrings of `MultiHeadAttention`, `TransformerBlock` and
  `GPT` keep a references section with a URL; `gpt.py` must not contain `pytest`,
  `FEAT-0`, `acceptance` or `hello` (`tests/verification/FEAT-007/test_gaps.py`).
- Interpretations made by the acceptance tests (recorded before Gate A):
  - AC-02: head sizes 2, 4, 6, 8; lengths 1, 2, 5, 6, 9 with build length 6; float64 at
    `1e-10`; float32 output compared with the float64 formula at `1e-4`.
  - AC-03 (property P): for `x` of `T` vectors and a longer input made of `s` other vectors
    followed by `x`, the layer's weights on the last `T` rows and columns, each row divided
    by its own sum, equal the weights of `x` alone within `1e-10` (shifts 1, 3, 7, causal
    and not, both backends); the test's formula is also checked for offsets up to 20, and a
    control rotating the query only breaks the property. Permutation: without rotation the
    output is permuted with the input (`1e-10`); with rotation it differs by more than
    `1e-3`.
  - AC-04: "relative error" is the largest absolute difference over the largest entry;
    finite differences on features 4, two heads of size 2, length 3, step `1e-6`.
  - AC-08: the task is "predict the previous token" over random rows (vocabulary 6, length
    8, `y[0] = x[0]`); one block, 2 heads, dimension 16, units 32, Adam 0.01, 60 epochs,
    batch 32, 256 rows, float64. Bounds: last-epoch loss at most 0.2 times the first,
    held-out accuracy at least 0.9, greedy generation at least 0.9 right; a control model
    with no positional information stays below 0.75 accuracy.
  - AC-09: the head size must appear in the message as a whole number.
  - AC-11: an odd head size with `--positional rotary` ends the example with a non-zero
    exit, the head size on standard error and no traceback.
  - AC-12: `functions.py` gains at least two top-level functions, which use `B.detach` and
    the base 10000, and `multihead.py` imports and calls a new name from it; the
    `MultiHeadAttention` docstring names `rotary`, 10000, cos and sin, the pairs, that the
    value is not rotated, and cites Su et al., 2021 with an arXiv URL.
- Not specified and not tested: the names of the new functions; which message comes first
  when two arguments are bad.
- Check before Gate A (orchestrator, no evidence log, not part of the delivery): the suite
  and the two changed locked files were run against a throw-away reference implementation
  in a scratch copy of `ae180a0`, deleted afterwards and not shown to the implementer.
  First run: twelve tests failed with a `KeyError` in a test helper (parameters of an
  attention layer inside a block were keyed with the wrong prefix); the author corrected
  the helper. After that: FEAT-012 quick set `462 passed, 6 deselected`. With the first
  version of the suite the quick sets of the eighteen earlier suites passed (FEAT-005
  `592`, FEAT-006 `705`, FEAT-009 `402 passed`), as did the unit, integration and
  regression tests with `tests/test_conv_pool.py` (`820 passed`) and the verifiers' tests
  of FEAT-007 to FEAT-011 (`102`, `53`, `110`, `40`, `55 passed`). The six slow AC-14 tests
  were not executed. On the real tree (feature missing) the quick set printed `390 failed,
  72 passed, 6 deselected` (`.work/FEAT-012/evidence/20261217T085034Z-run-acceptance.log`).

## 16. Approvals

| Gate | By | Date | Notes |
|---|---|---|---|
| A: spec + acceptance tests locked | | | via `scripts/lock-acceptance.sh` for FEAT-005, FEAT-006 and FEAT-012 |
| B: human acceptance (if required) | | | Not required (medium risk) |

## 17. Traceability (filled during delivery)

| Req | AC | Implementation files | Tests | Evidence log | Verdict |
|---|---|---|---|---|---|
| FR-01 | AC-01, AC-02, AC-03 | | | | |
| FR-02 | AC-04 | | | | |
| FR-03 | AC-01, AC-04 | | | | |
| FR-04 | AC-06, AC-07, AC-08, AC-09, AC-10 | | | | |
| FR-05 | AC-05 | | | | |
| FR-06 | AC-11, V-01 | | | | |
| FR-07 | AC-12 | | | | |
| FR-08 | AC-05, AC-12 to AC-14, V-02 | | | | |
