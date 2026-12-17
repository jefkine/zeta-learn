# FEAT-010: GPT with mixture-of-experts blocks

| Field | Value |
|---|---|
| Task ID | FEAT-010 |
| Risk class | medium |
| Created | 2026-12-16 |
| Status | DRAFT |
| Source | Human request of 2026-12-13 (LLM building blocks as layers), step 6 of the plan, second task. |
| Builds on | commit `f30bf15` (branch `feat-009-mixture-of-experts`) |

## 1. Problem statement

FEAT-009 added `MixtureOfExperts` and the `feed_forward` argument of `TransformerBlock`.
The `GPT` model still builds its blocks with the plain feed-forward network, so a language
model with mixture-of-experts blocks has to be assembled layer by layer, and the Shakespeare
example cannot train one.

This task lets `GPT` build its blocks with `MixtureOfExperts`, and gives the example two
options for it.

## 2. Functional requirements

| ID | Requirement |
|---|---|
| FR-01 | `GPT` takes two new last arguments, `num_experts = None` and `expert_top_k = None`. With `num_experts = E` every block is built with `feed_forward = MixtureOfExperts(E, top_k = expert_top_k, units = units, activation = activation)`. |
| FR-02 | With `num_experts = None` the model is exactly as before: same layers, parameter names, outputs, gradients and weight files. |
| FR-03 | The model keeps the two values as attributes `num_experts` and `expert_top_k`. |
| FR-04 | Everything else about `GPT` (`compile`, `fit`, `generate`, `save_weights`, `load_weights`, both modes, both backends) works with MoE blocks. |
| FR-05 | `examples/text/shakespeare/shakespeare_gpt.py` takes `--experts` and `--expert-top-k` and passes them to `GPT`. Without them its output is unchanged. |
| FR-06 | Docs describe the two arguments and the two options. |
| FR-07 | Nothing else changes. No layer and no backend function changes. |

Out of scope: a load-balancing loss; an accessor for the gate weights on the model (they
are on each block's `feed_forward` sublayer as `gate_weights`); different expert settings
per block; printing expert usage in the example; weight tying, the KV cache, RoPE and
cross-attention (later tasks of step 6).

## 3. Non-functional requirements

- **Compatibility.** Every existing call of `GPT` works unchanged; the new arguments are
  last and have defaults. Weight files of existing models load. Version stays 2.0.0.
- **Numerical correctness.** A `GPT` with `num_experts` equals, from the same weights, a
  `Sequential` assembled by hand from the same layers; `manual` and `auto` mode and the two
  backends agree.
- **Run time of the example with MoE.** With `--experts 4 --expert-top-k 2` and otherwise
  default options, on numpy with 4 threads, the example finishes in under 25 minutes on the
  development machine (V-01).
- **Import and write rules.** As for every library file (CLAUDE.md).

## 4. Public interface

### GPT (`ztlearn/dl/models/gpt.py`)

```text
GPT(vocab_size, max_length, embedding_dim, num_layers, num_heads, units = None,
    activation = 'gelu', dropout = 0.0, normalization = 'layer', positional = 'learned',
    init_method = 'glorot_uniform', model_name = 'ztlearn_gpt', layer_prefix = '',
    num_experts = None, expert_top_k = None)

    num_experts    None (plain feed-forward blocks, as before) or an integer of at least 1
    expert_top_k   None (every expert contributes) or an integer with
                   1 <= expert_top_k <= num_experts; only with num_experts
```

- `num_experts = None`: step 4 of the constructor is unchanged:
  `TransformerBlock(num_heads, units, activation, dropout, causal = True, normalization = normalization)`.
- `num_experts = E`: step 4 adds, `num_layers` times,

  ```python
  TransformerBlock(num_heads, dropout = dropout, causal = True, normalization = normalization,
                   feed_forward = MixtureOfExperts(E, top_k = expert_top_k, units = units, activation = activation))
  ```

  with a new `MixtureOfExperts` instance for each block. `units` and `activation` then
  configure the experts. The other layers of the model are the same as without experts.
- Parameter names with experts follow from the layers, for example
  `<block>/feed_forward/gate/weights` and `<block>/feed_forward/expert_0/hidden/weights`.
- Attributes: `model.num_experts` (`None` or an int) and `model.expert_top_k` (`None` or an
  int).
- The argument is named `expert_top_k`, not `top_k`, because `generate` already has a
  `top_k` argument that means something else (sampling among the most likely tokens).

### The example (`examples/text/shakespeare/shakespeare_gpt.py`)

| Option | Default | Meaning |
|---|---|---|
| `--experts` | `0` | number of experts in each block (`0`: plain feed-forward blocks, as before) |
| `--expert-top-k` | `0` | experts kept per position (`0`: all); needs `--experts` above 0 |

- They map to `num_experts = None if experts == 0 else experts` and
  `expert_top_k = None if expert_top_k == 0 else expert_top_k`.
- The three kinds of output line and their format are unchanged (FEAT-008 section 4);
  `parameters=` in the run line counts the experts' weights.
- Bad values end the run before training with a one-line message and a non-zero exit, as
  for the other options: a negative value of either option; `--expert-top-k` above
  `--experts`; `--expert-top-k` above 0 with `--experts 0`.

## 5. Inputs, outputs and state changes

| Input | Expected output |
|---|---|
| `GPT(10, 8, 16, 2, 4)` | exactly as at `f30bf15` |
| `GPT(10, 8, 16, 2, 4, num_experts = 4)` | 6 layers of the same classes; each block's `feed_forward` sublayer is a `MixtureOfExperts` with 4 experts and `top_k` `None`; logits `(N, T, 10)` |
| `GPT(10, 8, 16, 2, 4, num_experts = 4, expert_top_k = 2)` | as above with `top_k = 2`; after a forward pass each block's `feed_forward.gate_weights` has exactly 2 non-zero entries per position |
| `GPT(10, 8, 16, 2, 4, units = 8, activation = 'relu', num_experts = 3)` | every expert is `FeedForward(8, 'relu')` |
| `GPT(..., num_experts = 1)` | works; one expert per block |
| the example with `--experts 4 --expert-top-k 2` and small options | exit 0; run line, epoch lines and generated block in the usual format; `parameters=` equals the parameter count of the same `GPT` built by hand |
| the example without the two options | the same lines as before this task for the same options and seed |

State: none beyond what the layers keep.

## 6. Architectural constraints

- Files that may change: `ztlearn/dl/models/gpt.py` (the signature, the argument checks,
  the import of `MixtureOfExperts`, the loop that adds the blocks, the two attributes, the
  docstring), `examples/text/shakespeare/shakespeare_gpt.py` (the two options, their
  checks, the `GPT` call, comments), `.rst` files under `docs/source/`, `CLAUDE.md`,
  `tests/unit/NUMPY_ONLY.md`, new unit, integration and regression tests, and the locked
  test file of section 7. Any other file only with a reason in the implementation report.
- No file under `ztlearn/dl/layers/`, `ztlearn/backend/`, `ztlearn/autodiff/` or
  `ztlearn/differentiation/` changes. `generate` and `models/decisions.py` do not change.
- `gpt.py` still defines exactly one class, calls neither `add_parameter` nor
  `build_sublayer`, and defines no layer.
- The example keeps the rules of FEAT-008 (imports only `ztlearn` and the standard
  library, writes nothing, sets neither backend nor mode, order of steps unchanged).
- No test file under `tests/unit/` contains the text `skip` or `xfail`. No existing test
  file changes except that of section 7.
- Code style of `CLAUDE.md`.

## 7. Changes to locked tests of earlier tasks

This needs the human's approval at Gate A and a re-lock of FEAT-007.

| Suite | File | Change | Why |
|---|---|---|---|
| FEAT-007 | `tests/acceptance/FEAT-007/test_structure.py`, `test_ac01_the_constructor_signature_and_defaults_are_those_of_section_4` | The expected argument list gains `'num_experts', 'expert_top_k'` at the end and the expected defaults gain `'num_experts': None, 'expert_top_k': None`; the docstring names the two arguments and FEAT-010. No other assertion changes. | The test pins the exact argument list of `GPT`; FR-01 adds two arguments with defaults that keep every existing call working. |

Before Gate A the acceptance-test author searches every acceptance suite (REFAC-004 to
REFAC-010, FEAT-001 to FEAT-009) and the unit, integration, regression and verification
tests for anything else that reacts to: a changed `gpt.py` (digests, line pins, scans); two
more arguments on `GPT`; two more options and changed lines in the example; and for any
digest that pins the file above. Each is reported; any further change to a locked file is
added to this table for approval.

## 8. Edge cases and failure paths

- `num_experts = 1`; `expert_top_k = 1`; `expert_top_k = num_experts`; `dropout > 0`;
  `normalization = 'rms'`; `positional = 'sinusoidal'`; `num_layers = 1`; two models with
  different `layer_prefix` in one process.
- `generate` (greedy, sampling, a prompt longer than `max_length`) with MoE blocks;
  causality: the logits at a position do not depend on later tokens.
- A weight file from a model without experts does not load into a model with experts, and
  the other way round (the existing `load_weights` error; nothing is changed by the failed
  load).
- Freezing the model (`trainable = False`) covers the gates and the experts.
- Errors: section 9.

## 9. Error handling requirements

`ValueError` with a message naming the argument, at construction and before any layer is
added:

- `num_experts` not `None` or an integer of at least 1 (a bool is not accepted);
- `expert_top_k` not `None` or an integer of at least 1 (a bool is not accepted), or larger
  than `num_experts`;
- `expert_top_k` given while `num_experts` is `None`.

The example: section 4.

## 10. Acceptance criteria

Tests are in `tests/acceptance/FEAT-010/`. "Both backends" means numpy and torch; "both
modes" means `manual` and `auto`.

| ID | Criterion | Level | Test type |
|---|---|---|---|
| AC-01 | Signature and attributes: `inspect.signature(GPT)` is that of section 4 (the two new arguments last, defaults `None`); `num_experts` and `expert_top_k` attributes hold the values given. | MANDATORY | acceptance |
| AC-02 | Structure with experts: the layer classes of the model are the same as without experts; each block's `feed_forward` sublayer is a `MixtureOfExperts` with the given `num_experts`, `top_k`, `units` and `activation`; blocks do not share an instance; parameter names and shapes are those the layers give; `summary` runs. | MANDATORY | acceptance |
| AC-03 | Default unchanged: for `num_experts = None`, from weights set by a fixed formula, the logits, the loss and every parameter gradient equal values stored from commit `f30bf15` (numpy, float64) within `1e-12`; the parameter names equal the stored names; a weight file written at `f30bf15` (stored in the suite) loads and gives the stored logits. | MANDATORY | acceptance |
| AC-04 | Equivalence: a `GPT` with experts and a `Sequential` assembled by the test from the layers of section 4, given the same weights, give the same logits and the same parameter gradients within `1e-10` (float64), for `expert_top_k` `None` and 2, both normalizations and both positional layers, on both backends. | MANDATORY | acceptance |
| AC-05 | Modes and backends: for a `GPT` with experts, parameter gradients in `manual` and `auto` mode agree within `1e-8` on numpy and on torch, and torch agrees with numpy within `1e-8` (float64); gradients of a few chosen parameters agree with central finite differences (relative error below `1e-5`) at a point without a tie in a kept set. | MANDATORY | acceptance |
| AC-06 | Training and generation: a small `GPT` with experts trained on a fixed toy sequence lowers its loss by a stated factor in a stated number of epochs, on both backends and in both modes; greedy `generate` then continues the learned sequence; `generate` with sampling returns tokens in range with the right shape, also for a prompt longer than `max_length`; the logits at a position do not change when later tokens change; with `expert_top_k = k` every block's `gate_weights` has exactly `k` non-zero entries per position. | MANDATORY | acceptance |
| AC-07 | Errors: every case of section 9 raises `ValueError` naming the argument, and no layer has been added to a model whose construction failed that way (checked by the order of checks: the error comes for bad expert arguments even when the other arguments are valid, and the same message comes whatever `num_layers` is). | MANDATORY | acceptance |
| AC-08 | Persistence: a `GPT` with experts saved with `save_weights` (with and without optimizer state) and loaded into a fresh model of the same configuration gives the same logits and continues training identically; a file written on one backend loads on the other; a file from a model without experts does not load into one with experts and the other way round, with an error and the target unchanged. | MANDATORY | acceptance |
| AC-09 | The example: with small options and `--experts 3 --expert-top-k 2` it exits 0 on both backends and in both modes and prints the three kinds of line in the FEAT-008 format; `parameters=` equals the count the test computes from a `GPT` with the same arguments; the first epoch line equals what the test obtains by running the same steps itself with `num_experts` and `expert_top_k` (tolerances of FEAT-008 AC-05); without the two options the first epoch line equals the test's own run without experts; each bad value of section 4 gives a non-zero exit, one non-blank line on standard error, no traceback and no epoch line; the static rules of FEAT-008 AC-09 still hold for the file. | MANDATORY | acceptance |
| AC-10 | Static and docs: `gpt.py` passes the static rules (no numpy or torch import, no in-place write, no array-method call, no backend or mode question), defines exactly one class and no layer; `.rst` files under `docs/source/` name `num_experts`, `expert_top_k`, `--experts` and `--expert-top-k`; the `GPT` docstring describes the two arguments; both backend `__all__` lists are unchanged. | MANDATORY | acceptance |
| AC-11 | Changed locked test: `tests/acceptance/FEAT-007/test_structure.py` differs from `f30bf15` only inside the named test (stored per-line digests), the set of its test functions is unchanged, and the named test passes. | MANDATORY | acceptance |
| AC-12 | Suites (`slow`): `tests/unit` and `tests/regression` pass in the four configurations; `tests/integration` and `tests/test_conv_pool.py` pass; `tests/acceptance/FEAT-009` passes in the default configuration (it runs the earlier suites). | MANDATORY | acceptance |
| V-01 | The MoE run: the orchestrator runs the example with `--experts 4 --expert-top-k 2` and otherwise default options on numpy with 4 threads, and the verifier repeats it. Both record the wall time, the load average, the run line, the epoch lines and the generated text. Pass: under 25 minutes; the last `valid loss/token` is below the first, below the unigram loss per token of the training text (3.3186, FEAT-008) and below 2.0. The comparison with the run without experts (FEAT-008 V-01: 1.7535 after 5 epochs) is reported, with no pass condition on it. | MANDATORY | orchestrator run, repeated by the verifier |
| V-02 | Changes are confined to the files of section 6; in `gpt.py` only the places section 6 lists changed and `generate` is untouched; in the example only the places section 6 lists changed; no existing test file changed except that of section 7. | MANDATORY | verifier reading |

## 11. Testing strategy

- **Acceptance**: equivalence with a hand-assembled `Sequential` (AC-04) carries the
  numerical correctness, since the layers themselves were verified in FEAT-009; stored
  values protect the default model (AC-03); the example runs as a subprocess with small
  options (AC-09).
- **Unit** (implementer): the constructor on numpy. **Integration** (implementer): torch.
- **Regression**: all earlier suites (AC-12).
- **Manual, with recorded output**: V-01. **Reading**: V-02.
- No criterion is `formal`: the new arguments are validated and passed on; no decision is
  computed. The proved decisions of FEAT-007 (`decisions.py`) are untouched. No criterion is
  `eval`.

## 12. Security and privacy

No file, network or user data is touched beyond what the example already reads. Weight
files keep the existing `.npz` format without unpickling.

## 13. Risk assessment *(high risk only)*

Not high risk.

## 14. Rollback / recovery plan *(high risk only)*

Not high risk. One commit on its own branch.

## 15. Assumptions and open questions

- Assumption: the arguments are named `num_experts` and `expert_top_k` and are the last two
  of the constructor, so no positional call changes meaning.
- Assumption: `units` and `activation` configure the experts when `num_experts` is given;
  there are no separate expert sizes.
- Assumption: every block gets the same expert settings.
- Assumption: no accessor for gate weights on the model and no expert-usage printout in the
  example in this task.
- Assumption: the example's options use `0` for "off", like its `--top-k` and `--chars`.
- Assumption: the V-01 bounds come from a trial of 2026-12-16 with a hand-assembled
  `Sequential` (2 blocks, 4 experts, top 2, the example's default sizes, numpy, 4 threads,
  load average 1.7 at the start): 311,238 parameters, about 111 s for the first epoch and
  148 s for the second, validation loss per token 2.0018 then 1.7857. Five epochs are
  expected to take 10 to 13 minutes.
- Human decision of 2026-12-16 ("accepted, go with the recommendations"): the six points put
  to the human are accepted as recommended: the names `num_experts` and `expert_top_k`,
  placed last; `units` and `activation` configure the experts; the same expert settings in
  every block; no gate-weight accessor on the model and no usage printout in the example;
  `0` for "off" in the example's options; and the locked-test change of section 7. The
  assumptions above are decisions.
- Result of the search of section 7 (2026-12-16): beyond the file of section 7 no locked or
  existing test file needs a change. Only the FEAT-007 lock pins FEAT-007
  `test_structure.py`; no suite pins `gpt.py` or the example by digest.
- Constraints found by the search (the implementation must respect them): the locked scans
  of FEAT-007 over `gpt.py` (static rules; exactly one class; `context_start` and
  `top_k_count` called and not defined there); `tests/verification/FEAT-007/test_gaps.py`
  (not part of a standard suite) fails if `gpt.py` contains `pytest`, `FEAT-0`,
  `acceptance` or `hello`; FEAT-008's rules for the example (imports, no writes, no backend
  or mode choice, order of steps, the three output formats, one-line errors, `GPT`'s own
  message for bad sizes); the three other Shakespeare examples are pinned by digest.
- Interpretations made by the acceptance tests (recorded before Gate A):
  - AC-01: the first 13 arguments are those of FEAT-007 in order, then `num_experts` and
    `expert_top_k`; arguments a later task adds after them are tolerated. numpy integers
    count as integers.
  - AC-03: sizes vocab 5, length 4, dimension 4, 2 blocks, 2 heads, units 8; two
    configurations (layer norm with learned positions, rms with sinusoidal); weights from a
    closed formula on the parameter name; `num_experts = None, expert_top_k = None` given
    explicitly is also the default model.
  - AC-04: the two models have identical parameter name lists; also covered are both modes,
    dropout in training with the same seed, one expert, and `expert_top_k` 1 and `E`.
  - AC-05: finite differences at points where the gap between the k-th and the next gate
    score is at least `5e-3` at every position of every block, step `1e-6`.
  - AC-06: the task is cyclic counting over 10 symbols with `GPT(10, 8, 16, 1, 2, units =
    16, num_experts = 3, expert_top_k = 2)`, Adam 0.01, 8 epochs, batch 32, 128 samples,
    float64. Bound: last-epoch loss at most 0.25 times the first, held-out accuracy at
    least 0.9, at least 0.9 of 10 greedy tokens right. Freezing and the gate weights
    (section 8) are tested here.
  - AC-07: observed from outside only: the error names the argument when every other
    argument is valid, is the same for any `num_layers`, comes before the errors the blocks
    would raise, and the next model with the same `layer_prefix` is named normally. The
    order against the earlier `GPT` checks is not tested.
  - AC-08: the load error is `ValueError`. A file saved with one `expert_top_k` loading
    into a model with another (same `num_experts`, same parameters) is not tested.
  - AC-09: the example's error line for a bad expert option contains the word `expert`.
    "Without the two options the output is unchanged" is tested without stored text: a run
    without the options and a run with `--experts 0 --expert-top-k 0` print identical run
    line, epoch lines and generated block; the first epoch is reproduced in the test
    process; the run line equals the counts of a plain `GPT`. (A first version compared
    printed digits and sampled characters with text stored from a run on the development
    machine; it was replaced before Gate A because such a test can break on another machine
    or numpy version.)
  - AC-10: `gpt.py` calls `MixtureOfExperts` with the keywords `top_k`, `units`,
    `activation` inside a `feed_forward` argument; the example declares the two options
    with `add_argument` and passes `num_experts` and `expert_top_k` to its one `GPT` call.
- Not specified and not tested: which message comes first when an expert argument and
  another argument are both bad; the `--option=value` form of the two options.
- Check before Gate A (orchestrator, no evidence log, not part of the delivery): the suite
  and the changed FEAT-007 file were run against a throw-away reference implementation in a
  scratch copy of `f30bf15`, deleted afterwards and not shown to the implementer. FEAT-010
  quick set: `297 passed, 6 deselected`. The quick sets of the sixteen earlier suites
  passed (all sixteen before the rework of the AC-09 test; FEAT-007 and FEAT-008 again
  after it), as did the unit, regression and integration tests (`797 passed`) and the
  verifiers' tests of FEAT-007 to FEAT-009 (`265 passed`), the last two with the scratch
  copy on the import path. The six slow AC-12 tests were not executed.

## 16. Approvals

| Gate | By | Date | Notes |
|---|---|---|---|
| A: spec + acceptance tests locked | | | via `scripts/lock-acceptance.sh` for FEAT-007 and FEAT-010 |
| B: human acceptance (if required) | | | Not required (medium risk) |

## 17. Traceability (filled during delivery)

| Req | AC | Implementation files | Tests | Evidence log | Verdict |
|---|---|---|---|---|---|
| FR-01 | AC-01, AC-02, AC-04, AC-07 | | | | |
| FR-02 | AC-03 | | | | |
| FR-03 | AC-01 | | | | |
| FR-04 | AC-05, AC-06, AC-08 | | | | |
| FR-05 | AC-09, V-01 | | | | |
| FR-06 | AC-10 | | | | |
| FR-07 | AC-03, AC-10 to AC-12, V-02 | | | | |
