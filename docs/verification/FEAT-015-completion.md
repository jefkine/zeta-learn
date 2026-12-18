# Completion report: FEAT-015

Encoder-decoder `Transformer` model: the `EncoderDecoder` layer, the `Transformer` model
with `translate`, the helper `seq2seq_pairs` and the example
`examples/text/seq2seq/seq2seq_transformer.py`. Medium risk. Base commit `5182212`, branch
`feat-015-encoder-decoder`. Written by the orchestrator on 2026-12-18. Evidence logs are
under `.work/FEAT-015/evidence/`.

## Implementation summary

- `EncoderDecoder(source_vocab, target_vocab, source_length, embedding_dim, num_layers,
  num_heads, units = None, activation = 'gelu', dropout = 0.0, normalization = 'layer',
  positional = 'learned', input_shape = None)`
  (`ztlearn/dl/layers/transformer/encoder_decoder.py`): a composite on tokens `(N, S + t)`,
  the `S` source tokens followed by the decoder input, giving `(N, t, D)`. Sublayers
  `source_embedding`, `source_positions`, `encoder_1..n` (non-causal `TransformerBlock`),
  `encoder_norm`, `target_embedding`, `target_positions`, `decoder_1..n` (`DecoderBlock`).
  Methods `encode`, `decode`, `forward`; the hand-written `backward` adds the context
  gradients of all decoder blocks and sends the sum through the encoder. No own parameter,
  no cache interface.
- `Transformer` (`ztlearn/dl/models/transformer.py`, a `Sequential` subclass): the layer, a
  final normalisation and `Dense(target_vocab)`; logits out; `compile` defaults to
  `sparse_categorical_crossentropy`. `translate(source, start_token, max_new_tokens = None,
  temperature = 0.0, top_k = None)` checks its arguments first, encodes once and decodes
  one token per step.
- `ztlearn/dl/models/choice.py` (new, 30 lines): the token choice (`greedy_token`,
  `sample_token`), the same arithmetic as `GPT`, calling the proved `top_k_count`. `gpt.py`
  is unchanged and still has its own copy.
- `seq2seq_pairs(source, target, start_token)` in `ztlearn/utils/tokenizer.py`, exported
  from `ztlearn.utils` and in its `__all__`.
- The example: `--task {sort,reverse,add}` (default `sort`), 12 options, per-epoch
  `train loss/token | valid loss/token | valid exact match`, sample lines at the end.
- `Trainer`, `Sequential`, `GPT`, `decisions.py`, every existing layer file and the
  backend, autodiff and differentiation packages are unchanged. No backend function added.

## Changes made

| File | Change |
|---|---|
| `ztlearn/dl/layers/transformer/encoder_decoder.py` | new (223 lines) |
| `ztlearn/dl/models/transformer.py`, `ztlearn/dl/models/choice.py` | new (186 and 30 lines) |
| `ztlearn/utils/tokenizer.py` | `seq2seq_pairs` and its helper `check_token_matrix` (+48 lines) |
| `ztlearn/utils/__init__.py`, `ztlearn/dl/layers/__init__.py`, `layers/transformer/__init__.py`, `ztlearn/dl/models/__init__.py` | exports |
| `examples/text/seq2seq/seq2seq_transformer.py` | new |
| `docs/source/ztlearn.dl.layers.transformer.rst`, `ztlearn.dl.models.rst`, `ztlearn.utils.rst` | prose |
| `tests/unit/test_feat015_encoder_decoder.py` (24 tests), `tests/integration/test_feat015_encoder_decoder_torch.py` (4 tests) | new (implementer) |
| `tests/acceptance/FEAT-015/` | new, locked (559 tests, 6 slow) |
| `tests/verification/FEAT-015/` | verifier's tests (107) |

Locked files of earlier tasks changed with the human's approval (decisions D6 and D7, spec
section 7), each suite re-locked by the human on 2026-12-18:

| Suite | File | Change |
|---|---|---|
| REFAC-004 | `test_float_type.py` | 3 inserted lines: a float32 case for `EncoderDecoder` |
| REFAC-006 | `a6common.py` | 2 inserted lines: a case for `EncoderDecoder` |
| FEAT-008 | `test_perplexity.py` | the `__all__` test: earlier names must remain and `perplexity` be among the added ones; later names are tolerated |

## Verification

One cycle, by a fresh independent verifier given only the mechanical brief. Verdict:
**CONDITIONAL PASS** (`docs/verification/FEAT-015-verification.md`): every mandatory
criterion verified, two LOW findings. No remediation of code was needed.

| Suite | Executed | Passed | Failed | Skipped | Log |
|---|---|---|---|---|---|
| Acceptance FEAT-015 (incl. 6 slow) | 559 | 559 | 0 | 0 | `20261218T053437Z-verifier-acceptance.log` |
| Verifier's tests | 107 | 107 | 0 | 0 | `20261218T063407Z-verifier-verification.log` |
| Unit | 828 | 828 | 0 | 0 | `20261218T063240Z-verifier-unit.log` |
| Integration | 76 | 76 | 0 | 0 | `20261218T063246Z-verifier-integration.log` (1 warning) |
| Regression | 850 | 850 | 0 | 0 | `20261218T063252Z-verifier-regression.log` (4 warnings) |

The orchestrator checked each of these result lines in the logs. The verifier reports two
failures while it was writing its own tests (an epsilon in its reference model and a
tolerance floor), which it corrected in the tests; those runs have no evidence log; the
implementation was not changed.

The implementer's runs before it: unit `828 passed` (`20261218T043211Z-run-unit.log`),
integration `76 passed, 1 warning` (`20261218T043221Z-run-integration.log`), regression
`850 passed, 4 warnings` (`20261218T043230Z-run-regression.log`), full acceptance
`559 passed in 2613.85s` (`20261218T044429Z-run-acceptance.log`); the orchestrator checked
these four lines. The implementer also reports the quick sets of FEAT-015 and all
twenty-one earlier suites passed (existing skips in REFAC-005 and REFAC-008) and the
earlier verifiers' tests of FEAT-007 to FEAT-014 printed `102`, `53`, `110`, `40`, `55`,
`126`, `103`, `53 passed`; not re-checked line by line.

All 22 acceptance locks (REFAC-004 to REFAC-010, FEAT-001 to FEAT-015) printed `lock OK`
after verification (checked by the verifier and again by the orchestrator; console output,
not logged).

### Criteria

| Criterion | How | Verdict |
|---|---|---|
| AC-01 to AC-13 | tested (locked acceptance suite) | pass |
| V-01 | manually verified, twice (below) | pass |
| V-02 | verifier reading of the diff | pass |

No criterion is `formal` (nothing new is proved; `top_k_count`, proved in FEAT-007, is
reused unchanged) and none is `eval`.

### V-01 (manually verified)

`cd examples/text/seq2seq && OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MPLBACKEND=Agg ../../../.venv/bin/python seq2seq_transformer.py`

| Run | Wall time | Valid loss/token per epoch | Valid exact match per epoch |
|---|---|---|---|
| Orchestrator (`.work/FEAT-015/v01-orchestrator.txt`) | 32 s (load average 2.5 before) | 0.0155, 0.0036, 0.0015, 0.0009 | 0.9985, 1.0000, 1.0000, 1.0000 |
| Verifier (its report) | 30.4 s (load average 2.65 before) | 0.0155 ... 0.0009 | the same four values |

Run line: `seq2seq transformer: task=sort source_length=6 target_length=6 train=18000 valid=2000 parameters=236555`.
Conditions: within 5 minutes; last valid loss/token below the first; last exact match at
least 0.95. All met; the five sample lines equal their targets.

Beyond the locked tests the verifier checked: its own numpy rebuild of the whole model
from the weights against the logits (five configurations, both backends); the encoder
non-causal and the decoder causal; finite differences for every parameter in three more
configurations; the gradient entering `encoder_norm` equal to the sum of the decoder
blocks' context gradients; the four backend and mode configurations agreeing; `translate`
against its own decoding loop, greedy and sampled, with one draw per step and nothing run
or drawn before an argument error; training on `sort` and `reverse` with save and load;
the example's tasks, options and error exits; and `GPT`, `DecoderBlock`, the existing
tokenizer functions and the backend `__all__` bit-identical to the tree of `5182212`.

## Findings

| ID | Severity | Finding | Status |
|---|---|---|---|
| LOW-1 | LOW | The Sphinx build of the docs was not run (Sphinx is not installed in the venv); the `.rst` text was read. As in every earlier task. | accepted by the human, 2026-12-18 |
| LOW-2 | LOW | `CLAUDE.md` has no note on this feature: a hook refuses agents' edits of it. The implementer proposed the text. | closed 2026-12-18: on the human's instruction the orchestrator added the note to `CLAUDE.md` (not independently re-verified; the file is excluded from git) |
| INFO-1 | information | With other seeds the example's exact match dips mid-run and recovers (orchestrator's runs, for information: seed 2 `1.0000, 0.9980, 0.8845, 0.9995`; seed 3 `0.9995, 0.9135, 1.0000, 1.0000`; seed 4 `0.9900, 0.9340, 0.9800, 1.0000`). The default seed does not dip and no criterion covers other seeds. | accepted by the human, 2026-12-18 |
| O-1 | information (orchestrator) | The example trains with `fit` once per epoch, so `fit`'s START / FINISH / TIMER lines are printed between the epoch lines. Cosmetic. | accepted by the human, 2026-12-18 |
| O-2 | information (orchestrator) | Nobody ran a mutation check of the locked suite: a hook refused the test author's prototype file. The orchestrator's reference run (spec section 15) and the verifier's independent reference model stand in for it. | recorded |

## Not executed / not verified

- The earlier suites were not run standalone in full by the verifier (the slow FEAT-015
  tests re-run them as subprocesses).
- `scripts/verify-feature.sh` as one command and `--e2e`: not executed.
- The Sphinx build of the docs: not executed.
- A mutation check of the locked tests: not executed.
- Torch was the CPU build only.
- The pre-lock check against a throw-away reference (spec section 15) has no evidence log
  and is not part of this verification.

## Final status

**COMPLETE AND VERIFIED** (verifier: CONDITIONAL PASS), LOW-2 closed and LOW-1, INFO-1
and O-1 accepted by the human on 2026-12-18.
