# Completion report: FEAT-016

Padding masks for the encoder-decoder Transformer. Medium risk. Base commit `6b19be5`,
branch `feat-016-padding-masks` (HEAD `9a51f01` holds REFAC-011, this task's specification
and its locked tests; the implementation is uncommitted at the time of writing). Written by
the orchestrator on 2026-12-19. Evidence logs are under `.work/FEAT-016/evidence/`.

## Implementation summary

- `MultiHeadAttention.forward` and `TransformerBlock.forward` take an optional key mask
  `mask` `(N, T)`; `CrossAttention.forward` and `DecoderBlock.forward` take `context_mask`
  `(N, S)`. A masked key has the attention weight exactly 0. Without a mask the sublayers
  are called as before. A mask while the cache is on raises `RuntimeError`.
- New objective `MaskedSparseCategoricalCrossEntropy`, registered as
  `masked_sparse_categorical_crossentropy` and `masked_scce`: the sparse loss that ignores
  the label `-1`.
- `EncoderDecoder(..., pad_token = None)` and `Transformer(..., pad_token = None)`: the
  source mask is built inside and given to the encoder blocks and to the cross-attention of
  the decoder blocks; `decode(..., source_mask = None)`. `Transformer.compile(loss = None)`
  takes the masked loss when the model has a `pad_token`, the sparse loss otherwise.
- `Transformer.translate(..., end_token = None)`: a row that produced the end token is
  filled with `pad_token` afterwards; decoding stops when every row has ended.
- `seq2seq_pairs(..., pad_token = None)`: labels `-1` at padded target positions; padding
  on the left is refused.
- Example `examples/text/seq2seq/seq2seq_transformer.py`: `--min-digits N` (sources of N to
  `--digits` digits, sort and reverse tasks). In that mode the learning rate is halved after
  each epoch (see "Decision after the lock").
- Docstrings, five `.rst` pages, two `CHANGELOG.md` bullets under `### Unreleased`.

## Changes made

| File | Change |
|---|---|
| `ztlearn/dl/layers/attention/multihead.py` | `padding_mask` helper; `mask` on `forward` |
| `ztlearn/dl/layers/attention/cross.py` | `context_mask` on `forward` |
| `ztlearn/dl/layers/transformer/block.py`, `decoder.py` | pass the mask on when given |
| `ztlearn/dl/layers/transformer/encoder_decoder.py` | `pad_token`, source mask, `source_mask` on `decode` |
| `ztlearn/dl/models/transformer.py` | `pad_token`, default loss, `end_token` |
| `ztlearn/objectives.py` | the masked objective and its two names |
| `ztlearn/utils/tokenizer.py` | `pad_token` on `seq2seq_pairs` |
| `examples/text/seq2seq/seq2seq_transformer.py` | `--min-digits`, halving of the learning rate in that mode |
| `docs/source/ztlearn.rst`, `ztlearn.utils.rst`, `ztlearn.dl.models.rst`, `ztlearn.dl.layers.attention.rst`, `ztlearn.dl.layers.transformer.rst`, `CHANGELOG.md` | prose |
| `tests/unit/test_feat016_padding.py`, `tests/integration/test_feat016_padding_torch.py` | new (implementer) |
| `tests/unit/test_objective_gradients.py` | a case for the new objective class |
| `tests/acceptance/FEAT-016/` | new, locked (222 tests, 31 slow); committed in `9a51f01` |
| `tests/verification/FEAT-016/` | verifier's tests (26) and its V-01 runs |

`attention/functions.py`, `trainer.py`, `sequential.py`, `gpt.py`, `choice.py`, the backend
and `README.rst` are unchanged.

Locked files of earlier tasks changed with the human's approval and re-locked by the human
on 2026-12-19 (one Gate A with REFAC-011; committed in `9a51f01`): the eleven files in eight
suites listed in `docs/specifications/FEAT-016.md` section 15. Among them
`tests/acceptance/FEAT-004/conftest.py` gained a fixture that shows that suite the objective
registry without the two new names (accepted by the human at the lock instead of changing
FEAT-004's own tests, which four suites pin).

## Decision after the lock (outside the locked specification)

The first implementation failed V-01 in the orchestrator's run: seed 2 ended at valid exact
match 0.3035 (`.work/FEAT-016/v01-orchestrator.txt`). Trials on eight seeds
(`.work/FEAT-016/v01-trials-orchestrator.txt`) showed such collapses at every learning
rate, batch size and number of epochs tried, only with sources of mixed lengths, each
recovering by the next epoch; multiplying the learning rate by 0.5 after each epoch removed
them. The human chose on 2026-12-19 (option A) that the example halves its learning rate
after each epoch with mixed lengths only. The specification is locked and does not mention
it; this report is its record. One remediation by the implementer, before verification.

The orchestrator's check before the lock had shown dips in the middle of runs on two of four
seeds and still reported the threshold as safe; four seeds were too few.

## Verification

One cycle, by a fresh independent verifier given only the mechanical brief and told of the
decision above. Verdict: **CONDITIONAL PASS** (`docs/verification/FEAT-016-verification.md`):
every mandatory criterion verified; no critical, high or medium finding.

| Suite | Executed | Passed | Failed | Skipped | Log |
|---|---|---|---|---|---|
| Acceptance FEAT-016 (incl. 31 slow) | 222 | 222 | 0 | 0 | `20261219T154218Z-verifier-acceptance.log` |
| Verifier's tests | 26 | 26 | 0 | 0 | `20261219T160705Z-verifier-verification.log` (1 warning) |
| Unit | 851 | 851 | 0 | 0 | `20261219T154038Z-verifier-unit.log` |
| Integration | 79 | 79 | 0 | 0 | `20261219T154045Z-verifier-integration.log` (1 warning) |
| Regression | 873 | 873 | 0 | 0 | `20261219T154052Z-verifier-regression.log` (4 warnings) |

The orchestrator checked each of these result lines in the logs.

- The verifier's first run of its own tests printed `2 failed, 23 passed`
  (`20261219T155719Z-verifier-verification.log`): by its account two mistakes in its own
  tests (wrong attribute names), corrected there; the implementation was not changed.
- Earlier verifiers' tests, run by the verifier by file name, no runner log:
  `311 passed, 4 failed`. The four are pins on files this task changes on purpose, or
  already failing: `tests/verification/FEAT-015/test_example_unchanged.py::test_files_listed_unchanged_have_no_diff`,
  `tests/verification/FEAT-017/test_gaps.py::test_only_expected_library_and_example_files_differ_from_base`
  and `::test_relaxed_pins_still_fail_for_other_files`,
  `tests/verification/REL-001/test_gaps.py::test_ztlearn_byte_identical_except_version`
  (failed before this task). Not re-run by the orchestrator.
- The implementer's runs after the remediation: full acceptance `222 passed in 1210.82s`
  (`20261219T150922Z-run-acceptance.log`), FEAT-015 quick set `553 passed, 6 deselected`
  (`20261219T150152Z-run-acceptance.log`), FEAT-017 quick set `312 passed, 27 deselected`
  (`20261219T150358Z-run-acceptance.log`), unit `851 passed` (`20261219T150534Z-run-unit.log`),
  integration `79 passed, 1 warning` (`20261219T150546Z-run-integration.log`), regression
  `873 passed, 4 warnings` (`20261219T150556Z-run-regression.log`). Before the remediation:
  full acceptance `222 passed in 608.90s` (`20261219T135539Z-run-acceptance.log`).
- Locks: FEAT-016 `lock OK (22 files)` and every other lock OK (verifier; console output).
  REFAC-001 to REFAC-003 hold no tests and have no lock, as before.

### Criteria

| Criterion | How | Verdict |
|---|---|---|
| AC-01 to AC-15 | tested (locked acceptance suite) | pass |
| V-01 (MANDATORY) | manually verified, twice (below) | pass |
| V-02 | verifier's reading | pass |

No criterion is `formal` or `eval`.

### V-01 (manually verified)

`cd examples/text/seq2seq && OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MPLBACKEND=Agg ../../../.venv/bin/python seq2seq_transformer.py --min-digits 2 --seed N`.
Valid exact match of the four epochs (orchestrator, `.work/FEAT-016/v01-orchestrator-cycle1.txt`):

| Seed | Epochs 1 to 4 |
|---|---|
| 1 | 0.9530 0.9990 1.0000 1.0000 |
| 2 | 0.9320 1.0000 1.0000 1.0000 |
| 3 | 0.7865 0.9965 1.0000 1.0000 |
| 4 | 0.9750 0.9990 0.9995 0.9995 |
| 5 | 0.9965 1.0000 1.0000 1.0000 |
| 6 | 0.9995 0.9995 0.9995 0.9995 |
| 7 | 0.9865 0.9905 0.9995 1.0000 |
| 8 | 0.9670 0.9965 1.0000 1.0000 |

The manual names seeds 1 to 4; seeds 5 to 8 are extra. Orchestrator: 39 to 81 s per run.
Verifier (`tests/verification/FEAT-016/v01_runs.md`): 38 to 75 s per run, the same last
values (1.0000, 1.0000, 1.0000, 0.9995, 1.0000, 0.9995, 1.0000, 1.0000). Thresholds: within
5 minutes; last valid loss/token below the first; last valid exact match at least 0.95
(lowest seen 0.9995). All met on eight seeds; a ninth was not tried. The first epoch can be
low (0.7865 on seed 3).

Beyond the locked tests the verifier checked with its own tests: weights exactly 0 at masked
keys with `causal` and `rotary`, outputs at real positions bit-identical when padded inputs
change, an all-ones mask bit-identical to none, a padded model equal to a shorter model with
the same weights, the whole-model finite difference, one training step equal on numpy and
torch in both modes, the masked loss against the sparse loss and by hand, `translate` with
`end_token` (rows ending at different steps, all ended early, 1-D source, sampling, the
refused arguments), `seq2seq_pairs` with `pad_token`, the errors, and no traced value left
after `release` in `auto` mode. Fixed-length runs of the example byte-identical to the
`6b19be5` tree for three tiny runs.

## Findings

| ID | Severity | Finding | Status |
|---|---|---|---|
| F-01 | LOW | The halving of the learning rate with mixed lengths is outside the locked specification (decided by the human after the lock). The example does exactly that and nothing more; the changelog states it. | decided by the human on 2026-12-19 (option A); recorded here |
| F-02 | LOW | A direct `EncoderDecoder.encode` with a source row made only of the pad token raises its `ValueError` inside the first encoder block, after the embedding and positional layers have run. No state change seen (by reading). `Transformer.translate` and the model's source check raise before any pass. | accepted by the human, 2026-12-19 |
| O-1 | information (orchestrator) | Four earlier verifiers' tests fail (above); three pin files this task changes on purpose. | closed 2026-12-19: on the human's instruction the orchestrator edited the three (the two of `tests/verification/FEAT-017/test_gaps.py` now compare with the commit of FEAT-017, `6b19be5`, instead of the working tree; `tests/verification/FEAT-015/test_example_unchanged.py` no longer lists `gpt.py`, `multihead.py`, `cross.py`, `block.py`, `decoder.py`). Afterwards `121 passed` (`20261219T171006Z-run-verification.log`) and `107 passed` (`20261219T171310Z-run-verification.log`). The REL-001 one still fails, as before. |
| O-2 | information (orchestrator) | `CLAUDE.md` has no note on masks, `pad_token`, `end_token`, the masked loss or `--min-digits` (a hook refuses agents; the orchestrator edits it only on the human's instruction). | closed 2026-12-19: on the human's instruction the orchestrator added the notes to `CLAUDE.md` (not independently re-verified; the file is excluded from git) |
| O-3 | information (orchestrator) | The spec's status line still says DRAFT; it is locked, so it was not edited. | recorded |

## Not executed / not verified

- `tests/test_conv_pool.py` as a separate run and `scripts/verify-feature.sh` as one command
  (`test_conv_pool.py` runs inside AC-15).
- The Sphinx build of the docs (Sphinx is not installed).
- A mutation check of the locked tests.
- More than eight seeds for V-01; `--task reverse` with `--min-digits` beyond tiny runs.
- The orchestrator did not re-run the verifier's gap tests or the earlier verifiers' tests.
- Padding on a GPU (the torch backend is CPU only).

## Final status

**COMPLETE AND VERIFIED** (verifier: CONDITIONAL PASS); F-01 decided, F-02 accepted and O-1, O-2
closed by the human on 2026-12-19.
