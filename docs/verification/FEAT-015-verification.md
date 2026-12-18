# Verification report: FEAT-015 (encoder-decoder Transformer, translate, seq2seq_pairs, example)

Verifier: independent-verifier (fresh context, input: `.work/FEAT-015/verifier-brief.md`). Tree: 5182212 plus uncommitted work (git_dirty true).

## Verdict: CONDITIONAL PASS

All MANDATORY criteria are verified with evidence. No CRITICAL or HIGH finding. Two LOW notes need human acknowledgement (docs build not run; CLAUDE.md has no note yet).

## Acceptance lock

`scripts/check-acceptance-lock.sh` for all 22 suites (REFAC-004..010, FEAT-001..015): every one printed `lock OK` (FEAT-015: 24 files). The three re-locked suites (REFAC-004, REFAC-006, FEAT-008) differ from 5182212 only as spec section 7 states (3 and 2 inserted lines; FEAT-008 only the one named test, `git diff`).

## Results by criterion

| Criterion | Result | Basis | Evidence |
|---|---|---|---|
| AC-01 to AC-12 | verified (tested) | locked suite `tests/acceptance/FEAT-015`, `559 passed in 3277.34s` (includes the 6 slow AC-13 tests) | `.work/FEAT-015/evidence/20261218T053437Z-verifier-acceptance.log` |
| AC-13 | verified (tested) | same run (slow tests re-ran the earlier suites); plus unit `828 passed`, integration `76 passed, 1 warning`, regression `850 passed, 4 warnings` | acceptance log above; `20261218T063240Z-verifier-unit.log`, `20261218T063246Z-verifier-integration.log`, `20261218T063252Z-verifier-regression.log` |
| V-01 | verified (manual, repeated) | see below | `tests/verification/FEAT-015` n/a; output saved in session scratch, lines below |
| V-02 | verified (reading) | `git status`, `git diff 5182212` | below |
| Own gap tests | 107 passed | `tests/verification/FEAT-015/` | `20261218T063407Z-verifier-verification.log` |

No criterion is formal or eval. Nothing is proved; everything is tested.

### V-01 (own run, `cat /proc/loadavg` before 2.65 7.07 9.50, after 3.77 6.90 9.36; the 1-minute figure was 2 to 4, not fully idle)

Command as in MANUAL.md. Exit 0, wall time 30.4 s (limit 300 s):

```
seq2seq transformer: task=sort source_length=6 target_length=6 train=18000 valid=2000 parameters=236555
epoch 1/4: train loss/token 0.4266 | valid loss/token 0.0155 | valid exact match 0.9985
epoch 2/4: train loss/token 0.0117 | valid loss/token 0.0036 | valid exact match 1.0000
epoch 3/4: train loss/token 0.0022 | valid loss/token 0.0015 | valid exact match 1.0000
epoch 4/4: train loss/token 0.0012 | valid loss/token 0.0009 | valid exact match 1.0000
385887 -> 357888 (357888)
858202 -> 022588 (022588)
115721 -> 111257 (111257)
153216 -> 112356 (112356)
319475 -> 134579 (134579)
```

Last valid loss 0.0009 is below the first 0.0155; last exact match 1.0000 (>= 0.95) on 2,000 held-out sequences (10% of 20,000 samples). It is identical to the orchestrator's run in `.work/FEAT-015/v01-orchestrator.txt` (seeded, deterministic). Orchestrator's other seeds (information only) show epoch-to-epoch instability for seed 2 and 3 (exact match 0.8845 at epoch 3 of seed 2, 0.9135 at epoch 2 of seed 3) that recovers; the default seed passes. This is a property of the example's lr, not a defect against the spec.

### V-02

`git status --short` lists only: the three `docs/source/*.rst`, the three re-locked `.lock` files and the three locked test files of section 7, the five `__init__.py`/`tokenizer.py` files, plus untracked new files (`docs/specifications/FEAT-015.*`, example, `tests/acceptance/FEAT-015/`, one unit and one integration test, `encoder_decoder.py`, `models/choice.py`, `models/transformer.py`). `choice.py` is the "small new module" allowed by section 6. `.github/` is untracked and pre-existing. `git diff --stat 5182212` on `backend`, `autodiff`, `differentiation`, `gpt.py`, `decisions.py`, `sequential.py`, `trainer.py`, all of `layers/attention`, and the existing `layers/transformer`, `embedding`, `base`, `containers`, `core`, `normalization` files is empty (also asserted by my test `test_files_listed_unchanged_have_no_diff`). The `tokenizer.py` diff adds only `check_token_matrix` and `seq2seq_pairs`. Both layers use `build_sublayer` only; `transformer.py` calls `top_k_count` (through `choice.py`) and defines neither it nor `context_start`. The layer keeps only layers and integer tuples (`encoder_layers`, `decoder_layers`, `input_size`). `tests/unit/test_feat015_encoder_decoder.py` has no `skip` or `xfail`. `CLAUDE.md` has no note on this feature (known; recorded, see LOW-2).

## Own gap tests (`tests/verification/FEAT-015/`, 107 tests, all passed)

`test_gaps.py` (78) and `test_example_unchanged.py` (29):

- Whole model rebuilt from its weights in numpy (embeddings, positions, pre-norm encoder blocks, encoder norm, decoder blocks with masked self-attention, cross-attention, feed-forward, final norm, Dense; gelu by `erf`), compared with logits within 1e-9 in float64 on numpy and torch for 5 configurations (S not equal to T, different source and target vocabularies, 1 to 3 layers, 1 to 4 heads, layer and rms norm, learned and sinusoidal positions, given `units`, T = 1) and for every shorter target prefix; encoder memory also compared.
- Encoder non-causal (a change of the last source token changes every memory position), decoder causal (inputs after t leave positions before t unchanged to 1e-12), every logit depends on every source token; source and target position tables are separate parameters.
- Finite differences for every parameter (ends plus 3 random entries each; tolerance relative 1e-5 against max(1e-3, |g|)) for 3 new configurations (3 layers rms sinusoidal, 2 layers 4 heads, S = 6 / T = 1). Hand check that the gradient entering `encoder_norm` equals the sum of the three decoder blocks' context gradients (to 1e-12).
- manual, auto, torch-manual, torch-auto agree on loss and every parameter gradient within 1e-9; with dropout 0.3, manual and auto agree from the same seed.
- `translate` against my own loop on 4 backend/mode configurations: greedy for `max_new_tokens` None, 0, 1, 3, 5, 1-D and 2-D; sampled (temperature, `top_k` 1, 3, 100) against `GPT.sample` with equal seed and equal generator state afterwards (one draw per step, none for greedy); `top_k = 1` equals greedy; `encode` called once and `decode` once per step; 25 invalid argument cases all raise `ValueError` with no `encode`/`decode` call and no draw; messages name the argument; parameters, gradients unchanged; dropout off; works uncompiled; `fit` works afterwards.
- Constructor errors for all seven integers (0, -1, True, 2.0, '3', None), head divisibility, `positional`, `normalization`, `dropout`, `units`, `activation`; `EncoderDecoder` build on shapes `(3,)`, `(2,)`, `(3, 4)`; forward length errors give both numbers; no cache interface.
- `seq2seq_pairs`: example of the spec, T = 1, no shared memory, dtypes (int32, uint8, numpy and backend arrays), 12 bad inputs; alignment with logits.
- Training: sort learns (exact match above 0.8 on 300 held-out sequences) on numpy and torch in manual and auto mode, with save/load giving equal translations and logits; reverse learns; frozen model sets no gradient.
- Example as a subprocess: each task on 4 backend/mode configurations (sort) and 2 (reverse, add), run line, per-epoch format, `--show` lines, add targets arithmetically correct, sort and reverse targets correct, writes no file, 14 invalid option values give a single `error:` line and a non-zero exit, `--help` lists every option and the add warning, `--show 0` and `--show 1000`.
- `GPT` logits, loss, gradients and `generate`, a `DecoderBlock` forward and backward, `CharTokenizer`, `next_token_pairs`, `perplexity` and the backend `__all__` are bit-identical between a `git archive` of 5182212 (extracted to a temp folder outside the repository, import path verified) and the working tree.

Mutation check: none was run by the acceptance author. I did not run mutants against the library either (I may not change it). The independent reference model and finite differences would catch the plausible wrong implementations (missing source mask, decoder not causal, only the last block's context gradient, shared position tables, wrong encoder norm), and they agree with the implementation; this is the evidence, not a mutation score.

## Result buckets

| Bucket | Count / state |
|---|---|
| generated (my tests) | 107 |
| executed | acceptance 559; unit 828; integration 76; regression 850; verification 107; V-01 once |
| passed | all of the above |
| failed | 0 (two failures while writing my own tests were my own mistakes, corrected: RMSNorm eps 1e-6 in my reference; finite-difference denominator floor for a gradient of 1e-4) |
| skipped | 0 |
| not executed | `docs` HTML build (Sphinx is not installed in `.venv`); Playwright/e2e (not relevant); `scripts/verify-feature.sh` as one call (its parts were run separately through the scripts) |
| manually verified | V-01, V-02 |
| not verified | readability of the `.rst` pages as rendered; clarity of error-message wording beyond what AC-08 and my tests check |

## Findings

| ID | Severity | Criterion | Finding |
|---|---|---|---|
| LOW-1 | LOW | AC-11 / MANUAL | The docs were not built (`ModuleNotFoundError: sphinx`). The text of the three `.rst` additions was read and names the classes, `translate`, `seq2seq_pairs`, the example; rendering is not verified. |
| LOW-2 | LOW | process | `CLAUDE.md` has no note on `EncoderDecoder`, `Transformer`, `seq2seq_pairs` or the example (a hook refuses agents' edits; the orchestrator is to add it). Spec section 6 allows it. |
| INFO-1 | info | V-01 | The example's training with the default lr is not monotonic for other seeds (orchestrator's seeds 2 and 3 dip then recover). The default run passes; no criterion covers other seeds. |

Reproduction: `TASK=FEAT-015 EVIDENCE_TAG=verifier scripts/test-verification.sh FEAT-015` (log above).
