# Independent verification: FEAT-012

| Field | Value |
|---|---|
| Verifier | independent-verifier (fresh context) |
| Date | 2026-12-17 |
| Git SHA / dirty | `ae180a0` plus uncommitted working tree (dirty) |
| Diff base | `ae180a0` (library diff); the brief's base `1682a61` was not used for the judgement |
| Inputs used | verifier-brief.md, `docs/specifications/FEAT-012.md`, codebase. **Not** the implementer report. |

## 1. Independently derived expectations
Written from spec section 4 before reading the diff.
- Rotation: pair (2i, 2i+1) at position t turned by t * 10000^(-2i/d). This is multiplication of the complex number x[2i] + i x[2i+1] by exp(i t w_i). Planned a complex-number reference, independent of any real-arithmetic cos/sin formula.
- Properties: norms of rotated q and k are preserved; value is not rotated; scores depend on i - j only; length 1 is the identity; any length works, including one different from the build length.
- Backward: the opposite rotation. Planned finite differences at unusual sizes, manual against auto on both backends, and model-level agreement.
- Unchanged: with `rotary = False`, and with the `learned` and `sinusoidal` GPT, results must be bit for bit those of `ae180a0` (run the old tree in a subprocess).
- Errors: non-bool `rotary`, odd head size at layer, block and model, bad `positional`, and a failed GPT construction not consuming layer names.
- Other planned checks: tape `release` leaves no traced value; save/load across `positional` values; `generate` with a prompt longer than `max_length`; causality; rotary GPT with experts, tie_weights, dropout and rms; example option and its misuse; docs; time ratio.

## 2. Acceptance-lock and test-audit results
- Lock check: all 19 locks OK (REFAC-004 to REFAC-010, FEAT-001 to FEAT-012). Printed: REFAC-004 35, REFAC-005 6, REFAC-006 10, REFAC-007 10, REFAC-008 13, REFAC-009 8, REFAC-010 15, FEAT-001 18, FEAT-002 18, FEAT-003 22, FEAT-004 24, FEAT-005 23, FEAT-006 20, FEAT-007 30, FEAT-008 13, FEAT-009 22, FEAT-010 22, FEAT-011 25, FEAT-012 28 files. Not saved to an evidence log, because `check-acceptance-lock.sh` was run directly.
- The FEAT-005 and FEAT-006 `.lock` files and the two section 7 test files are modified, as spec section 7 and D5 foresee. Their locks verify, so they were re-locked. The diff of the two test files shows changes only inside the two named tests (the first two names for `MultiHeadAttention`; the first seven for `TransformerBlock`).
- Vacuous, skipped or xfail tests: none found in the FEAT-012 acceptance run (468 passed, none skipped). `tests/unit/test_feat012_rotary.py` has no `skip` or `xfail`.
- Eval and formal criteria: none in this task.
- I did not audit each acceptance assertion line by line. The audit is indirect: my independent complex-number reference and the old-tree bitwise comparison reproduce the criteria's main claims (section 4).

## 3. Execution evidence
| Suite | Status | Exit | Counts as printed | Evidence log |
|---|---|---|---|---|
| unit | PASSED | 0 | 731 passed | `.work/FEAT-012/evidence/20261217T094745Z-run-unit.log` |
| integration | PASSED | 0 | 52 passed, 1 warning | `.work/FEAT-012/evidence/20261217T094751Z-run-integration.log` |
| regression (with unit and integration) | PASSED | 0 | 753 passed, 4 warnings | `.work/FEAT-012/evidence/20261217T094756Z-run-regression.log` |
| acceptance FEAT-012 including slow, 32 min 57 s | PASSED | 0 | 468 passed in 1977.24s | `.work/FEAT-012/evidence/20261217T095107Z-verifier-acceptance.log` |
| verifier gap tests, first run | FAILED | 1 | 3 failed, 123 passed (my test bugs: the reference returned rotated vectors where unrotated were needed, and a script argument fault; fixed in the test file, not in the implementation) | `.work/FEAT-012/evidence/20261217T095011Z-verifier-verification.log` |
| verifier gap tests, second run | FAILED | 1 | 1 failed, 125 passed (my script wrote a key named `file`, a name clash with `np.savez`) | `.work/FEAT-012/evidence/20261217T095031Z-verifier-verification.log` |
| verifier gap tests, final | PASSED | 0 | 126 passed in 8.66s | `.work/FEAT-012/evidence/20261217T095047Z-verifier-verification.log` |

Buckets: executed 468 acceptance, 731 unit, 52 integration, 753 regression, 126 gap; skipped 0; not executed: `verify-feature.sh` as one command (I ran its component runners separately); not verified: nothing relevant. The acceptance run includes the nested earlier suites (AC-14), which ran in the same log. The first two gap failures are in my own test code and are listed here for honesty.

## 4. Acceptance criteria
| ID | Method | Expected | Observed | Evidence | Status |
|---|---|---|---|---|---|
| AC-01 | tested | signatures, attributes, same names and shapes | acceptance passed; gap `test_structure_and_param_count_vs_learned` compares names of the rotary and sinusoidal models and the block's rotary attribute | acceptance log, gap log | VERIFIED |
| AC-02 | tested | output and weights equal an independent formula | my complex-number formulation matches within 1e-10, both backends, causal and not, head counts 1 to 8, head sizes 2 to 64, lengths 1, 7, 40 (build length 6), batch 1 and 2. At length 600 on float64 it matches within 1e-9; float32 at length 600 has max abs error 1.9e-4 against the float64 formula (an ad hoc `-s` run, not an evidence log) | gap log | VERIFIED |
| AC-03 | tested | property P and order sensitivity | I computed scores from the layer's rotated q and k and compared with `Re(zq conj(zk) e^{i(i-j)w})` within 1e-10, and checked shifts 1, 5, 17 and norm preservation (both backends). Order sensitivity checked at the model level in the gap tests | gap log | VERIFIED |
| AC-04 | tested | manual, auto and finite differences agree | gap: finite differences for the input and for every parameter of `MultiHeadAttention` (4 shapes, including head size 2 with 6 heads, and 1 head of size 12) and `TransformerBlock` (layer and rms norm, plain and `MixtureOfExperts` feed-forward), both backends, relative error below 1e-5. GPT model level: numpy manual agrees with numpy auto, torch manual and torch auto within 1e-8 for 7 variants (rms, experts, tie_weights, 6 heads of size 2, 1 head, d=32). Acceptance passed too | gap log, acceptance log | VERIFIED |
| AC-05 | tested | unchanged from `ae180a0` | I ran `git archive ae180a0` in a subprocess against the current tree: GPT with `learned` and `sinusoidal` (plain, rms+tied, experts), loss, logits, every gradient, parameter names and layer names are bit for bit equal (`np.array_equal`); `MultiHeadAttention` and `TransformerBlock(rotary = False)` outputs and input gradients also equal. Acceptance passed | gap log, acceptance log | VERIFIED |
| AC-06 | tested | GPT structure | layers are Embedding, 2 blocks, norm, Dense; parameter names equal those of the sinusoidal model; count is `max_length * embedding_dim` fewer than learned (96 in my case); `summary` runs for dropout, rms, experts and tied | gap log | VERIFIED |
| AC-07 | tested | equivalence, modes, backends | acceptance passed; my model-level mode and backend agreement (AC-04 row) covers experts and tie_weights | acceptance log, gap log | VERIFIED |
| AC-08 | tested | training and generation | acceptance passed (trained toy task, causality). Mine: causality with dropout, tie, rms and experts; `generate` with a prompt 32 tokens long against `max_length` 6 (greedy equals a 1-token greedy on the last 6 tokens, sampling with top_k in range, int64); float32 training runs on both backends with finite loss | acceptance log, gap log | VERIFIED |
| AC-09 | tested | errors | non-bool `rotary` (1, 0, 'True', None, `np.bool_`, 1.0) is refused at layer and block with "rotary" in the message; odd head size 3 is named at layer build, block build and GPT construction; bad `positional` values refused; a failed rotary GPT construction leaves `layer_prefix` naming intact (`p_embedding_1`) | gap log | VERIFIED |
| AC-10 | tested | persistence | acceptance passed. Mine: a sinusoidal file loads into a rotary model and parameters are equal; a learned file is refused and the target is unchanged; rotary save with optimizer state reloaded into a fresh model continues training identically (parameters equal after another step) | gap log | VERIFIED |
| AC-11 | tested | example | acceptance passed. Mine: `--help` lists `--positional`; `--positional bogus` exits non-zero ("invalid choice", no traceback); odd head size (1 and 9) exits non-zero with the size on stderr and no traceback; small `--positional rotary` run exits 0 and prints `parameters=5028`, `learned` 5284 and no option 5284 (same) | gap log, acceptance log | VERIFIED |
| AC-12 | tested | static and docs | acceptance passed; gap `test_docs_mention` finds `rotary` and `--positional` in the `.rst` files. Diff reading: the existing functions of `functions.py` are untouched (0 lines removed) and no backend file changed | acceptance log, gap log, diff | VERIFIED |
| AC-13 | tested | changed locked tests | acceptance passed; diffs of the two files confined to the named tests | acceptance log, diff | VERIFIED |
| AC-14 | tested | suites (`slow`) | the six slow tests are part of the 468 passed. Unit, integration and regression were also run separately (section 3) | acceptance log | VERIFIED |
| V-01 | manual run | under 25 min; last valid loss/token below the first, below 3.3186 and below 2.0 | wall 175 s, exit 0; first valid 1.9819, last 1.6980 (details in section 6) | `.work/FEAT-012/evidence/` has no log for this run; numbers are from the run's own printed output, copied below | VERIFIED |
| V-02 | reading | confined changes | see section 6 | git diff | VERIFIED |

## 5. Findings
| ID | Severity | AC | Expected | Observed | Reproduction |
|---|---|---|---|---|---|
| F-01 | LOW | process | the evidence is complete | the V-01 run and the 19 lock checks were run through the commands the task prescribed, not through `scripts/` runners, so no evidence log exists for them; the numbers are taken from their printed output | V-01 command in section 6 |
| F-02 | LOW | AC-02 | none | float32 at length 600, head size 16: max abs error 1.9e-4 against the float64 formula. The tables are float64 and cast, as the spec says; this is float32 accuracy, not a defect | `-k float32_accuracy -s` on the gap tests |
| F-03 | LOW | spec 6 | `tests/unit/NUMPY_ONLY.md` may be changed | not changed. Not required by the criteria | none |

No CRITICAL, HIGH or MEDIUM finding.

## 6. Application-level checks
### V-01 (manual)
Command (from `examples/text/shakespeare`): `OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MPLBACKEND=Agg ../../../.venv/bin/python shakespeare_gpt.py --positional rotary`. Nothing else was running (the acceptance run had finished and no other job was started).
- Load before: `10:27:55 up 6:49, load average: 1.70, 7.66, 9.14` (the earlier acceptance run was still draining the 1 and 5 minute averages). After: `10:30:50 up 6:52, load average: 6.00, 7.05, 8.65`.
- Wall time 175 s (about 2 min 55 s), exit 0, stderr empty.
- Run line: `shakespeare gpt: chars=200000 vocab=62 train_windows=22492 valid_windows=312 parameters=108094`.
- Epoch lines:
  - `epoch 1/5: train loss/token 2.1762 | valid loss/token 1.9819 | valid perplexity 7.26`
  - `epoch 2/5: train loss/token 1.6748 | valid loss/token 1.8011 | valid perplexity 6.06`
  - `epoch 3/5: train loss/token 1.5368 | valid loss/token 1.7228 | valid perplexity 5.60`
  - `epoch 4/5: train loss/token 1.4615 | valid loss/token 1.6975 | valid perplexity 5.46`
  - `epoch 5/5: train loss/token 1.4091 | valid loss/token 1.6980 | valid perplexity 5.46`
- Generated text begins `ROMEO:\nWhy,' live him bast of die to banishes;\nAnd not were from Rome; invetear:`, then `VIRGILIA:`, `First Citizen:` and `LADY ANNE:` lines. It is character-level text of the expected, slightly garbled kind.
- Judgement: 175 s is under 25 minutes; last valid 1.6980 is below the first, 1.9819; below 3.3186; below 2.0. V-01 holds. Comparison with the learned-position run (1.7535 after 5 epochs, FEAT-008), reported only: rotary is lower by 0.0555. The parameter count is 108,094, 4,096 fewer than with learned positions (matches 64 * 64 in the spec). The values equal the spec trial to four decimals.

### V-02
`git status --short` shows exactly: four `.rst` files, the two `.lock` files of FEAT-005 and FEAT-006, the example, the two section 7 test files, and `functions.py`, `multihead.py`, `block.py`, `gpt.py`; untracked: `.github/` (outside this task), FEAT-012 spec, lock and acceptance directory, and the new unit and integration test files. `git diff ae180a0 --stat` is 13 files, 133 insertions, 18 deletions. Nothing is touched under `ztlearn/backend/`, `autodiff/` or `differentiation/`. `functions.py` has 0 removed lines (`attend`, `attend_backward`, `masked_softmax`, `causal_mask` untouched; three functions added). `multihead.py`, `block.py` and `gpt.py` changes are the argument, check, attribute, docstring and positional-layer lines named in spec section 6. The `GPT` rotary check order matches the spec (the even head-size check comes before any `add`). `attention.py`, `positional.py`, `decisions.py` and `generate` are not in the diff. `CLAUDE.md` is excluded from git and was not examined.

### Other
- The tape `release` after an auto-mode `train_on_batch` leaves no `Variable` on any (nested) layer, and the stored `cos`, `sin` and rotated `query` are plain arrays (gap test).
- Time of forward plus backward for `MultiHeadAttention(4, causal = True)`, batch 32, length 64, size 64, float32, numpy 4 threads, best of 8: `rotary = False` 0.0067 s, `rotary = True` 0.0069 s, ratio 1.03 (ad hoc `-s` run; no criterion).

## 7. Limitations
- The 19 lock checks and V-01 have no `.work` evidence log (F-01). `scripts/verify-feature.sh` was not run as a single command; its component suites were run separately.
- Torch tests ran on the CPU build only.
- Acceptance assertions were not audited line by line; coverage was cross-checked by independent tests.
- The `.github/` directory is untracked and was not examined.

## 8. Verdict
**PASS.** Every MANDATORY criterion (AC-01 to AC-14, V-01, V-02) is verified. The full acceptance suite including the six slow tests passed (468), the unit, integration and regression suites passed, all 19 locks verified, and my 126 independent gap tests passed. They use a complex-number formulation of the rotation, check finite differences and manual, auto and torch agreement at sizes the suite does not use, and compare the `rotary = False`, learned and sinusoidal paths bit for bit with the `ae180a0` tree. V-01 ran in 175 s with a final validation loss of 1.6980. The findings are LOW and none blocks acceptance.
