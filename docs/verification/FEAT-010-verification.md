# Verification report: FEAT-010 (GPT with mixture-of-experts blocks)

Verifier: independent-verifier (fresh context, brief only). Date: 2026-12-17.
Verdict: **CONDITIONAL PASS** (one LOW finding; every MANDATORY criterion verified).

## Runs (all with TASK=FEAT-010; logs under `.work/FEAT-010/evidence/`)

| Run | Result line | Log |
|---|---|---|
| 17 acceptance locks (REFAC-004..010, FEAT-001..010) | all `lock OK` (FEAT-010: 22 files) | printed to console, not logged |
| `scripts/test-unit.sh` | `708 passed in 2.62s` | `20261217T040029Z-run-unit.log` |
| `scripts/test-integration.sh` | `50 passed, 1 warning in 8.66s` | `20261217T040034Z-run-integration.log` |
| `scripts/test-regression.sh` | `730 passed, 4 warnings in 15.33s` | `20261217T040045Z-run-regression.log` |
| `scripts/test-acceptance.sh FEAT-010` (slow included) | `303 passed in 1723.86s (0:28:43)` | `20261217T040143Z-run-acceptance.log` |
| `scripts/test-verification.sh FEAT-010` (my tests) | `40 passed in 9.20s` | `20261217T044739Z-verifier-verification.log` |

An earlier run of my gap tests had 6 failures (log `20261217T044712Z-verifier-verification.log`). All 6 were bugs in my own tests: a relative import in the base-commit module, a string passed where an objective object was needed, and timestamps in the example output. I fixed the tests, not the implementation.

Buckets: executed 303 acceptance + 708 unit + 50 integration + 730 regression + 40 verification; failed 0 (after the fix above); skipped 0 reported; not executed: `verify-feature.sh` as a combined script (its parts were run individually; it would only repeat the acceptance run); no `--e2e` (no UI); eval and formal: none in this task.

## Criteria

| ID | Verdict | Evidence |
|---|---|---|
| AC-01 | verified | acceptance log; gap tests `test_numpy_ints_accepted_and_stored_as_int` (attributes are ints) |
| AC-02 | verified | acceptance log; gap `test_structure_distinct_instances_units_activation` (distinct instances, units 8 / relu reach 3 experts, unique parameter names, summary runs) |
| AC-03 | verified | acceptance log (stored values from f30bf15); gap `test_default_unchanged_vs_base_commit` runs the f30bf15 `gpt.py` loaded from git next to the new one. Layer classes, parameter names, shapes and logits are bit-identical, for two configurations, with and without the explicit `None` arguments |
| AC-04 | verified | acceptance log (hand-assembled `Sequential` equivalence) |
| AC-05 | verified | acceptance log; gap `test_grad_agreement` (numpy manual vs numpy auto, vs torch auto, vs torch manual: loss and every gradient agree, gate gradient non-zero) |
| AC-06 | verified | acceptance log; gap `test_generate_save_load_and_freeze` (greedy and sampled `generate` with a prompt longer than `max_length`, both backends) |
| AC-07 | verified | acceptance log; gap tests: bool, 0, negative, float, string, list, numpy float rejected with a message naming the argument; numpy ints accepted; `expert_top_k` without `num_experts`; above and equal to `num_experts`; zero `Sequential.add` calls on failure (monkeypatched); same message for `num_layers` 1, 2 and 5; a failed construction does not consume the `layer_prefix` |
| AC-08 | verified | acceptance log; gap test: save with optimizer, load into fresh model, same generation; plain file into MoE model and MoE file into plain model raise `ValueError`, target parameters unchanged; freezing covers all parameters |
| AC-09 | verified | acceptance log; gap tests: six bad option combinations each give a non-zero exit, exactly one stderr line containing `expert`, no traceback and no epoch line. Runs with `--experts 3 --expert-top-k 2` exit 0 on numpy/manual and torch/auto. A run without the options is identical (apart from clock times) to `--experts 0 --expert-top-k 0`. `parameters=` equals the count of a hand-built `GPT` |
| AC-10 | verified | acceptance log; gap `test_docs_name_the_arguments`; `generate`, `decisions.py` and the layers are untouched in the diff |
| AC-11 | verified | acceptance log; the diff of FEAT-007 `test_structure.py` touches only the named test; the FEAT-007 lock was re-locked |
| AC-12 | verified | the full acceptance run above includes the slow suite tests (303 passed); unit, regression and integration runs as above |
| V-01 | verified, see below | `.work` not used; output copied from the scratchpad run, exit code 0 |
| V-02 | verified (reading) | see scope |

## V-01 (manual)

Command, from `examples/text/shakespeare`: `OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MPLBACKEND=Agg ../../../.venv/bin/python shakespeare_gpt.py --experts 4 --expert-top-k 2`. Exit code 0, stderr empty. The run took 478 s wall, which is about 8 minutes against a limit of 25. `uptime` before: `load average: 1.20, 1.56, 3.93`. After: `load average: 5.26, 4.48, 4.46`, and that includes the run itself. The machine was otherwise idle.

```
shakespeare gpt: chars=200000 vocab=62 train_windows=22492 valid_windows=312 parameters=311238
epoch 1/5: train loss/token 2.3767 | valid loss/token 2.0819 | valid perplexity 8.02
epoch 2/5: train loss/token 1.7356 | valid loss/token 1.8337 | valid perplexity 6.26
epoch 3/5: train loss/token 1.5273 | valid loss/token 1.7520 | valid perplexity 5.77
epoch 4/5: train loss/token 1.4192 | valid loss/token 1.7220 | valid perplexity 5.60
epoch 5/5: train loss/token 1.3420 | valid loss/token 1.7131 | valid perplexity 5.55
```

Generated text (start): `ROMEO: How is my lord corn of him. LARTIUS: He that ame him slawe, ...`. It is Shakespeare-like but not coherent, as expected for a character model this small.

Conditions: under 25 minutes, met. The last valid loss (1.7131) is below the first (2.0819), below the unigram loss of 3.3186, and below 2.0, all met. For reference only, the run without experts reached 1.7535 after 5 epochs (FEAT-008), so MoE is 0.04 lower. `parameters=311238` matches the figure in the spec's trial.

## Scope (V-02)

`git diff f30bf15 --stat` shows 6 tracked files changed: `docs/source/ztlearn.dl.models.rst`, `docs/source/ztlearn.utils.rst`, `docs/specifications/FEAT-007.lock` (the approved re-lock), `examples/text/shakespeare/shakespeare_gpt.py`, `tests/acceptance/FEAT-007/test_structure.py` (the one named test, argument list and defaults only) and `ztlearn/dl/models/gpt.py`. Untracked: the FEAT-010 spec, lock and acceptance directory, the two implementer tests (`tests/unit/test_feat010_gpt_experts.py`, `tests/integration/test_feat010_gpt_experts_torch.py`), and the pre-existing `.github/`.

In `gpt.py` only the import, docstring, signature, argument checks, the two attributes and the block loop changed. `generate` is untouched. No layer, backend, autodiff or differentiation file changed. The unit test file contains no `skip` or `xfail` (unit suite passes, and the locked scan is part of the acceptance run). Nothing outside the allowed files changed.

## Findings

- **F-01 LOW (style, no criterion):** in `shakespeare_gpt.py` the two new `add_argument` lines break the column alignment of the neighbouring lines (`default = 0,      help` and `type = int,  default`). The convention in CLAUDE.md asks for aligned `=`. It is cosmetic, and fixing it would not change behaviour.
- No CRITICAL, HIGH or MEDIUM findings.

## Limitations

- Randomness-sensitive claims (the example output "unchanged") were checked by comparing runs with and without `--experts 0 --expert-top-k 0` and by the locked tests, not against text from before the change.
- `verify-feature.sh` was not run as one command (see buckets).
- Only one V-01 run was made.
