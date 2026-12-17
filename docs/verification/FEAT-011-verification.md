# Independent verification: FEAT-011

| Field | Value |
|---|---|
| Verifier | independent-verifier (fresh context) |
| Date | 2026-12-17 |
| Git SHA / dirty | c42e7ff / dirty (uncommitted work) |
| Diff base | c42e7ff (working tree) |
| Inputs used | verifier-brief.md, spec, codebase. **Not** the implementer report. |

## 1. Independently derived expectations
Written from the spec before reading the diff.
- TiedDense forward `x @ E^T` for ranks 2 to 4; no parameter; output_shape `(..., V)`.
- The gradient of E is `scatter(own lookup gradient) + G^T X` summed over every TiedDense. It must equal auto mode, torch, and finite differences. It must hold with layers between the Embedding and the TiedDense, with repeated tokens, with an unused token (its row still gets the output-side gradient), and with two TiedDense layers.
- `tied_gradient` is None after predict, evaluate, a forward pass and a full backward pass. A backward that raised must not leak into the next pass. A frozen Embedding gets no gradient but TiedDense still returns `G @ E`.
- An untied Embedding and the default GPT are bit-identical to c42e7ff.
- The shared parameter is updated once per step. Save/load works across backends with no TiedDense array in the file, and tied and untied files are refused both ways with the target unchanged.
- Errors: non-Embedding source; unbuilt source; wrong width (the message gives both sizes); non-bool `tie_weights` (including `numpy.bool_`, 0, 1, None) refused before any layer is added.
- The example flag takes no value. V-01 conditions as in the spec.

## 2. Acceptance-lock and test-audit results
- Lock check: all 18 locks OK (REFAC-004 35 files, 005 6, 006 10, 007 10, 008 13, 009 8, 010 15, FEAT-001 18, 002 18, 003 22, 004 24, 005 23, 006 20, 007 30, 008 13, 009 22, 010 22, FEAT-011 25).
- Criteria with no real assertion: none found by sampling the acceptance file list against AC-01 to AC-15. The 412-test run exercises them.
- Vacuous / skipped / xfail tests found: `tests/unit/test_feat011_tied_dense.py` contains no `skip` or `xfail` (grep). The only skips are in the acceptance suite's slow subprocess tests, which ran.
- Eval and formal criteria: none in this task.

## 3. Execution evidence
| Suite | Status | Exit | Counts as printed | Evidence log |
|---|---|---|---|---|
| unit | PASSED | 0 | 715 passed in 2.34s | .work/FEAT-011/evidence/20261217T063900Z-run-unit.log |
| integration | PASSED | 0 | 51 passed, 1 warning in 2.65s | .work/FEAT-011/evidence/20261217T063905Z-run-integration.log |
| regression | PASSED | 0 | 737 passed, 4 warnings in 11.94s | .work/FEAT-011/evidence/20261217T063910Z-run-regression.log |
| acceptance FEAT-011 (including slow) | PASSED | 0 | 412 passed in 1879.48s (0:31:19) | .work/FEAT-011/evidence/20261217T064153Z-run-acceptance.log |
| verification (own gap tests), first run | FAILED | 1 | 11 failed, 44 passed. All 11 failures were bugs in my own tests (two TiedDense stacked directly so the second got width V; relative imports in the c42e7ff loader; a wrong summary assertion). | .work/FEAT-011/evidence/20261217T064130Z-verifier-verification.log |
| verification (own gap tests), after fixing my tests | PASSED | 0 | 55 passed, 1 warning in 2.86s | .work/FEAT-011/evidence/20261217T064145Z-verifier-verification.log |

Not executed: `--e2e` (no UI or workflow in this task). The acceptance run re-ran the earlier suites as slow subprocess tests and passed them. I did not run `verify-feature.sh` as a whole; I ran its suites separately through the runners.

## 4. Acceptance criteria
| ID | Method | Observed | Evidence | Status |
|---|---|---|---|---|
| AC-01 to AC-04 | tested | Locked tests pass. My gap tests agree: forward and backward match a numpy reference for ranks 2, 3 and 4 within 1e-12. The gradient matches auto, torch and central finite differences, with a Dense or LayerNorm between the layers, repeated and unused tokens, and one or two TiedDense layers, in float64. The unused-token row is nonzero. The float32 gradient dtype is kept. `tied_gradient` is None after predict, evaluate, a forward pass, a full backward pass and train_on_batch in manual, auto and manual mode. An abandoned backward does not leak into the next pass. Freezing and unfreezing between batches works. | acceptance log; verifier log 20261217T064145Z | VERIFIED |
| AC-05 | tested | Locked pass. My test loads embedding.py from `git show c42e7ff` and compares it with the current Embedding: forward and gradients are bit-identical in manual and auto mode. | same | VERIFIED |
| AC-06, AC-07 | tested | Locked pass. My test compares the default GPT (with experts) with gpt.py from c42e7ff: same layer types and names, same parameter names, logits and gradients bit-identical in both modes. The tied model has two fewer parameter tensors. `summary` prints TiedDense with 0 parameters. | same | VERIFIED |
| AC-08 | tested | Locked pass. My gap tests cover a tied GPT with experts (top-k 2), rms, sinusoidal positions, dropout (reseeded) and one layer, on numpy and torch. Manual matches auto within 1e-8, the embedding finite differences agree, and numpy matches torch. | same | VERIFIED |
| AC-09 | tested | Locked pass. My test of generate (greedy, sampling, long prompt) and of a frozen tied model in `fit` passes. | same | VERIFIED |
| AC-10 | tested | Locked pass. My tests: `tie_weights` as `np.bool_`, 0, 1, None, 'yes', 1.0 or a list raises ValueError naming it, and the next model is named normally. TiedDense with a non-Embedding source, an unbuilt source, the wrong width (both sizes in the message) or a source not in the model raises ValueError. | same | VERIFIED |
| AC-11 | tested | Locked pass. My test: save with optimizer state and load across numpy to torch and torch to numpy gives the same logits. The file holds no tieddense key. An untied target refuses the tied file and is unchanged. The shared parameter is updated exactly once per SGD step (delta equals lr times grad). | same | VERIFIED |
| AC-12 | tested | Locked pass (the example runs as a subprocess). `--tie-weights 1` exits 2 and `--help` lists the flag. | same | VERIFIED |
| AC-13 | tested | Locked pass. The docs name TiedDense, tie_weights and --tie-weights. | same | VERIFIED |
| AC-14 | tested | Locked pass. I read the diffs of the four changed locked tests (section 6). | acceptance log | VERIFIED |
| AC-15 | tested | Unit, integration and regression pass, and the slow acceptance tests ran inside the 412-test run. I did not run `tests/test_conv_pool.py` or the four-configuration unit and regression runs separately; the slow tests that do so ran inside the acceptance run. | acceptance log | VERIFIED |
| V-01 | manual | See section 6. | scratchpad output, copied below | VERIFIED |
| V-02 | reading | See section 6. | git diff | VERIFIED |

## 5. Findings
| ID | Severity | AC | Expected | Observed | Reproduction |
|---|---|---|---|---|---|
| F-01 | LOW | AC-04 | After an abandoned backward, state does not carry over. | `tied_gradient` stays set until the next `forward` (or the Embedding's backward) clears it. This is as the spec says ("Embedding.forward also clears it"). My test shows that the next pass is clean. It is only observable by someone inspecting the attribute in between. | `test_stale_state`, `test_abandoned_backward_does_not_leak_into_next_pass` in tests/verification/FEAT-011/test_gaps.py |
| F-02 | LOW | spec 4 | `build` refuses an unbuilt source. | The check reads `getattr(source, '_parameters', None) in (None, [])`, a private attribute. It works for all cases I tried, but it depends on a Layer internal. | `tests/verification/FEAT-011/test_gaps.py::test_tieddense_error_paths` (passes) |

No CRITICAL, HIGH or MEDIUM findings.

## 6. Application-level checks
V-01 (manual): `cd examples/text/shakespeare && OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MPLBACKEND=Agg ../../../.venv/bin/python shakespeare_gpt.py --tie-weights`. It ran after the full acceptance run finished, with nothing else heavy running.
- Wall time 168 s (limit 25 minutes). Exit 0.
- Load average before (`uptime`, 07:14:53): 2.39 (1 min), 8.85 (5 min), 9.88 (15 min). After (07:17:41): 5.08, 7.15, 9.04. The 5 and 15 minute figures still carry the earlier acceptance run.
- Run line: `shakespeare gpt: chars=200000 vocab=62 train_windows=22492 valid_windows=312 parameters=108160`.
- Epoch lines: 1/5 valid 2.2860 (ppl 9.84); 2/5 2.0088 (7.45); 3/5 1.8683 (6.48); 4/5 1.8231 (6.19); 5/5 1.7888 (5.98). Train loss per token 2.5614, 1.9352, 1.7007, 1.6010, 1.5406.
- Generated text: it opens "ROMEO: This no be the courful fear sously is be ...", then "First Citizen:", "CORIOLANUS:" and "SICINIUS: Nay, sir?" speeches with plausible but loosely spelled English.
- Judgement: last valid 1.7888 is below the first (2.2860), below 3.3186 and below 2.0, and 168 s is under 25 min. The figures equal the spec's trial run. Against the untied 1.7535 tying is slightly worse (reported only, as the spec requires). V-01 holds. The run went through the example directly, not through a `scripts/` runner, so it has no evidence log; the output is recorded here.

V-02: `git status --short` and `git diff c42e7ff --stat` show 15 changed tracked files, 146 insertions and 24 deletions. They are:
- three `docs/source` .rst files;
- the four re-locked `.lock` files (REFAC-004, REFAC-006, FEAT-007, FEAT-010);
- the four locked test files of section 7;
- the example;
- `layers/__init__.py`, `embedding.py` and `gpt.py`.
Nothing under `ztlearn/backend`, `ztlearn/autodiff`, `ztlearn/differentiation`, `core.py` or `decisions.py` changed. The new tests are untracked (FEAT-011 acceptance, one unit and one integration file). `.github/` is untracked and pre-existing. `CLAUDE.md` carries a short TiedDense note (line 92).
- `embedding.py`: only `tied_gradient` in `__init__`, the clearing line in `forward`, the `own + tied_gradient` lines in `backward`, and the new class.
- `gpt.py`: only the import, the signature, the bool check (before `super().__init__`), the attribute, `embedding` bound to a variable, the last `add` and the docstring.
- Example: the flag, the `tie_weights = args.tie_weights` argument and comments.
- Locked tests: REFAC-004 +3 lines; REFAC-006 +11 lines (helper and row); FEAT-007 compares `names[:15]` and `names[5:15]`; FEAT-010 changes only the one searched string. All match section 7.
- Docs: the three .rst changes name the layer, argument and flag.

## 7. Limitations
- No `--e2e` or UI.
- The V-01 run was not made through a `scripts/` runner.
- I did not run the separate four-configuration unit and regression sweeps of AC-15; I rely on the slow tests inside the acceptance run.
- I did not run my gap tests with the torch backend and the `auto` torch engine on the full GPT beyond what they cover (numpy and torch both appear in the parametrised tests).

## 8. Verdict
**PASS.** Every MANDATORY criterion is verified: 412 acceptance tests (slow ones included) pass, unit, integration and regression pass, all 18 locks hold, my 55 independent gap tests pass, and V-01 and V-02 hold. The gap tests compare the shared-matrix gradient with an independent numpy reference and finite differences, and the untied Embedding and default GPT bit for bit with c42e7ff. Only two LOW findings remain, and neither blocks.
