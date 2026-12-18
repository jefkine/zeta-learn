# Independent verification: FEAT-014

| Field | Value |
|---|---|
| Verifier | independent-verifier (fresh context) |
| Date | 2026-12-18 |
| Git SHA / dirty | 6b848b0 / dirty (work uncommitted) |
| Diff base | 6b848b0 |
| Inputs used | verifier-brief.md, spec, codebase. **Not** the implementer report. |

## 1. Independently derived expectations
Written from the spec before the diff was read. Per criterion: CrossAttention equals a numpy formula (Q from x, K and V from context, softmax over S, join, output) for T != S, S = 1, T = 1, C != D, 1/2/many heads, other lengths than at build; gradients equal central finite differences for x, context and all 8 parameters, and `auto` and torch agree with numpy manual; DecoderBlock equals the three lines of section 4 for both normalizations, causal on and off, units given and default, dropout inference; causality in x and full context dependence; the same context into two blocks sums to the FD gradient; frozen layer still returns the pair; rebuild gives new parameters and clears the weights; each section 9 error with its content, and the layer still usable after a refused call; existing layers unchanged against 6b848b0; nothing outside the section 6 files changed.

## 2. Acceptance-lock and test-audit results
- Lock check: `scripts/check-acceptance-lock.sh` printed "lock OK" for all 21 suites (REFAC-004 to REFAC-010, FEAT-001 to FEAT-014; FEAT-014: 22 files). No tampering. The REFAC-004, REFAC-006 and FEAT-012 locks differ from HEAD in the working tree, as expected from the approved re-lock (D5, D6).
- Criteria with no real assertion: none found. The acceptance suite (380 tests) covers every AC-01 to AC-12 in separate files; I did not rewrite it, I audited by independent re-derivation (my own numpy formulation, section 3, agrees with the implementation).
- Vacuous / skipped / xfail tests found: none in `tests/unit/test_feat014_cross_attention.py` (grep for `skip` and `xfail`). No acceptance test was edited.
- Note: the FEAT-012 export test was loosened from "exactly equal" to "no stored name removed" (approved as D6, diff shown in section 7 of the spec). Confirmed as the only change in that file.
- Eval and formal criteria: none in this task.

## 3. Execution evidence
| Suite | Status | Exit | Counts as printed | Evidence log |
|---|---|---|---|---|
| acceptance FEAT-014 (full, incl. slow AC-12 tests that re-run all earlier suites) | PASSED | 0 | `380 passed in 2478.35s (0:41:18)` | `.work/FEAT-014/evidence/20261218T021309Z-verifier-acceptance.log` |
| verification (my gap tests, 2 files) | PASSED | 0 | `53 passed in 5.92s` | `.work/FEAT-014/evidence/20261218T025633Z-verifier-verification.log` |
| verification (earlier run of same, one failure of my own test, fixed) | FAILED | 1 | `1 failed, 52 passed` (my test used a nonexistent `B.__all__`; test-side error) | `.work/FEAT-014/evidence/20261218T025620Z-verifier-verification.log` |
| unit | PASSED | 0 | `804 passed in 3.92s` | `.work/FEAT-014/evidence/20261218T025644Z-verifier-unit.log` |
| integration | PASSED | 0 | `72 passed, 1 warning in 3.39s` | `.work/FEAT-014/evidence/20261218T025650Z-verifier-integration.log` |
| regression (unit + integration + regression) | PASSED | 0 | `826 passed, 4 warnings in 13.10s` | `.work/FEAT-014/evidence/20261218T025656Z-verifier-regression.log` |

Buckets: generated 53 gap tests (tests/verification/FEAT-014/test_gaps.py, a draft from the interrupted verifier that I reviewed, kept and extended, and test_gaps2.py written by me); executed all; passed 53 (final run); failed 0 in final run (1 in the intermediate run, my test bug); skipped 0; not executed: `scripts/verify-feature.sh` as a whole (I ran the acceptance, unit, integration and regression scripts individually instead, to avoid repeating the 41 minute run), `--e2e` (no UI), `tests/test_conv_pool.py` separately (only through the acceptance AC-12 test that the 380 includes), docs build (Sphinx not installed in the venv); manually verified: V-01; not verified: rendered `.rst` pages.

## 4. Acceptance criteria
| ID | Method | Expected | Observed | Evidence | Status |
|---|---|---|---|---|---|
| AC-01 | tested | Interface, sublayer order and names, no own parameter, shapes, None before first pass | Acceptance passes; my `test_no_own_parameters_names_and_order` checks names/order incl. dropout_1..3, `key/weights` shape (C, D), `input_shape`/`output_shape` | acceptance log; verification log | VERIFIED |
| AC-02 | tested | Forward equals numpy formula 1e-10, float32 within 1e-4 and float32 | My independent numpy reference (5 shapes incl. S=1, T=1, C != D, 8 heads, other lengths than build) matches on numpy and torch; float32 dtype checked | verification log | VERIFIED |
| AC-03 | tested | FD (1e-6 relative) for x, context, 8 params; auto and torch within 1e-9 | My FD at 5 sizes/head counts on both backends; numpy tape and torch autograd and torch manual agree with numpy manual within 1e-9 | verification log | VERIFIED |
| AC-04 | tested | Block equals 3 lines and a numpy formula, both norms, dropout inference, causality, context dependence | My independent whole-block formula (layer and rms, causal on and off, units 10/7/default) within 1e-10; causality and every-context-position dependence checked | verification log | VERIFIED |
| AC-05 | tested | Block gradients FD; dropout training manual equals auto from same seed | FD on 4 block configs, numpy manual vs tape vs torch manual within 1e-9, torch autograd vs numpy manual (rms) within 1e-9; dropout 0.3 manual vs auto same seed within 1e-9 | verification log | VERIFIED |
| AC-06 | tested | Composite trains in both modes both backends, first-step gradients agree, shared context sums to FD, save/load equal, no traced value left | My own encoder+decoder composite (TransformerBlock + DecoderBlock with dropout) with `fit`, loss lower, 4 configs, save/load equal outputs, scan finds no traced values or stored input pair; first-step gradients manual vs auto within 1e-9 on both backends; two-block shared-context FD | verification log | VERIFIED |
| AC-07 | tested | trainable False: no grads, pair returned; rebuild gives new parameters, clears weights | Checked on DecoderBlock | verification log | VERIFIED |
| AC-08 | tested | Every section 9 error | Constructors (bad num_heads incl. bool/float/str/None, dropout, causal, normalization, units, activation), build with 8 malformed shapes (message names (T, D), (S, C), layer left without parameters), heads not dividing, Sequential.add refusal (model still usable afterwards), 9 bad forward inputs, batch mismatch (both sizes), usable after error | verification log | VERIFIED |
| AC-09 | tested | Five files byte-identical, outputs equal 6b848b0, backend `__all__` unchanged | Locked test passes; I also compared MultiHeadAttention, TransformerBlock and GPT forward/backward/parameter gradients bit-for-bit (`array_equal`) between a `git archive` of 6b848b0 in a temp folder and the working tree; git diff shows no change to models, backend, autodiff, differentiation, base.py, containers.py, functions.py, multihead.py, block.py | acceptance log; verification log | VERIFIED |
| AC-10 | tested | Static rules, docstrings, `.rst` | Locked test passes; code reading found no augmented/subscript assignment or `add_parameter` in the two files | acceptance log | VERIFIED (rendering not built, see L-02) |
| AC-11 | tested | Locked-test edits are insert-only / confined | `git diff 6b848b0` on REFAC-004 and REFAC-006 files: 0 removed lines; FEAT-012: only the named test changed; locked tests pass | acceptance log | VERIFIED |
| AC-12 | tested | Suites pass in four configs; FEAT-013 passes in default config | The 380 passed include the six slow tests, which chain through FEAT-013 down to REFAC-004; unit, integration, regression also pass | acceptance log; unit, integration, regression logs | VERIFIED |
| V-01 | manual reading | Only section 6 files changed | `git status` / `git diff 6b848b0`: changed tracked files are the three `__init__.py`, two `.rst`, REFAC-004/006/FEAT-012 locked tests and their three locks; new: cross.py, decoder.py, FEAT-014 spec/lock/tests, unit and integration tests. No change under models, Trainer, backend, autodiff, differentiation, base, containers, functions, multihead, block, tests/unit existing files. `.github/` untracked and out of scope. `CLAUDE.md` unchanged (see L-01). Layers hold no input-pair attribute; weights kept for inspection are `B.copy(B.detach(...))`; `cross.py` uses `attend`/`attend_backward`; `decoder.py` uses only `build_sublayer`. | git commands, reading | VERIFIED, with L-01 |

## 5. Findings
| ID | Severity | AC | Expected | Observed | Reproduction |
|---|---|---|---|---|---|
| L-01 | LOW | FR-06 / section 6 | `CLAUDE.md` is listed as a changed file; it should describe the two-input convention, `CrossAttention` and `DecoderBlock` | `CLAUDE.md` has no note on them (it is in `.git/info/exclude` and a hook refused the edit; known to the human) | `grep -n "CrossAttention" CLAUDE.md` finds nothing |
| L-02 | LOW | AC-10 | Docs build and read well | Sphinx is not installed in `.venv`, so `make html` was not run; only the `.rst` text was read (it names the classes, the pair, `cross_attention_weights`, two-input convention and that Sequential/Stack/Residual refuse it) | `.venv/bin/python -c "import sphinx"` fails |
| L-03 | LOW (info) | AC-11 | Test loosened with approval | FEAT-012 export test changed from exact equality to "no stored name removed" (approved D6) | `git diff 6b848b0 -- tests/acceptance/FEAT-012/test_static_docs.py` |

No CRITICAL, HIGH or MEDIUM findings. I tried but did not find a break in: S=1, T=1, C != D, many heads, float32, torch/auto agreement, dropout, causal False, shared context, frozen, rebuild, error paths and state after errors, existing layers bit-identity.

## 6. Application-level checks
No application or UI exists for this task (library layers only). The real layers were exercised end to end by training a composite model with `fit`, saving and loading weights, in both modes and on both backends (verification log above).

## 7. Limitations
- Docs not built (no Sphinx).
- `verify-feature.sh` was not run as one command; its components were run separately.
- A draft test file from an interrupted verifier was reviewed and kept; its logs (dated 20261217) were not relied on.
- The gap tests use float64 FD at small sizes, not large ones.

## 8. Verdict
**CONDITIONAL PASS.** Every MANDATORY criterion (AC-01 to AC-12, V-01) is verified with evidence: the full locked acceptance run printed `380 passed`, all 21 acceptance locks hold, my independent numpy formulations and finite differences agree with the implementation on both backends and both modes, existing layers and GPT are bit-identical to 6b848b0, and unit, integration and regression suites pass. Remaining items are LOW: the missing `CLAUDE.md` note (L-01) and the unbuilt docs (L-02), which need documented human acceptance.
