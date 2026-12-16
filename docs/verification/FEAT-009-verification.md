# Verification report: FEAT-009

Verdict: **PASS** (with two LOW observations)

Base `5acfb2a`, working tree. Evidence tag `verifier`, logs under `.work/FEAT-009/evidence/`.

## Runs

| Run | Result line | Log |
|---|---|---|
| Locks (REFAC-004 to REFAC-010, FEAT-001 to FEAT-009) | all 16 `lock OK` | (printed by `scripts/check-acceptance-lock.sh`) |
| Acceptance FEAT-009 (incl. 6 slow tests) | `408 passed in 1975.02s` | `20261216T145149Z-verifier-acceptance.log` |
| Unit | `694 passed` | `20261216T145513Z-verifier-unit.log` |
| Integration | `49 passed, 1 warning` | `20261216T145520Z-verifier-integration.log` |
| Regression | `716 passed, 4 warnings` | `20261216T145559Z-verifier-regression.log` |
| Verifier gap tests | `110 passed, 4 warnings` | `20261216T145430Z-verifier-verification.log` (first run: 106 passed, `20261216T145334Z-...`) |

Failed 0, skipped 0, xfail 0 in every run above. Not executed: `scripts/verify-feature.sh` and `--e2e` (it only repeats the suites above; acceptance was run directly), the manual steps of `MANUAL.md`.

## Criteria

| ID | Verdict | Basis |
|---|---|---|
| AC-01 | verified | locked tests pass; my tests check names, 2+4E parameters, ranks 2 to 4 |
| AC-02 | verified | locked tests; my independent numpy reference: E up to 12, k in {None,1,5}, ranks 2/3/4, float32/float64, both backends |
| AC-03 | verified | locked tests; mine: ties among 3 and 4 equal scores at the k-th place, integer scores in float32, both backends match a stable argsort; `gate_weights` untraced (no Variable / `requires_grad` False), a copy (zeroing it leaves gradients identical), absent from the saved file, in manual and auto mode |
| AC-04 | verified | locked tests; mine: finite differences for tanh/silu/sigmoid/relu, E=5 k=3 units=1, k=1 E=6, two stacked MoE blocks with dropout (inference) and `rms`/`layer` norm, both backends |
| AC-05 | verified | locked tests; mine: stacked 2-block model, numpy manual vs numpy auto vs torch manual vs torch auto, gradients within 1e-8 |
| AC-06 | verified | locked training tests pass; mine: frozen MoE keeps all weights while an earlier layer still moves (gradient passes through) on both backends |
| AC-07 | verified | locked tests pass; reuse and rebuild probes ok |
| AC-08 | verified | locked tests; mine: default block (layer and rms norm) and a GPT built from `git archive 5acfb2a` in a temp directory give bit-identical values, gradients, loss and parameter names, numpy and torch, float32 and float64 |
| AC-09 | verified | locked tests; mine: section 9 cases raise `ValueError` (also `True`, `2.0`, 0, `top_k` > E, class or string as `feed_forward`, wrong output shape) |
| AC-10 | verified | locked tests; mine: numpy-trained model saved with optimizer, loaded on torch and on numpy float32, predictions agree |
| AC-11 | verified | locked tests pass; docstring read, see V-02 |
| AC-12 | verified | locked tests pass; diff of the four locked files read: `test_float_type.py` and `a6common.py` only inserted lines; FEAT-006 changes limited to the two tests named in section 7; three `.lock` files changed only in hashes, timestamp, sha |
| AC-13 | verified | the 6 slow tests ran inside the 408 passed; unit, regression, integration run separately |
| V-01 | verified by reading | `git diff 5acfb2a`: block.py hunks are docstring, signature, argument checks, `self.feed_forward`, the `feed_forward` build line and the shape check in `create_parameters`; `forward` and `backward` untouched; `__init__.py` files insert lines only; no file under backend, autodiff, differentiation, FeedForward, GPT, Sequential or Layer changed; no unit test contains `skip` or `xfail` |
| V-02 | verified (optional) | docstring explains gate, `top_k`, constant kept set, forward and backward formulas, dense computation, omitted sparse dispatch and load balancing, three references with URLs |

## Findings

No CRITICAL, HIGH or MEDIUM findings.

- F-01 (LOW, observation): the shape check in `TransformerBlock.create_parameters` runs after `build_sublayer`, so a wrong-shaped layer is already marked as a sublayer of the block when the error is raised. The spec (section 15, AC-09) says a failed build leaves the block without parameters; locked tests accept this, and my probe raised `ValueError` correctly. Not tested: reusing that same layer instance afterwards.
- F-02 (LOW, observation): reusing one `MixtureOfExperts` instance in a second block raises an error from the existing `build_sublayer` check (my test prints its type and message in the log); section 9 expects this. A numpy-integer `num_experts` and `top_k` are accepted (undefined by the spec).

Production code was read for special-casing of test inputs: none found. `kept_mask` relies on `B.argsort(descending=True)`, whose stable behaviour I checked on both backends including float32.

## Not verified

- `MANUAL.md` steps and `verify-feature.sh --e2e` were not run.
- Hand-set `bptt`, sparse, or very large expert counts beyond 12; speed (no criterion).
- Sphinx HTML build of the docs (the `.rst` text was read, not built).
- Verifier notes: shell writes outside `tests/verification/` were refused, so the comparison against `5acfb2a` is done inside `tests/verification/FEAT-009/test_unchanged_vs_base.py` using a temp directory.

Gap tests: `/home/jefkine/Desktop/Projects/zeta-learn-upgrade/zeta-learn/tests/verification/FEAT-009/test_gaps.py`, `test_unchanged_vs_base.py`.
