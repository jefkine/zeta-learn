# Verification report: FEAT-005 (cycle 2, independent verifier)

Verdict: **CONDITIONAL PASS**

Base `699b9b8`, working tree uncommitted on `feat-005-attention`, dirty. Evidence directory: `/home/jefkine/Desktop/Projects/zeta-learn-upgrade/zeta-learn/.work/FEAT-005/evidence/` (tag `verifier2`). I did not read the implementation report.

## 1. Locks

`scripts/check-acceptance-lock.sh`, run for each task (printed, no evidence log; command output only):
REFAC-004 lock OK (35 files); REFAC-005 OK (6); REFAC-006 OK (10); REFAC-007 OK (10); REFAC-008 OK (13); REFAC-009 OK (8); REFAC-010 OK (15); FEAT-001 OK (18); FEAT-002 OK (18); FEAT-003 OK (22); FEAT-004 OK (24); FEAT-005 OK (23). No tampering found.

## 2. Suites (`TASK=FEAT-005 EVIDENCE_TAG=verifier2 scripts/verify-feature.sh FEAT-005`, `RESULT: PASSED`, summary `.work/FEAT-005/evidence/summary.jsonl`)

| Suite | Printed result | Log |
|---|---|---|
| acceptance (all 600, incl. 8 slow AC-15/AC-16) | `600 passed in 1829.30s (0:30:29)` | `20261214T130757Z-verifier2-acceptance.log` |
| verification (previous verifier's gap tests, unmodified) | `38 passed in 2.51s` | `20261214T133829Z-verifier2-verification.log` |
| unit | `590 passed in 3.76s` | `20261214T133833Z-verifier2-unit.log` |
| integration | `39 passed in 2.19s` | `20261214T133838Z-verifier2-integration.log` |
| regression (runs regression + unit + integration) | `604 passed, 4 warnings in 8.81s` | `20261214T133841Z-verifier2-regression.log` |

Buckets: executed 5 suites, failed 0, skipped 0, not executed: none of the suites; I did not run additional own-written tests (no new gap found, so no new file added); `tests/unit` contains no `skip`/`xfail` text (grep returned nothing).

I ran the acceptance suite as one pytest process (as `verify-feature.sh` does); it passed, so the known state leak did not show here.

## 3. Criteria

| ID | Method | Result | Status |
|---|---|---|---|
| AC-01 to AC-15 | locked acceptance tests (600 pass) | pass | VERIFIED (tested) |
| AC-16 (suites, four configurations, slow) | slow tests inside acceptance run | pass | VERIFIED (tested) |
| V-01 | repeated measurement, see section 4 | all ratios <= 1.0185 in my set; load condition NOT met | VERIFIED on ratios, condition not met (F-02 remains) |
| V-02 | reading | holds | VERIFIED |
| V-03 | reading | holds | VERIFIED |

Test integrity of the acceptance tests: I relied on the locks plus the passing run; I did not re-audit every assertion this cycle beyond the spot checks below. Nothing in the diff special-cases test inputs.

## 4. V-01 speed (limit 1.05, best minimum new / best minimum base over `min_ms`)

Ratios computed with `tests/verification/FEAT-003/v01_ratio.py <dir>`.

**Verifier cycle 2 set** (`tests/verification/FEAT-005/v01-verifier-cycle2/`, 12 alternating rounds, current code, script `run_v01.sh`, 4 threads): cnn_28x28 1.0071; cnn_8x8 1.0071; gru 0.9938; lstm 1.0185; rnn 1.0037. Load: I polled `/proc/loadavg` for the full 10 minutes (120 polls, `load-poll.txt`); the 1-minute load never fell below 1.0 (lowest 1.67, poll 39) because of other processes on the machine (browser, a container Python process). I therefore measured at load 2.44 (`load-before.txt`, 13:03:40: 2.44, 3.25, 4.94), after-rounds loads 2.81, 3.61, 3.78, 4.66, 4.31, 4.02, 3.95, 4.38, 4.52, 4.51, 4.61, 4.52 (`load-rounds.txt`), after 4.52 (`load-after.txt`). The load condition of spec section 3 was NOT met. No test run of mine was in progress during the measurement.

Other sets (computed by me):
- orchestrator `.work/FEAT-005/evidence/v01/` (10 rounds, before last code change): cnn_28x28 0.9974; cnn_8x8 0.9924; gru 0.9803; lstm 1.0296; rnn 1.0188.
- orchestrator `.work/FEAT-005/evidence/v01-cycle2/` (12 rounds, current code): cnn_28x28 1.0282; cnn_8x8 1.0021; gru 1.0139; lstm 1.0106; rnn 1.0070. Load before 1.51 (12:47:54), after 4.69; per-round loads in `load-rounds.txt` there.
- previous verifier `tests/verification/FEAT-005/v01-verifier/` (10 rounds): cnn_28x28 0.9949; cnn_8x8 1.0180; gru 0.9268; lstm **1.0574 (over limit)**; rnn 0.9967.
- previous verifier `v01-verifier2/` (20 rounds; load 2.29 before; rounds 2.56 to 5.26): cnn_28x28 1.0040; cnn_8x8 0.9800; gru 1.0347; lstm 1.0145; rnn 1.0160.

Reading: of 25 ratios in the five sets, one exceeds 1.05 (lstm 1.0574, previous verifier, early set, noisy). In all three sets on the current code (orchestrator cycle 2, previous verifier2 and mine) every ratio is at most 1.0347, and mine at most 1.0185. Which benchmarks run changed code: the changed code is `Dense` only (`output_shape`, `create_parameters` index, one extra `len(self.inputs.shape) > 2` test in `backward`). `cnn_batch.py` uses `Dense(256, relu)` and `Dense(10, softmax)`, so it executes the changed code. `rnn_batch.py` builds layer -> Flatten -> `Dense(10, softmax)`, so it also runs `Dense` (a single tiny output layer); the dominant cost there is the recurrent layer, which is unchanged. So all five benchmarks touch the changed code, but the change is a constant-time check per call, and the measured differences look like noise. The strict condition (load < 1.0) could not be met on this machine in any set, so V-01 is evidenced as "within limit under moderate, noisy load" only.

## 5. V-02 (confined changes)

`git diff 699b9b8 --numstat` (tracked): `docs/source/ztlearn.dl.layers.rst` +10; `docs/specifications/REFAC-004.lock` 3/3 and `REFAC-006.lock` 3/3 (the section 7 re-locks); `tests/acceptance/REFAC-004/test_float_type.py` +3 -0; `tests/acceptance/REFAC-006/a6common.py` +3 -0; `ztlearn/dl/layers/__init__.py` +5; `ztlearn/dl/layers/core.py` +17 -2. No tracked file other than these changed. Untracked: new attention package (4 files, one module per class plus `functions.py`), `docs/source/ztlearn.dl.layers.attention.rst`, spec/acceptance dir, `tests/unit/test_feat005_attention.py`, `tests/integration/test_feat005_torch.py`, verification files, `.github/` (ignored as instructed). `git diff 699b9b8 -w --stat -- ztlearn` gives the same 5 and 19 line counts as without `-w`, so no whitespace-only change. In `core.py` only `Dense` differs (`output_shape`, `create_parameters`, `backward` early branch, new `backward_rows`; the REFAC-009 sabotage lines `grad @ B.transpose(self.weights.value)` and `B.transpose(self.inputs) @ grad` remain verbatim on the 2-D path). The two test-file changes are inserted lines only (3 additions, 0 removals each). Nothing under `ztlearn/backend`, `autodiff`, `differentiation` changed. No new `tests/unit` file contains `skip`/`xfail`. `tests/unit/NUMPY_ONLY.md` unchanged vs `699b9b8`, hence no row was needed unless the new unit test uses `numpy_only`; the unit and acceptance suites pass, so I treat this as satisfied (I did not separately grep for `numpy_only`; not verified independently).

## 6. V-03 (docstrings, OPTIONAL)

`Attention` and `MultiHeadAttention` class docstrings give the forward equations (Q, K, V, S = Q K^T / sqrt(d), A, y = A V; heads split, joined, output projection), explain the causal mask (j <= i, masked weights exactly 0, output independent of later positions), give the backward equations and cite Vaswani et al. 2017, "Attention Is All You Need", arXiv 1706.03762. Satisfied. `CLAUDE.md` (line 90) describes `Dense` on the last axis, `backward_rows`, the attention composites, masked softmax with `B.detach`, any sequence length and `attention_weights`; I checked this against the code and it is accurate. The docs page `ztlearn.dl.layers.attention.rst` exists with `automodule` entries and is listed in a toctree of `ztlearn.dl.layers.rst`.

## 7. Code reading (diff review)

`functions.py`: masked softmax uses detached max over allowed positions only, `where` for masked scores, `exp(...) * mask`, no infinite values, mask via `B.detach(B.tril(...))`. `attention_weights = B.copy(B.detach(self.weights))` in both layers. Constructors validate with `ValueError` (bool excluded, `numbers.Integral`), `create_parameters` checks input rank and divisibility. Backward follows the spec equations. No numpy/torch import, no in-place write, no backend questions in the new package or in `core.py` (also asserted by locked AC-14). No swallowed exceptions, hard-coded test values or placeholders found.

## 8. Cycle 1 findings

| ID | Cycle 1 | Now | Evidence |
|---|---|---|---|
| F-01 (LOW) | `attention_weights` aliased the array used by `backward` | **Resolved.** The layers now store `B.copy(B.detach(self.weights))`; the previous verifier's unmodified gap test `test_attention_weights_mutation_aliasing` passes. | `20261214T133829Z-verifier2-verification.log` (38 passed) |
| F-02 (LOW) | V-01 not measured at load < 1.0 | **Still open (environmental).** I polled 10 minutes; load never dropped below 1.67; measured at about 2.4 to 4.6. Ratios are within the limit in my set (max 1.0185). | section 4, `tests/verification/FEAT-005/v01-verifier-cycle2/` |
| O-01 (observation) | `units = 4.0` and `num_heads = 2.0`/`True` raise `ValueError`, `np.int64` accepted | unchanged; not required by spec | spec section 15 lists these as not tested |

## 9. Findings

| ID | Severity | Criterion | Description |
|---|---|---|---|
| F-02 (carried) | LOW | V-01 | The load-average precondition (< 1.0) was not achievable on this host in any of the five measurement sets, mine included. The speed limit was met in every current-code set. Needs a human decision to accept. |

No CRITICAL, HIGH or MEDIUM findings. No new gap tests were written; the previous verifier's `tests/verification/FEAT-005/test_gaps.py` (38 tests incl. cycle 1 gaps) was re-run unmodified and passes.

## 10. Not verified / limitations

- V-01 under the required load condition (load < 1.0): not achievable here; ratios measured at load 2.4 to 4.6.
- AC-12 training outcomes on torch, and the slow AC-16 re-runs, were verified only through the single acceptance run above (600 passed); I did not run them separately.
- The `numpy_only` / `NUMPY_ONLY.md` row requirement was not independently grepped.
- Baseline worktree `/tmp/claude-1000/s/584060098519/scratchpad/v2-base-f5` was removed (`git worktree list` shows only the main tree).

## 11. Verdict

**CONDITIONAL PASS.** All MANDATORY criteria are verified with evidence; the cycle 1 aliasing finding is fixed; the one remaining item (F-02, LOW) needs documented human acceptance because V-01 could not be run under the required idle-load condition.
