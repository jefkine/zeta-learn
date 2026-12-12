# Verification report: REFAC-003

Verdict: **CONDITIONAL PASS**

Lock: `scripts/check-acceptance-lock.sh REFAC-003` printed "lock OK (15 files)".

## Evidence (tag `verifier`)
- acceptance: 514 passed. Log `.work/REFAC-003/evidence/20261212T103738Z-verifier-acceptance.log`
- verification (tests/verification/REFAC-003/test_gaps.py): 9 passed. Log `.work/REFAC-003/evidence/20261212T103852Z-verifier-verification.log`
- unit: 230 passed. Log `.work/REFAC-003/evidence/20261212T103852Z-verifier-unit.log`
- regression: 230 passed. Log `.work/REFAC-003/evidence/20261212T103853Z-verifier-regression.log`
- integration: NOT_EXECUTED (no test files).
- Manual runs: `tests/test_conv_pool.py` 32 passed; `benchmarks/cnn_batch.py --size 8 --repeats 2 --warmup 1 -W error::RuntimeWarning` exit 0 (median 76.6 ms); `ZTLEARN_BACKEND=nope` import raises ValueError naming `numpy`.

## Criteria
AC-01 to AC-23: verified by the locked acceptance suite (all passed, none skipped except one env-conditional skip guard in test_selection_and_surface.py, which did not fire).
V-01 (read): grep of `ztlearn/` outside backend/datasets/plot_utils found no augmented assignment or subscript write on arrays. The only hits are on strings, ints and dicts. Verified.
V-02 (read): numpy_backend conv and pool use slice-based im2col/col2im and `_window_slices`. They use no integer-array indexing. Verified. Embedding uses indexing, which the spec allows.
V-03: `git diff cd5a1c6 --stat` on tests/unit, tests/test_conv_pool.py and tests/acceptance/REFAC-002 is empty. Verified. The new unit test files are untracked additions.
V-04: `__getattr__` in `backend/__init__.py` resolves only names in `__all__` that don't start with `_`. No module export was found, and my test_no_escape_hatch passed. Verified.

## Findings
- F-01 (LOW): the benchmark comparison against `cd5a1c6` (the 15% rule, section 3) was not run, because I may not check out the old tree. The orchestrator has to record it. NOT VERIFIED.
- F-02 (LOW): the spec's "does Python-scalar hyperparameter rule" is tested only for learning rates and decay. Regularizer weights are float() cast (read in the diff), which is OK.
- F-03 (LOW): `sequential.py` summary reads `parameter.value.size` (an attribute). This is harmless but outside rule 4's letter. AC-14 does not flag it.
- F-04 (INFO): the integration suite is NOT_EXECUTED, so verify-feature reports INCOMPLETE. The spec defines no integration tests.
- F-05 (INFO): `tests/verification/REFAC-003/test_gaps.py` already existed before I started (timestamp 10:33). Its author is unknown to me. I read it and it asserts meaningful behaviour.

No CRITICAL or HIGH findings. The long examples remain not executed.
