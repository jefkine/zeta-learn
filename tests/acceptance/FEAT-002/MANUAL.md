# FEAT-002 manual acceptance steps

These criteria are not tested automatically.

## V-01 Speed limits (orchestrator measurement)

Limit (section 3): `benchmarks/cnn_batch.py` and `benchmarks/rnn_batch.py`, numpy backend, `manual` mode, 4 threads, take at most
1.05 times the time at commit `cf4503e`.

1. Check out `cf4503e` in a separate worktree (`git worktree add <dir> cf4503e`) and the FEAT-002 tree in the main one.
2. In each, with `OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4`, run alternately (baseline, task, baseline, task, ...), at least 5 runs each:
   - `.venv/bin/python benchmarks/cnn_batch.py --backend numpy --diff manual --json <dir>/cnn_<tree>_<n>.json`
   - `.venv/bin/python benchmarks/rnn_batch.py --layer rnn --backend numpy --diff manual --json <dir>/rnn_<tree>_<n>.json`
     (and `--layer gru`, `--layer lstm`)
3. For each benchmark take the best (minimum) time of the task tree and of the baseline.
4. Pass when, for every benchmark, best(task) / best(baseline) <= 1.05. Keep the JSON files as the evidence and cite their paths.

## V-02 Changes confined to the files of section 6 (verifier reading)

1. `git diff --stat cf4503e` lists only: `ztlearn/backend/numpy_backend.py`, `ztlearn/backend/torch_backend.py`, `ztlearn/autodiff/rules.py`,
   `docs/source/backend.rst`, `CLAUDE.md` (only if a stated fact became wrong), new files under `tests/unit/`, `tests/integration/`,
   `tests/regression/`, `tests/acceptance/FEAT-002/`, the spec and its lock, and the three files of section 7. Any other library file needs a
   reason in the implementation report.
2. `git diff cf4503e -- tests/acceptance/REFAC-008/test_functions.py` only adds lines (cases for the seven functions, no change to the
   existing cases, nothing added to `EXCLUDED`).
3. `git diff cf4503e -- tests/acceptance/REFAC-010/test_static_docs.py tests/acceptance/FEAT-001/test_static_docs.py` changes only the
   docstring and the body of the list test (`test_ac12_backend_all_lists_are_unchanged`, `test_ac15_backend_all_lists_are_unchanged`) as
   section 7 says; the stored JSON files are not changed.
4. No existing test file other than those three changed (`git diff --name-status cf4503e -- tests` shows only `A` entries plus those three `M`).
5. Library code outside `ztlearn/backend/` and `ztlearn/autodiff/rules.py` does not use the new functions (`grep -rnE "B\.(sin|cos|erf|tril|cumsum|take_along_axis|argsort)" ztlearn`).
6. No file under `tests/unit/` contains the text `skip` or `xfail`.
