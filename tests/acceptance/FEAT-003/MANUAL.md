# FEAT-003 manual acceptance steps

These criteria are not tested automatically.

## V-01 Speed limits (orchestrator measurement)

Limit (section 3): `benchmarks/cnn_batch.py` and `benchmarks/rnn_batch.py`, numpy backend, `manual` mode, 4 threads, take at most
1.05 times the time at commit `97c1770`.

1. Check out `97c1770` in a separate worktree (`git worktree add <dir> 97c1770`) and the FEAT-003 tree in the main one.
2. In each, with `OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4`, run alternately (baseline, task, baseline, task, ...), at least 5 runs each:
   - `.venv/bin/python benchmarks/cnn_batch.py --backend numpy --diff manual --json <dir>/cnn_<tree>_<n>.json`
   - `.venv/bin/python benchmarks/rnn_batch.py --layer rnn --backend numpy --diff manual --json <dir>/rnn_<tree>_<n>.json`
     (and `--layer gru`, `--layer lstm`)
3. For each benchmark take the best (minimum) time of the task tree and of the baseline.
4. Pass when, for every benchmark, best(task) / best(baseline) <= 1.05. Keep the JSON files as the evidence and cite their paths.

## V-02 Changes confined to the files of section 6 (verifier reading)

1. `git diff --stat 97c1770` lists only: `ztlearn/activations.py`, `ztlearn/dl/layers/normalization.py`, `ztlearn/dl/layers/__init__.py`,
   `.rst` files under `docs/source/`, `CLAUDE.md` (only if a stated fact became wrong), `tests/unit/NUMPY_ONLY.md`, new files under
   `tests/unit/`, `tests/integration/`, `tests/regression/`, `tests/acceptance/FEAT-003/`, the spec and its lock, and the four files of
   section 7. Any other library file needs a reason in the implementation report.
2. `git diff 97c1770 -- tests/acceptance/REFAC-004 tests/acceptance/REFAC-006 tests/acceptance/REFAC-008` shows only added lines, except two
   lines of `REFAC-006/test_components.py` that gain `, 'gelu', 'silu', 'swish'` at their end (the parametrised list and the guard's set).
3. `git diff --name-status 97c1770 -- tests` shows only `A` entries plus the four `M` entries of section 7 (and `tests/unit/NUMPY_ONLY.md`).
4. `git diff 97c1770 -- ztlearn/backend ztlearn/autodiff` is empty.
5. No file under `tests/unit/` contains the text `skip` or `xfail`.

## V-03 Docstrings (OPTIONAL, verifier reading)

For each of `GELU`, `SiLU`, `LayerNormalization`, `RMSNorm` read the class docstring and check that:

1. it gives the equation of section 4 (for GELU `x * Phi(x)` with `Phi(x) = (1 + erf(x / sqrt(2))) / 2`; for SiLU `x * sigmoid(x)`; for the two
   layers the mean / variance or mean-square, the eps and the gain (and bias)),
2. it cites the paper: Hendrycks and Gimpel 2016 (GELU), Elfwing et al. 2017 or Ramachandran et al. 2017 (SiLU / swish), Ba et al. 2016
   (LayerNormalization), Zhang and Sennrich 2019 (RMSNorm),
3. the reference has a URL (the URL itself is tested by AC-12).
