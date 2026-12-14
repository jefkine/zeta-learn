# FEAT-005 manual acceptance steps

These criteria are not tested automatically.

## V-01 Speed limits (orchestrator measurement, repeated by the verifier)

Limit (section 3): `benchmarks/cnn_batch.py` and `benchmarks/rnn_batch.py`, numpy backend, `manual` mode, 4 threads, take at most
1.05 times the time at commit `699b9b8`. `Dense` is on the path of the CNN benchmark, so this limit tests the change to `Dense`.
Measured as the best minimum of at least 10 alternating rounds, started only when the 1-minute load average is below 1.0 and no test run
is in progress; the load average is recorded.

1. Check out `699b9b8` in a separate worktree (`git worktree add <dir> 699b9b8`) and the FEAT-005 tree in the main one.
2. Check `uptime`: the 1-minute load average must be below 1.0 and no test run in progress. Record it before and after each round.
3. In each tree, with `OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4`, run alternately (baseline, task, baseline, task, ...), at least 10 rounds each:
   - `.venv/bin/python benchmarks/cnn_batch.py --backend numpy --diff manual --json <dir>/cnn_<tree>_<n>.json`
   - `.venv/bin/python benchmarks/rnn_batch.py --layer rnn --backend numpy --diff manual --json <dir>/rnn_<tree>_<n>.json`
     (and `--layer gru`, `--layer lstm`)
4. For each benchmark take the best (minimum) time of the task tree and of the baseline.
5. Pass when, for every benchmark, best(task) / best(baseline) <= 1.05. Keep the JSON files and the load averages as the evidence and cite their paths.

## V-02 Changes confined to the files of section 6 (verifier reading)

1. `git diff --stat 699b9b8` lists only: `ztlearn/dl/layers/core.py`, new files under `ztlearn/dl/layers/attention/`,
   `ztlearn/dl/layers/__init__.py`, `.rst` files under `docs/source/`, `CLAUDE.md`, `tests/unit/NUMPY_ONLY.md`, new files under `tests/unit/`,
   `tests/integration/`, `tests/regression/`, `tests/acceptance/FEAT-005/`, the spec and its lock, and the two files of section 7 (plus any
   file that the human approved when the search of section 7 was reported). Any other file needs a reason in the implementation report.
2. `git diff 699b9b8 -- ztlearn/dl/layers/core.py` shows changes only inside `class Dense` (AC-14 checks the other statements by digest).
3. `git diff 699b9b8 -- tests/acceptance/REFAC-004 tests/acceptance/REFAC-006` shows only added lines (3 per file, naming FEAT-005), nothing else.
4. `git diff --name-status 699b9b8 -- tests` shows only `A` entries plus the two `M` entries of section 7 (and `tests/unit/NUMPY_ONLY.md`).
5. `git diff 699b9b8 -- ztlearn/backend ztlearn/autodiff ztlearn/differentiation` is empty.
6. No file under `tests/unit/` contains the text `skip` or `xfail`.

## V-03 Docstrings (OPTIONAL, verifier reading)

Read the class docstrings of `Attention` and `MultiHeadAttention` and check that:

1. they give the equations of section 4: `Q, K, V` from the three projections, `S = Q K^T / sqrt(d)`, `A` the softmax over the last axis taken
   over the allowed positions only, `y = A V`; for the multi-head layer the split of the features into `h` heads of size `d`
   (head `k` uses features `k * d` to `(k + 1) * d - 1`), the joining of the heads and the output projection,
2. they explain the causal mask (position `i` attends to positions `j <= i`, masked weights are exactly 0, no later input affects an earlier output),
3. they state the shapes: input `(N, T, D)`, `attention_weights` `(N, T, T)` or `(N, h, T, T)`, the sublayer and parameter names, and that any
   sequence length from 1 is accepted,
4. they cite Vaswani et al. 2017, "Attention Is All You Need" (arXiv 1706.03762), with a URL (the URL itself is tested by AC-14).

## Visual / reading check of the docs page (not part of AC-14's automatic checks)

`cd docs && make html`, open the page for `ztlearn.dl.layers.attention` and check that it renders and is reachable from the
`ztlearn.dl.layers` page.
