# FEAT-004 manual acceptance steps

These criteria are not tested automatically.

## V-01 Speed limits (orchestrator measurement, repeated by the verifier)

Limit (section 3): `benchmarks/cnn_batch.py` and `benchmarks/rnn_batch.py`, numpy backend, `manual` mode, 4 threads, take at most
1.05 times the time at commit `30df9ec`. Measured as the best minimum of at least 10 alternating rounds with no other job running on the
machine; the load average is recorded with the files.

1. Check out `30df9ec` in a separate worktree (`git worktree add <dir> 30df9ec`) and the FEAT-004 tree in the main one.
2. In each, with `OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4`, run alternately (baseline, task, baseline, task, ...), at least 10 rounds each,
   and record `uptime` (load average) before and after each round:
   - `.venv/bin/python benchmarks/cnn_batch.py --backend numpy --diff manual --json <dir>/cnn_<tree>_<n>.json`
   - `.venv/bin/python benchmarks/rnn_batch.py --layer rnn --backend numpy --diff manual --json <dir>/rnn_<tree>_<n>.json`
     (and `--layer gru`, `--layer lstm`)
3. For each benchmark take the best (minimum) time of the task tree and of the baseline.
4. Pass when, for every benchmark, best(task) / best(baseline) <= 1.05. Keep the JSON files and the load averages as the evidence and cite their paths.

## V-02 Changes confined to the files of section 6 (verifier reading)

1. `git diff --stat 30df9ec` lists only: `ztlearn/objectives.py`, `ztlearn/dl/models/trainer.py`, `.rst` files under `docs/source/`,
   `CLAUDE.md` (only the sentences on labels and objectives), `tests/unit/NUMPY_ONLY.md`, new files under `tests/unit/`,
   `tests/integration/`, `tests/regression/`, `tests/acceptance/FEAT-004/`, the spec and its lock, and the three files of section 7
   (plus any file that the human approved when the search of section 7 was reported). Any other library file needs a reason in the
   implementation report.
2. `git diff 30df9ec -- tests/acceptance/REFAC-004 tests/acceptance/REFAC-006 tests/acceptance/REFAC-008` shows only added lines (three
   per file, each naming FEAT-004), and nothing else.
3. `git diff --name-status 30df9ec -- tests` shows only `A` entries plus the `M` entries of section 7 (and `tests/unit/NUMPY_ONLY.md`).
4. `git diff 30df9ec -- ztlearn/backend ztlearn/autodiff ztlearn/differentiation` is empty.
5. No file under `tests/unit/` contains the text `skip` or `xfail`.

## V-03 Docstring (OPTIONAL, verifier reading)

Read the class docstring of `SparseCategoricalCrossEntropy` and check that:

1. it gives the equations of section 4: `log p = z - logsumexp(z)` (row maximum taken out), the loss as the mean over the batch of the
   sum over the other axes of `-log p[..., y]`, the derivative `(softmax(z) - onehot(y)) / N`, and the accuracy,
2. it says that the inputs are logits, that the model must not end in a softmax (and that `predict` returns logits), and that the labels
   are integers in `[0, C)`,
3. it states the reduction: for `(N, T, C)` logits the loss is the mean over sequences of the summed token losses, `T` times the per-token
   mean,
4. it cites a reference with a URL (the URL itself is tested by AC-14).
