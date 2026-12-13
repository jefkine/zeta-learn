# FEAT-001 manual acceptance steps

These criteria are not tested automatically (specification section 11). Each step gives the exact command and the expected outcome.

## V-01 Speed (MANDATORY, orchestrator measurement)

Run from the repository root, with `OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4`, numpy backend, `manual` mode, alternating the
baseline tree (commit `1682a61`, for example in a `git worktree`) and the tree under test, at least 5 alternations each:

1. `.venv/bin/python benchmarks/cnn_batch.py --backend numpy --diff manual --json <out>.json`
2. `.venv/bin/python benchmarks/rnn_batch.py --backend numpy --diff manual --json <out>.json` (and `--layer rnn`, `gru`, `lstm`)

Expected: for each benchmark, best minimum time of the tree under test <= 1.05 x best minimum time of `1682a61`.
Keep the JSON files and the commands as the evidence file.

## V-02 Scope of the change (MANDATORY, verifier reading)

1. `git diff --stat 1682a61 -- .` lists only the files of section 6 of the specification (`ztlearn/dl/layers/base.py`,
   `containers.py`, `ztlearn/dl/layers/__init__.py`, `ztlearn/dl/models/sequential.py`, `ztlearn/differentiation/tape.py`,
   `ztlearn/backend/torch_engine.py`, `docs/source/**`, `CLAUDE.md`, new unit / integration / regression tests).
2. Every other changed file has its reason in the implementation report.
3. `git diff --name-status 1682a61 -- tests | grep -v '^A'` prints nothing: no existing test file changed.

## V-03 Teaching code (OPTIONAL, verifier reading)

Read `ztlearn/dl/layers/containers.py`. Expected: `Stack` and `Residual` have class docstrings; the `Residual` docstring cites
the residual-network paper (He et al., 2015, https://arxiv.org/abs/1512.03385) and states the forward equation
`y = x + f(x)` and the backward equation `dx = g + g_chain`; the code follows the column-aligned style of `CLAUDE.md`.
Report any miss as a finding.
