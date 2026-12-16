# FEAT-006 manual acceptance steps

These criteria are not tested automatically. No criterion of this task is `formal` or `eval`.

## V-01 Changes confined to the files of section 6 (verifier reading)

1. `git diff --stat 69cd74e` lists only: new files under `ztlearn/dl/layers/transformer/`, `ztlearn/dl/layers/__init__.py`, `.rst` files
   under `docs/source/` (including the page for the new package), `CLAUDE.md`, `tests/unit/NUMPY_ONLY.md`, new files under `tests/unit/`,
   `tests/integration/`, `tests/regression/`, `tests/acceptance/FEAT-006/`, the spec and its lock, and the four files of section 7
   (`tests/acceptance/REFAC-004/test_float_type.py`, `tests/acceptance/REFAC-006/a6common.py`,
   `tests/acceptance/FEAT-004/test_changed_tests.py`, `tests/acceptance/FEAT-005/test_changed_tests.py`) plus any file that the human
   approved when the search of section 7 was reported. Any other file needs a reason in the implementation report.
2. `git diff 69cd74e -- ztlearn` shows only the inserted export lines of `ztlearn/dl/layers/__init__.py` and new files in
   `ztlearn/dl/layers/transformer/` (AC-14 checks this by digest).
3. `git diff 69cd74e -- tests/acceptance/REFAC-004 tests/acceptance/REFAC-006` shows only added lines naming FEAT-006 or the four classes.
4. `git diff 69cd74e -- tests/acceptance/FEAT-004 tests/acceptance/FEAT-005 -- ':!*/conftest.py'` shows, in the two `test_changed_tests.py`
   files, one changed line each (`MAX_ADDED_LINES = 100`, comment naming FEAT-006) and nothing else.
5. `git diff --name-status 69cd74e -- tests` shows only `A` entries plus the four `M` entries of section 7 (and `tests/unit/NUMPY_ONLY.md`).
6. No file under `tests/unit/` contains the text `skip` or `xfail`.
7. `git diff 69cd74e -- ztlearn/backend ztlearn/autodiff ztlearn/differentiation` is empty.

## V-02 Docstrings (OPTIONAL, verifier reading)

Read the class docstrings of `FeedForward`, `TransformerBlock`, `PositionalEmbedding` and `PositionalEncoding` and check that:

1. they give the equations of section 4: `y = output(activation(hidden(x)))`; `a = x + drop_1(attention(norm_1(x)))`,
   `y = a + drop_2(feed_forward(norm_2(a)))`; `y[n, t, :] = x[n, t, :] + weights[t, :]`; `P[t, 2i] = sin(t / 10000^(2i / D))`,
   `P[t, 2i + 1] = cos(t / 10000^(2i / D))`,
2. `TransformerBlock` says that it is **pre-norm** (normalisation before attention and before the feed-forward network), says that the
   final normalisation after the last block belongs to the model, and explains `dropout`, `causal` and `normalization`,
3. they state the shapes (input `(N, T, D)`, `attention_weights` `(N, h, T, T)`), the sublayer and parameter names, the accepted sequence
   lengths (any from 1; `PositionalEmbedding` up to `max_length`), and the `ValueError` for a longer sequence,
4. they cite Vaswani et al. 2017, "Attention Is All You Need" (arXiv 1706.03762), with a URL (the URL itself is tested by AC-14).

## Visual / reading check of the docs page (not part of AC-14's automatic checks)

`cd docs && make html`, open the page for `ztlearn.dl.layers.transformer` and check that it renders and is reachable from the
`ztlearn.dl.layers` page.

## AC-12 settings (for the orchestrator before Gate A)

The task, sizes, learning rate, epochs, seeds and thresholds are the named constants at the top of `f6common.py` (`VOCAB`, `SEQ`, `EMB`,
`HEADS`, `BLOCKS`, `TRAIN_N`, `EVAL_N`, `TRAIN_SEED`, `EVAL_SEED`, `EPOCHS`, `BATCH`, `LR`, `MODEL_SEED`, `SHUFFLE_SEED`, `ACCURACY_MIN`,
`CONTROL_ACCURACY_MAX`). Check them against a throw-away reference implementation in all four configurations (numpy and torch, manual and
auto, with `PositionalEmbedding` and with `PositionalEncoding`) and for the control without a positional layer.
