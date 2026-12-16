# FEAT-007 manual acceptance steps

These criteria are not tested automatically. AC-08 and AC-09 are `formal` (proved by `test_proofs.py`); no criterion is `eval`.

## V-01 Changes confined to the files of section 6 (verifier reading)

1. `git diff --stat bafcd41` lists only: `ztlearn/dl/models/gpt.py`, `ztlearn/dl/models/decisions.py`, `ztlearn/utils/tokenizer.py` (new),
   `ztlearn/dl/models/__init__.py` and `ztlearn/utils/__init__.py` (inserted lines only), `.rst` files under `docs/source/`, `CLAUDE.md`,
   `tests/unit/NUMPY_ONLY.md`, new files under `tests/unit/`, `tests/integration/`, `tests/regression/`, `tests/acceptance/FEAT-007/`, the
   spec and its lock, and the one file of section 7 (`tests/acceptance/FEAT-006/test_static_docs.py`) plus any file the human approved when the
   search of section 7 was reported. Any other file needs a reason in the implementation report.
2. `git diff bafcd41 -- ztlearn` shows only the three new modules and inserted lines in the two `__init__.py` files (no line removed or
   altered). No test pins the rest of the tree: this reading is the check.
3. `git diff bafcd41 -- ztlearn/backend ztlearn/autodiff ztlearn/differentiation` is empty; `Sequential`, `Trainer` and every layer are unchanged.
4. `git diff bafcd41 -- tests/acceptance/FEAT-006` shows only the removal of the two tests of section 7 and the comment in their place
   (AC-16 checks it by digest).
5. `git diff --name-status bafcd41 -- tests` shows only `A` entries plus the one `M` entry of section 7 (and `tests/unit/NUMPY_ONLY.md`).
6. No file under `tests/unit/` contains the text `skip` or `xfail`.

## V-02 Docstrings (OPTIONAL, verifier reading)

1. The `GPT` docstring lists the layers it adds (the table of section 4), says the output is logits (no softmax), and cites Radford et al.
   (the GPT papers) and Vaswani et al. 2017 with URLs (the reference line and one URL are tested by AC-15).
2. The `generate` docstring explains `temperature` (0 is greedy; larger flattens the distribution), `top_k` (keeps the logits that are >= the
   k-th largest, so ties can keep more), the sliding window, the return type and the `ValueError`s.
3. `CharTokenizer` and `next_token_pairs` docstrings give the formulas of section 4.

## AC-10 reading (not decidable by a test)

`generate` calls `context_start` and `top_k_count` and does not repeat their decisions in its own `if` (the tests replace each function and see
the behaviour change; they cannot see a second, hidden copy of the logic). Read `ztlearn/dl/models/gpt.py` for any `if` or `min`/`max` that
decides the window start or the number of candidates itself.

## Docs page (reading check)

`cd docs && make html`; open the pages that describe `GPT`, `generate`, `CharTokenizer` and `next_token_pairs`; check that they render and
are reachable from the index.

## Settings of the tests that the orchestrator checks before Gate A

* AC-04: the named constants at the top of `f7common.py` (`VOCAB`, `SEQ`, `EMB`, `HEADS`, `BLOCKS`, `TRAIN_N`, `EVAL_N`, `TRAIN_SEED`,
  `EVAL_SEED`, `EPOCHS`, `BATCH`, `LR`, `MODEL_SEED`, `SHUFFLE_SEED`, `ACCURACY_MIN`, `PROMPT_LEN`, `NEW_TOKENS`). Check them against a
  throw-away reference implementation in the four configurations, with both positional layers.
* AC-06: `LOGIT_SCALE` and `GAP_MIN` in `f7common.py` (the greedy-versus-temperature-0.01 premise), and `DRAW_ROWS`, `DRAW_STEPS`,
  `DRAW_TOLERANCE` (1,000 x 8 = 8,000 draws, tolerance 0.03) and `SETTINGS` at the top of `test_generate_sampling.py`.
