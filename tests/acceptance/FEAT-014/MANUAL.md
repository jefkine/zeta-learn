# FEAT-014: manual acceptance steps

Criteria that are not (and cannot honestly be) automatic tests. Run from the repository root; the Python is `.venv/bin/python`.

## V-01: changes confined to the files of section 6 (verifier, by reading)

1. `git diff --stat 6b848b0` (and `git status --short` for new files) lists only: the new `ztlearn/dl/layers/attention/cross.py` and
   `ztlearn/dl/layers/transformer/decoder.py`; the changed `ztlearn/dl/layers/attention/__init__.py`, `ztlearn/dl/layers/transformer/__init__.py` and
   `ztlearn/dl/layers/__init__.py`; `.rst` files under `docs/source/`; `CLAUDE.md`; `tests/unit/NUMPY_ONLY.md` if needed; new unit and
   integration tests; the new `tests/acceptance/FEAT-014/`; `docs/specifications/FEAT-014.md`; and the two locked test files of section 7
   (`tests/acceptance/REFAC-004/test_float_type.py`, `tests/acceptance/REFAC-006/a6common.py`). Any other file has a reason in the
   implementation report. (If the human approved the further amendment of FEAT-012 `test_static_docs.py` that the acceptance-test author
   reported, it is listed too.)
2. The files that section 6 lists as unchanged have no diff: `ztlearn/dl/layers/attention/functions.py`, `multihead.py`,
   `ztlearn/dl/layers/transformer/block.py`, `ztlearn/dl/layers/base.py`, `ztlearn/dl/layers/containers.py` (AC-09 checks their digests), and
   the models (`ztlearn/dl/models/`), `Trainer`, `ztlearn/backend/`, `ztlearn/autodiff/` and `ztlearn/differentiation/`
   (no automatic test of FEAT-014 pins these trees: this reading is the check).
3. `git diff 6b848b0 -- tests/acceptance/REFAC-004/test_float_type.py tests/acceptance/REFAC-006/a6common.py` shows inserted lines only
   (no line with a `-`); AC-11 checks it against per-line digests. No other existing test file changed
   (`git diff --stat 6b848b0 -- tests` lists only those two, new files, and files named in point 1).
4. No existing test file under `tests/unit/` contains the text `skip` or `xfail`, and the new ones do not either.
5. The new layers keep nothing the engines' `release` cannot clear: read `cross.py` and `decoder.py` for attributes that hold the input
   pair (a list or tuple of the two arrays) and for state that is not detached (AC-06 scans the layers after a step; the reading confirms
   the weights kept for inspection are copies made with `B.detach` and `B.copy`).
6. `ztlearn/dl/layers/attention/cross.py` calls `attend` and `attend_backward` of `functions.py` (spec section 4) and does not define a
   second softmax; `decoder.py` builds its sublayers only with `build_sublayer` and owns no parameter (no `add_parameter` call).

## Not testable automatically, noted here

- The wording of the error messages beyond what AC-08 requires (the exact text of the constructor and divisibility errors is the existing
  classes' text; for the shape and forward errors AC-08 requires the substrings `(T, D)`, `(S, C)`, `[x, context]` and the numbers shown).
  The verifier reads that the messages are clear.
- That the `.rst` text is correct and readable (AC-10 only checks that the pages name the classes, the pair `[x, context]`,
  `cross_attention_weights` and the two-input convention); build it once with `cd docs && make html` and read the new pages.
