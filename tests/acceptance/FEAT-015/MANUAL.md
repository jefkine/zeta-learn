# FEAT-015: manual acceptance steps

Criteria that are not (and cannot honestly be) automatic tests. Run from the repository root; the Python is `.venv/bin/python`.

## V-01: the example with its defaults (orchestrator, repeated by the verifier)

1. Run, with the printed lines and the wall time recorded:

   ```text
   cd examples/text/seq2seq && time OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MPLBACKEND=Agg ../../../.venv/bin/python seq2seq_transformer.py
   ```

2. Pass when all of these hold:
   - it exits 0 and finishes within 5 minutes;
   - the run line names the task (`sort`) and the parameter count;
   - there is one line `epoch i/n: train loss/token ... | valid loss/token ... | valid exact match ...` per epoch;
   - the last `valid loss/token` is below the first;
   - the last `valid exact match` is at least 0.95;
   - the `--show` lines read `source -> output (target)` and the outputs equal their targets in nearly all lines.
3. The held-out accuracy is a number of this run, not a rate: report it with its sample size (10% of the samples).
   `AC-09` does not check the accuracy of the default run (only small runs, for the format); this step does.
4. Optional, not a criterion: `--task reverse` with the defaults, and `--task add --epochs 40` (the help text says that `add` needs many more
   epochs; the throw-away trial of the spec reached an exact match of 0.088 after 20 epochs).

## V-02: changes confined to the files of section 6 (verifier, by reading)

1. `git status --short` and `git diff --stat 5182212` list only: the new `ztlearn/dl/layers/transformer/encoder_decoder.py`,
   `ztlearn/dl/models/transformer.py` (and, if the token choice is shared code, one small new module under `ztlearn/dl/models/`), the new
   example `examples/text/seq2seq/seq2seq_transformer.py`; the changed `ztlearn/utils/tokenizer.py` (the new function only: read the diff),
   `ztlearn/utils/__init__.py`, `ztlearn/dl/layers/transformer/__init__.py`, `ztlearn/dl/layers/__init__.py`, `ztlearn/dl/models/__init__.py` (lines
   added); `.rst` files under `docs/source/` and `docs/writeups/` if used; `CLAUDE.md`; `tests/unit/NUMPY_ONLY.md` if needed; new unit and
   integration tests; the new `tests/acceptance/FEAT-015/`; `docs/specifications/FEAT-015.md`; and the two locked test files of section 7
   (`tests/acceptance/REFAC-004/test_float_type.py`, `tests/acceptance/REFAC-006/a6common.py`), plus any further locked file that the human
   approved after the acceptance-test author's report (see its list of amendments). Any other file has a reason in the implementation report.
2. The files that section 6 lists as unchanged have no diff: `ztlearn/dl/models/gpt.py`, `decisions.py`, `sequential.py`, `trainer.py`, every
   existing layer file of `layers/attention/` and `layers/transformer/` (AC-10 checks their digests), and `ztlearn/backend/`, `ztlearn/autodiff/`
   and `ztlearn/differentiation/` (no automatic test of FEAT-015 pins these trees: this reading is the check).
3. `git diff 5182212 -- tests/acceptance/REFAC-004/test_float_type.py tests/acceptance/REFAC-006/a6common.py` shows inserted lines only (no line
   with a `-`); AC-12 checks it against per-line digests. No other existing test file changed (`git diff --stat 5182212 -- tests` lists only
   those, new files, and files named in point 1).
4. No existing test file under `tests/unit/` contains the text `skip` or `xfail`, and the new ones do not either.
5. The new layer keeps nothing the engines' `release` cannot clear: read `encoder_decoder.py` for attributes that hold arrays or lists of arrays
   (the shapes kept for `backward` are tuples of integers; AC-05 scans the layers after a step).
6. `encoder_decoder.py` builds its sublayers only with `build_sublayer` and owns no parameter (no `add_parameter` call); `transformer.py` calls
   `top_k_count` and does not define it, and `GPT` is not changed.
7. The example imports numpy only to make the data (AC-09 checks that it imports no torch and does not ask which backend is active; whether numpy
   is used for anything else is a reading). Read that the model output, the exact match and the printed lines do not use numpy on model arrays
   without `B.to_numpy` / the numpy results of `translate`.

## Not testable automatically, noted here

- The wording of the error messages beyond what AC-08 requires (see the docstring of `test_errors.py`: which names and numbers each message must
  contain). The verifier reads that the messages are clear.
- That the `.rst` text is correct and readable (AC-11 only checks that the pages name the classes, `translate`, `seq2seq_pairs`, `encode`,
  `decode` and the example); build it once with `cd docs && make html` and read the new pages.
- That the example's help text is clear (AC-09 checks that it lists the options and says that `add` needs more epochs).
- The default sizes of the example (chosen by the implementer within section 4 so that V-01 holds).
