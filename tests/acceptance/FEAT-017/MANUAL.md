# FEAT-017: manual acceptance steps

Criteria that are not (and cannot honestly be) automatic tests. Run from the repository root; the Python is `.venv/bin/python`.

## V-01: steadiness of the seq2seq example at its defaults (orchestrator, repeated by the verifier)

1. Run the eight seeds, one at a time (nothing else heavy running; 4 threads), recording the printed lines and the wall time of each:

   ```text
   cd examples/text/seq2seq && time OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MPLBACKEND=Agg ../../../.venv/bin/python seq2seq_transformer.py --seed 1 --show 0
   cd examples/text/seq2seq && time OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MPLBACKEND=Agg ../../../.venv/bin/python seq2seq_transformer.py --seed 2 --show 0
   cd examples/text/seq2seq && time OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MPLBACKEND=Agg ../../../.venv/bin/python seq2seq_transformer.py --seed 3 --show 0
   cd examples/text/seq2seq && time OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MPLBACKEND=Agg ../../../.venv/bin/python seq2seq_transformer.py --seed 4 --show 0
   cd examples/text/seq2seq && time OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MPLBACKEND=Agg ../../../.venv/bin/python seq2seq_transformer.py --seed 5 --show 0
   cd examples/text/seq2seq && time OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MPLBACKEND=Agg ../../../.venv/bin/python seq2seq_transformer.py --seed 6 --show 0
   cd examples/text/seq2seq && time OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MPLBACKEND=Agg ../../../.venv/bin/python seq2seq_transformer.py --seed 7 --show 0
   cd examples/text/seq2seq && time OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MPLBACKEND=Agg ../../../.venv/bin/python seq2seq_transformer.py --seed 8 --show 0
   ```

   (Equivalently: `for N in 1 2 3 4 5 6 7 8; do ... --seed $N --show 0; done`, with `time` on each run.) No other option is given, so the
   defaults `--lr 0.0003`, `--batch-size 32` and four epochs are the ones under test.

2. Pass when, for every one of the eight runs:
   - it exits 0 and finishes within 5 minutes (300 s of wall time);
   - the output is the run line and four `epoch i/4:` lines (no START, FINISH, TIMER or progress-bar line);
   - the `valid exact match` is at least 0.95 at epoch 2, epoch 3 and epoch 4 (every epoch from the second on);
   - the `valid exact match` at epoch 4 (the last) is at least 0.99.
   The first epoch has no threshold.

3. Record all eight runs (the four exact-match values of each, and the wall time) in the evidence of the task. The verifier repeats the eight runs
   independently: sixteen runs recorded in all. A run is deterministic for a seed on one backend, so equal results to the orchestrator's are expected;
   a difference is a finding.

4. These are eight seeds: a pass does not show that every seed is steady (spec section 11). Report the number of runs with the result, not "steady".

## V-02: changes confined to the files of section 7 (verifier, by reading)

1. `git status --short` and `git diff --stat ca25cee` list only:
   - library: `ztlearn/dl/models/trainer.py`, `ztlearn/utils/time_deco_utils.py`, `ztlearn/__init__.py` (one added line);
   - examples: `examples/text/seq2seq/seq2seq_transformer.py` (two defaults and `log = False`, plus the help text that shows them) and
     `examples/text/shakespeare/shakespeare_gpt.py` (`log = False`);
   - docs: `CHANGELOG.md` (a `### Unreleased` sub-section below the `## 2.1.0` heading line), a sentence in a `docs/source/*.rst` page and in the README
     training paragraph, `CLAUDE.md` if it names the new argument;
   - tests: the new `tests/acceptance/FEAT-017/`, new unit tests, `tests/acceptance/REL-001/test_unchanged.py` and `tests/acceptance/FEAT-015/test_unchanged.py`
     (the two changes approved at Gate A: AC-09 checks them), and the verifiers' files listed in the acceptance-test author's report;
   - `docs/specifications/FEAT-017.md` and the lock files.
   Any other file has a reason in the implementation report.
2. `git diff ca25cee -- ztlearn/dl/models/trainer.py`: `train_on_batch`, `test_on_batch`, `predict` and the loop of `fit` / `evaluate` are not changed except
   where `log` is read (the progress bar call), and `log` is checked before the first batch.
3. `git diff ca25cee -- ztlearn/utils/time_deco_utils.py`: `LogIfBusy` finds `log` with the signature of the wrapped function (by keyword and by
   position) and still logs a function that has no `log` argument.
4. `git diff ca25cee -- tests/acceptance/REL-001/test_unchanged.py tests/acceptance/FEAT-015/test_unchanged.py`: the inserted comment and list lines
   and exactly one changed line in each file; no assertion is weakened further than excusing the named files.
5. No existing test file under `tests/unit/` contains the text `skip` or `xfail`, and the new ones do not either.

## Not testable automatically, noted here

- That the docstrings, the `.rst` sentence, the README sentence and the changelog text are correct and readable (AC-08 only checks that they name `log`).
- That the help text of the two changed options reads well (AC-06 checks that it contains `0.0003` and `32`).
- Whether a ninth seed would be steady (V-01 covers eight).
