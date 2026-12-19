# FEAT-016: manual acceptance steps

Run from the repository root; the Python is `.venv/bin/python`. Do these after REFAC-011 and FEAT-016 are both implemented.

## V-01: the example with padded sources (MANDATORY; orchestrator, repeated by the verifier)

1. Run, once for each seed 1, 2, 3 and 4 (the example's `--seed` option):

   ```text
   cd examples/text/seq2seq
   time OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MPLBACKEND=Agg ../../../.venv/bin/python seq2seq_transformer.py --min-digits 2 --seed <seed>
   ```

2. Pass for a seed when: the run finishes within 5 minutes; the last `valid loss/token` is below the first; the last `valid exact match` is at least 0.95;
   the shown samples have sources of different lengths (from 2 to 6 digits), written without padding or end symbols; the directory has no new file.
3. The thresholds of the spec stand: within 5 minutes; the last `valid loss/token` below the first; the last `valid exact match` at least 0.95.
   Trial against a throw-away reference (`--min-digits 2`, other defaults, seeds 1 to 4): 45 to 50 s each; last valid exact match 0.9975, 1.0000, 1.0000,
   1.0000; last valid loss/token below the first in all four.
4. Mid-run dips are expected in this mode and are not a failure (trial: seed 3 had 0.8095 at epoch 3, seed 2 had 0.9245 at epoch 2); only the last
   epoch counts. Report the four last exact-match values and the four wall times.

## V-02: reading checks (not automatic)

- `git diff 6b19be5 -- ztlearn/dl/layers/attention/functions.py ztlearn/dl/models/trainer.py ztlearn/dl/models/sequential.py` is empty.
- The docstrings of `forward` of the four layers say what a mask is (1 real, 0 padded), that every row needs one real position, and that the pad token's
  position is skipped as a key only (the query rows of padded positions are computed and ignored).
- `docs/writeups/` or the `.rst` pages describe the right-padding rule and the label -1; the README 2.1 section still holds exactly two code snippets.
- The `masked_sparse_categorical_crossentropy` entry in `CHANGELOG.md` names no task id, and every backticked identifier exists.
