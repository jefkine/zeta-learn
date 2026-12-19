# REFAC-011: manual acceptance steps

Run from the repository root; the Python is `.venv/bin/python`.

## V-01: speed of `GPT.generate` before and after (DESIRABLE; orchestrator, repeated by the verifier)

1. Take the tree before the change (commit `6b19be5`, for example in a separate checkout) and the tree after it. Use 4 threads:

   ```text
   OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 .venv/bin/python benchmarks/gpt_generate.py
   ```

2. Alternate before, after, before, after, before, after (three runs each), writing down the best (minimum) cached and uncached times of each run.
3. Pass when the best cached time and the best uncached time of the "after" runs each differ from those of the "before" runs by less than 5 percent
   (`benchmarks/gpt_generate.py` also checks that the cached and uncached tokens are equal: it must print that they are).
4. This is a measurement of one machine on one day, not a rate: report the six best times.

## Reading checks (not automatic)

- `git diff 6b19be5 -- ztlearn/dl/models/gpt.py` shows only the bodies of `greedy` and `sample` and the added import line(s).
- The `.rst` sentence (`docs/source/ztlearn.dl.models.rst`) says that the token choice of `GPT` and `Transformer` is one implementation in `choice.py`
  (no test pins the wording).
