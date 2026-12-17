# FEAT-013: manual acceptance steps

Criteria that are not (and cannot honestly be) automatic tests. Run from the repository root; the Python is `.venv/bin/python`.

## V-01: speed (orchestrator, repeated by the verifier)

Speed is not asserted in any automated test (AC-10 checks the exit code, the printed fields and the JSON keys only).

```bash
uptime
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 .venv/bin/python benchmarks/gpt_generate.py
uptime
```

Run it on the numpy backend with the defaults of the script (`--length 256`, prompt 8, `--new` = length - prompt, 3 repeats), on a machine
that is otherwise idle. Record: the load average before and after (`uptime`), the printed lines (the two best times, their ratio, the
tokens-equal line), the machine, and the date.

Pass: the output says that the tokens are equal (`True`), the process exits 0, and the time with the cache is below the time without it. The
ratio is reported, with no bound on it beyond that. The verifier repeats the run on their own and records the same things.

Optional, not a condition: the same with `--backend torch`, `--positional rotary` and `--positional sinusoidal`.

## V-02: changes confined to the files of section 6 (verifier, by reading)

1. `git diff --stat 60c0b41` lists only: `ztlearn/dl/layers/attention/multihead.py`, `ztlearn/dl/layers/attention/functions.py` (new functions
   or an optional argument only), `ztlearn/dl/layers/transformer/positional.py`, `ztlearn/dl/models/gpt.py`, the new
   `benchmarks/gpt_generate.py`, `.rst` files under `docs/source/`, `CLAUDE.md`, `tests/unit/NUMPY_ONLY.md`, new unit / integration /
   regression tests, the new `tests/acceptance/FEAT-013/`, `docs/specifications/FEAT-013.md`, and the one locked test file of section 7
   (`tests/acceptance/FEAT-007/test_generate_greedy.py`); any other file has a reason in the implementation report.
2. `git diff 60c0b41 -- tests/acceptance/FEAT-007/test_generate_greedy.py` shows two changed lines, both in
   `test_ac05_section_5_rows_about_generate`: the docstring and the line that compares `list(sig.parameters)`, which now compares the first
   four names. No other existing test file changed.
3. In `functions.py`, `git diff 60c0b41 -- ztlearn/dl/layers/attention/functions.py` shows added functions only, or an optional argument whose
   default leaves every call of `60c0b41` unchanged (the stored results of AC-11 test this; the nine functions of `60c0b41` are still there).
4. In `gpt.py` only `generate` (signature, check of `use_cache`, the use of the cache, the docstring) and, if needed, a helper method changed;
   `check_prompt`, `greedy`, `sample` and the constructor are as at `60c0b41`; `generate` still calls `context_start` and `top_k_count` and
   defines no decision of its own; `ztlearn/dl/models/decisions.py` has no diff.
5. `base.py`, `block.py`, `attention.py` (the single-head layer), `sequential.py`, the Shakespeare example and every file under
   `ztlearn/backend/`, `ztlearn/autodiff/` and `ztlearn/differentiation/` have no diff.
6. No layer class was added or removed, and no layer other than `MultiHeadAttention`, `PositionalEmbedding` and `PositionalEncoding` has
   `start_cache`, `stop_cache` or `cached_length` (AC-01 tests this; read the diff to confirm that no other file gained them).

No automatic test pins `multihead.py`, `functions.py` (except the results of its nine old functions), `positional.py`, `gpt.py` or the
`ztlearn/` tree by digest (only `decisions.py`, which the spec says is unchanged): this reading is the check.

## Not testable automatically, noted here

- The text of the benchmark's output lines beyond what AC-10 requires (two lines with the word cache and a number, a line with ratio and a
  number, a line `tokens equal: True`): the verifier reads one run of the script and confirms it reads clearly.
- That the cached keys and values are what the spec calls plain arrays kept out of any gradient: AC-02 scans the layer's attributes for traced
  values on both backends, but the verifier should read `multihead.py` for the `B.detach` of the cached arrays and for the growth by
  `B.concatenate` with the result rebound (no in-place write).
