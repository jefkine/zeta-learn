# FEAT-008 manual acceptance steps

Criteria that are not (or not only) automated. Nothing here replaces the automated tests.

## V-01 The default run (orchestrator, repeated by the verifier)

```text
cd examples/text/shakespeare
time OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MPLBACKEND=Agg ../../../.venv/bin/python shakespeare_gpt.py
```

Record: wall time, `uptime` load average before and after, the run line, every epoch line, the generated text.
Pass: wall time under 10 minutes; the last `valid loss/token` is below the first, below the unigram loss per token of the training text
(first 200000 characters of tinyshakespeare.txt, add-one smoothing, evaluated on the validation windows), and below 2.0.

Unigram reference (copy `unigram_loss_per_token` and `split_tokens` from `tests/acceptance/FEAT-008/f8common.py`).

## V-03 Reading (optional)

- The example reads top to bottom as a lesson: a short comment before each step of section 4 says what it does and why.
- The docs say that a perplexity of k is the uncertainty of a fair choice among k characters, and that `fit` reports a loss summed over
  the positions of a sequence (so it is divided by `length` for a loss per token).

## Read by eye after a default or small run

- The generated text looks like Shakespeare-style lines (character level, many misspellings are expected after 5 epochs).
- No window opens, no file appears in `git status` (the example writes nothing).
