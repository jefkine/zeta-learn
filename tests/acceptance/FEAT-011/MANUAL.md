# FEAT-011: manual acceptance steps

Criteria that are not (and cannot honestly be) automatic tests. Run from the repository root; the Python is `.venv/bin/python`.

## V-01: the tied run (orchestrator, repeated by the verifier)

```bash
cd examples/text/shakespeare
uptime
time OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MPLBACKEND=Agg ../../../.venv/bin/python shakespeare_gpt.py --tie-weights
```

Record: wall time, load average at the start (`uptime`), the run line, the epoch lines and the generated text.
Pass: wall time under 25 minutes; the last `valid loss/token` is below the first, below 3.3186 (unigram loss per token of the training text,
FEAT-008) and below 2.0. Also report the comparison with the untied run of FEAT-008 V-01 (1.7535 after 5 epochs; no pass condition on it).
The `parameters=` value of the run line equals the parameter count of `GPT(<tokenizer vocab>, 64, 64, 2, 4, tie_weights = True)`, which is
`vocab * 64 + vocab` less than that of the same model without the flag (the vocabulary of the first 200000 characters of `tinyshakespeare.txt`
is the `vocab=` value of the run line).

The run line, the epoch lines and the generated block keep the format of FEAT-008 (`shakespeare gpt: chars=... parameters=...`,
`epoch i/n: train loss/token ... | valid loss/token ... | valid perplexity ...`, `--- generated ---` ... `--- end ---`).

## V-02: changes confined to the files of section 6 (verifier, by reading)

1. `git diff --stat c42e7ff` lists only: `ztlearn/dl/layers/embedding.py`, `ztlearn/dl/layers/__init__.py`, `ztlearn/dl/models/gpt.py`,
   `examples/text/shakespeare/shakespeare_gpt.py`, `.rst` files under `docs/source/`, `CLAUDE.md`, `tests/unit/NUMPY_ONLY.md`, new unit /
   integration / regression tests, the new `tests/acceptance/FEAT-011/` and `docs/specifications/FEAT-011.md`, and the four locked test files of
   section 7; any other file has a reason in the implementation report.
2. In `embedding.py` only these places changed: the new class `TiedDense`, in `Embedding` the attribute `tied_gradient` and the lines of
   `forward` (clear it) and `backward` (add it to the layer's own gradient, clear it). The arguments, the parameter name, the forward values and
   the gradient without a `TiedDense` are as before (the stored values of AC-05 test this).
3. In `gpt.py` only these places changed: the signature, the check of `tie_weights`, the import of `TiedDense`, the last `add`, the attribute and
   the docstring. `generate`, `greedy`, `sample`, `check_prompt` and `models/decisions.py` are byte-identical to `c42e7ff`.
4. In the example only: the flag, the `GPT` call, comments. The order of steps, the three output formats and the other options are unchanged.
5. No file under `ztlearn/backend/`, `ztlearn/autodiff/`, `ztlearn/differentiation/` changed; `ztlearn/dl/layers/core.py` did not change.
6. `git diff c42e7ff -- tests/acceptance/REFAC-004/test_float_type.py tests/acceptance/REFAC-006/a6common.py` shows inserted lines only (no
   removed or altered line); `git diff c42e7ff -- tests/acceptance/FEAT-007/test_structure.py` changes only the named signature test (the
   docstring, the line `assert names == [`, and the line that builds `defaults`); `git diff c42e7ff --
   tests/acceptance/FEAT-010/test_changed_tests.py` is the one line that looks for `assert names[:15] == [`.

No automatic test pins `embedding.py`, `gpt.py`, the example or the `ztlearn/` tree by digest: this reading is the check.
