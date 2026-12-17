# FEAT-012: manual acceptance steps

Criteria that are not (and cannot honestly be) automatic tests. Run from the repository root; the Python is `.venv/bin/python`.

## V-01: the rotary run (orchestrator, repeated by the verifier)

```bash
cd examples/text/shakespeare
uptime
time OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MPLBACKEND=Agg ../../../.venv/bin/python shakespeare_gpt.py --positional rotary
```

Record: wall time, load average at the start (`uptime`), the run line, the epoch lines and the generated text.
Pass: wall time under 25 minutes; the last `valid loss/token` is below the first, below 3.3186 (unigram loss per token of the training text,
FEAT-008) and below 2.0. Also report the comparison with the learned-position run of FEAT-008 V-01 (1.7535 after 5 epochs; no pass condition on it).
The `parameters=` value of the run line equals the parameter count of `GPT(<tokenizer vocab>, 64, 64, 2, 4, positional = 'rotary')`, which is
`64 * 64` (4096) less than that of the same model with the default positional layer (the vocabulary of the first 200000 characters of
`tinyshakespeare.txt` is the `vocab=` value of the run line).

The run line, the epoch lines and the generated block keep the format of FEAT-008 (`shakespeare gpt: chars=... parameters=...`,
`epoch i/n: train loss/token ... | valid loss/token ... | valid perplexity ...`, `--- generated ---` ... `--- end ---`).

## V-02: changes confined to the files of section 6 (verifier, by reading)

1. `git diff --stat ae180a0` lists only: `ztlearn/dl/layers/attention/functions.py`, `ztlearn/dl/layers/attention/multihead.py`,
   `ztlearn/dl/layers/transformer/block.py`, `ztlearn/dl/models/gpt.py`, `examples/text/shakespeare/shakespeare_gpt.py`, `.rst` files under
   `docs/source/`, `CLAUDE.md`, `tests/unit/NUMPY_ONLY.md`, new unit / integration / regression tests, the new `tests/acceptance/FEAT-012/` and
   `docs/specifications/FEAT-012.md`, and the locked test files of section 7 (`tests/acceptance/FEAT-005/test_attn_structure.py`,
   `tests/acceptance/FEAT-006/test_structure.py` and, if it had to change, `tests/acceptance/FEAT-009/test_changed_tests.py`); any other file
   has a reason in the implementation report.
2. In `functions.py` only new functions were added; `attend`, `attend_backward`, `masked_softmax`, `causal_mask` (and `swap_last_axes`,
   `scale_of`) are byte-identical to `ae180a0` (`git diff ae180a0 -- ztlearn/dl/layers/attention/functions.py` shows added lines only; the
   stored per-function digests of AC-12 test this too).
3. In `multihead.py` only these places changed: the signature, the check of `rotary`, the attribute, the check of the head size when the layer is
   built, the lines of `forward` and `backward` that rotate and un-rotate, the import and the docstring. In `block.py`: the argument, its check,
   the attribute, the line that builds `attention`, the docstring. In `gpt.py`: the `positional` check, the even-head-size check, the line that
   adds the positional layer, the block lines, the docstring; `generate`, `greedy`, `sample`, `check_prompt` and `models/decisions.py` are
   byte-identical to `ae180a0`.
4. In the example only: the option, the `GPT` call, comments. The order of steps, the three output formats and the other options are unchanged.
5. No file under `ztlearn/backend/`, `ztlearn/autodiff/`, `ztlearn/differentiation/` changed; `attention.py` (the single-head layer) and
   `positional.py` did not change; no layer class was added.
6. `git diff ae180a0 -- tests/acceptance/FEAT-005/test_attn_structure.py tests/acceptance/FEAT-006/test_structure.py` shows only the named
   tests changed: in FEAT-005 the docstring and the line that compares `list(m)`; in FEAT-006 the docstring and the two lines that cut
   the list of `TransformerBlock` to its first seven entries. No other existing test file changed.

No automatic test pins `multihead.py`, `block.py`, `gpt.py`, the example or the `ztlearn/` tree by digest: this reading is the check.
