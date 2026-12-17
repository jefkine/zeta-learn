# FEAT-010: manual acceptance steps

Criteria that are not (and cannot honestly be) automatic tests. Run from the repository root; the Python is `.venv/bin/python`.

## V-01: the MoE run (orchestrator, repeated by the verifier)

```bash
cd examples/text/shakespeare
time OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MPLBACKEND=Agg ../../../.venv/bin/python shakespeare_gpt.py --experts 4 --expert-top-k 2
```

Record: wall time, load average at the start (`uptime`), the run line, the epoch lines and the generated text.
Pass: wall time under 25 minutes; the last `valid loss/token` is below the first, below 3.3186 (unigram loss per token of the training text,
FEAT-008) and below 2.0. Also report the comparison with FEAT-008 V-01 (1.7535 after 5 epochs, no pass condition). The `parameters=` value
of the run line equals the parameter count of `GPT(<tokenizer vocab>, 64, 64, 2, 4, num_experts = 4, expert_top_k = 2)`.

## V-02: changes confined to the files of section 6 (verifier, by reading)

1. `git diff --stat f30bf15` lists only: `ztlearn/dl/models/gpt.py`, `examples/text/shakespeare/shakespeare_gpt.py`, `.rst` files under
   `docs/source/`, `CLAUDE.md`, `tests/unit/NUMPY_ONLY.md`, new unit / integration / regression tests, the new `tests/acceptance/FEAT-010/` and
   `docs/specifications/FEAT-010.md`, and `tests/acceptance/FEAT-007/test_structure.py`; any other file has a reason in the implementation report.
2. In `gpt.py` only these places changed: the signature, the argument checks, the import of `MixtureOfExperts`, the loop that adds the blocks,
   the two attributes and the docstring. `generate`, `greedy`, `sample`, `check_prompt` and `models/decisions.py` are byte-identical to `f30bf15`.
3. In the example only: the two options, their checks, the `GPT` call and comments. The order of steps, the three output formats and the
   other options are unchanged.
4. No file under `ztlearn/dl/layers/`, `ztlearn/backend/`, `ztlearn/autodiff/` or `ztlearn/differentiation/` changed.
5. `git diff f30bf15 -- tests/acceptance/FEAT-007/test_structure.py` changes only the named signature test (three altered lines, two inserted).

No automatic test pins `gpt.py`, the example or the `ztlearn/` tree by digest: this reading is the check.
