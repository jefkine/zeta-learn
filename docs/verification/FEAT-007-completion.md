# Completion report: FEAT-007

`GPT` model, `generate`, `CharTokenizer` and `next_token_pairs`. Every number below comes
from an evidence log under `.work/FEAT-007/evidence/` or from
`docs/verification/FEAT-007-verification.md`.

## Implementation summary

- `ztlearn/dl/models/gpt.py`: `GPT(Sequential)`. The constructor adds `Embedding`, a
  positional layer, an optional `Dropout`, the causal `TransformerBlock`s, a final
  normalisation and `Dense(vocab_size)`; the output is logits; `compile` defaults to
  `sparse_categorical_crossentropy`.
- `GPT.generate(tokens, max_new_tokens, temperature = 1.0, top_k = None)`: greedy at
  `temperature = 0`, otherwise top-k sampling from the backend generator, with a sliding
  context window; returns numpy int64 tokens with the prompt first.
- `ztlearn/dl/models/decisions.py`: `context_start` and `top_k_count`, two pure integer
  functions with no imports, called by `generate`.
- `ztlearn/utils/tokenizer.py`: `CharTokenizer` and `next_token_pairs`, exported from
  `ztlearn.utils` and its `__all__`.
- No existing library file changed except inserted lines in the two export files. No
  backend function added.

## Changes made

| File / component | Change |
|---|---|
| `ztlearn/dl/models/gpt.py`, `ztlearn/dl/models/decisions.py`, `ztlearn/utils/tokenizer.py` | new |
| `ztlearn/dl/models/__init__.py`, `ztlearn/utils/__init__.py` | 5 and 8 inserted lines |
| `docs/source/ztlearn.dl.models.rst`, `docs/source/ztlearn.utils.rst` | prose and `automodule` entries |
| `CLAUDE.md` (not in git) | note on the model, `generate`, the decisions module and the helpers |
| `tests/unit/test_feat007_gpt.py`, `tests/integration/test_feat007_torch.py` (new) | implementer's tests, with a wiring test per decision function |
| `tests/acceptance/FEAT-007/` (new, locked) | 626 acceptance tests, of which 25 are proof cases; 9 wrong implementations under `mutants/` |
| `tests/acceptance/FEAT-006/test_static_docs.py` | two tests removed, a comment in their place (spec section 7), approved by the human on 2026-12-16 and re-locked |
| `tests/verification/FEAT-007/test_gaps.py` (new) | verifier's 102 gap tests |

## Verification

One cycle. Independent verifier (fresh context, mechanical brief only): **CONDITIONAL PASS**,
two LOW findings, no remediation done.

| Suite | Executed | Passed | Failed | Skipped | Log (tag `verifier`) |
|---|---|---|---|---|---|
| Acceptance FEAT-007 (6 slow and 25 proof cases included) | 626 | 626 | 0 | 0 | `20261216T082725Z-verifier-acceptance.log` |
| Verification (gap tests) | 102 | 102 | 0 | 0 | `20261216T085849Z-verifier-verification.log` |
| Unit | 637 | 637 | 0 | 0 | `20261216T085855Z-verifier-unit.log` |
| Integration | 45 | 45 | 0 | 0 | `20261216T085900Z-verifier-integration.log` |
| Regression (last configuration printed) | 651 | 651 | 0 | 0 | `20261216T085903Z-verifier-regression.log` |

Implementer: full acceptance `626 passed, 1 warning` (`20261216T075216Z-run-acceptance.log`);
quick sets of REFAC-004 to REFAC-010 and FEAT-001 to FEAT-006 passed, each in its own
process (`20261216T0746*` to `0749*`). The verifier's first run of its own gap tests
(`20261216T082856Z-verifier-verification.log`) had 6 failures, which it reports as wrong
expectations in its own tests, corrected without touching the implementation.

Locks: all fourteen `lock OK` (orchestrator, after verification).

### Proved and tested, kept apart

- **Proved** (for every input satisfying the `requires` clauses): AC-08 `context_start`,
  AC-09 `top_k_count`. All 25 proof cases passed, including the rejection of the nine wrong
  implementations. Limitation: Nagini is not installed, so the proofs rest on Z3's model of
  the two functions, cross-checked on the running code. A proof covers the two functions
  only.
- **Tested**: AC-01 to AC-07 and AC-10 to AC-17. AC-10 and the verifier's reading confirm
  that `generate` calls both functions, holds no second copy of either decision, and
  validates its arguments and prompt before any forward pass or random draw, so the
  `requires` clauses hold at every call.
- **Read**: V-01 and V-02 VERIFIED.

## Findings

- F-01 (LOW): in float32 on numpy, a `temperature` below the float32 range (for example
  `1e-300`) becomes 0 inside the division and emits divide-by-zero and invalid-value
  `RuntimeWarning`s. The returned token is still the correct (greedy) one. The spec has no
  warning-free requirement for `generate`.
- F-02 (LOW, observations where the spec is silent): `decode` of a 2-D list, `decode([None])`
  and `encode` of a non-`str` raise `TypeError`; `decode([True])`, `decode([1.0])` and
  `encode(['h', 'e'])` are accepted; a uint64 prompt on torch raises torch's
  `NotImplementedError`.
- Correction to the verifier's F-02: it lists `GPT(dropout = -0.1)` as silently accepted.
  The orchestrator ran it: it raises `ValueError` ("dropout must be a real number with
  0 <= dropout < 1, got -0.1"), as do 1.0, `True` and `nan`. That item is not a finding.

## Not executed / not verified

- The Sphinx docs were read, not built.
- No Nagini-based proof.
- The earlier suites were not re-run on their own by the verifier (they ran inside the slow
  AC-17 tests).
- No speed measurement: the spec has no speed criterion.

## Final status

**COMPLETE AND VERIFIED.** The human accepted findings F-01 and F-02 as they are on
2026-12-16.
