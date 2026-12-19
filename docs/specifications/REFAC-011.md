# REFAC-011: One token-choice implementation for GPT and Transformer

| Field | Value |
|---|---|
| Task ID | REFAC-011 |
| Risk class | medium (behaviour-preserving change of `GPT.generate`'s sampling code) |
| Created | 2026-12-18 |
| Status | DRAFT (decisions accepted; awaiting acceptance tests and Gate A) |
| Base | `master` at `6b19be5` (was drafted at `103e62e`; see section 15) |

## 1. Problem statement
FEAT-015 could not edit `gpt.py`, so the arithmetic that picks the next token exists twice:
`GPT.greedy` / `GPT.sample` in `ztlearn/dl/models/gpt.py` and `greedy_token` / `sample_token`
in `ztlearn/dl/models/choice.py` (11 identical lines of sampling). A locked FEAT-015 test
keeps the two in agreement, so nothing is wrong today; the cost is that a reader meets the
same code twice and a future change (for example nucleus sampling) must be made twice.

## 2. Functional requirements
| ID | Requirement |
|---|---|
| FR-01 | The sampling arithmetic (threshold, scaled softmax, cumulative sum, the one uniform draw, the fallback) exists once, in `ztlearn/dl/models/choice.py`. |
| FR-02 | `GPT.generate` and `Transformer.translate` return exactly the tokens they return at `103e62e`, with the same draws from the backend generator, on both backends. |
| FR-03 | `GPT.greedy(logits)` and `GPT.sample(logits, temperature, top_k)` keep their names, arguments and results (they are used by locked tests and by the verifiers' tests); they become thin calls. |
| FR-04 | The proved decision `top_k_count` is still called, not repeated, by `gpt.py` and by `choice.py`. |

## 3. Non-functional requirements
- **Compatibility.** No public name or result changes.
- **Performance.** `benchmarks/gpt_generate.py` unchanged within noise (one extra Python call per step).

## 4. Public interface
```text
ztlearn/dl/models/choice.py
    greedy_token(logits)                                   unchanged
    sample_kept(logits, temperature, count)                NEW: the arithmetic, given the number of kept logits
    sample_token(logits, temperature, top_k, vocab_size)   unchanged result:
                                                           sample_kept(logits, temperature, top_k_count(...))

ztlearn/dl/models/gpt.py
    GPT.greedy(logits)                      staticmethod, returns greedy_token(logits)
    GPT.sample(logits, temperature, top_k)  count = top_k_count(top_k is not None, top_k or 0 as today, self.vocab_size)
                                            returns sample_kept(logits, temperature, count)
```
`count` is an `int` in `[1, vocab_size]` as `top_k_count` returns it; `sample_kept` does not
check it (its two callers pass the proved result).

## 5. Inputs, outputs and state changes
| Input | Expected output / state change |
|---|---|
| `GPT.generate(...)`, any arguments, after `B.seed(n)` | the tokens of `103e62e`; the generator ends in the same state (the next draw is equal) |
| `Transformer.translate(...)`, same | same |
| `sample_token(l, t, k, v)` and `sample_kept(l, t, top_k_count(k is not None, k or 0, v))` after the same seed | equal arrays |

## 6. Architectural constraints
- `decisions.py`, `transformer.py`, `sequential.py`, `trainer.py` stay byte-identical.
- In `gpt.py` only the bodies of `greedy` and `sample` and at most two added `from .choice import` lines change; `generate`,
  `generate_steps` and the checks are not touched (FEAT-007 and FEAT-013 pin their shape).
- Library rules as everywhere (backend through `B`, no in-place writes, no augmented assignment).
- `gpt.py` must keep calling `top_k_count` itself: FEAT-007 `test_decisions.py` and the static
  tests of FEAT-010 to FEAT-013 require the call in that file and replace the name there.

## 7. Affected components and dependencies
| Component | Change | Risk of side effects |
|---|---|---|
| `ztlearn/dl/models/choice.py` | `sample_kept` added; `sample_token` calls it | `translate` sampling (covered by FR-02) |
| `ztlearn/dl/models/gpt.py` | two method bodies, at most two import lines | `generate` sampling (covered by FR-02) |
| `docs/source/ztlearn.dl.models.rst` | one sentence | none |
| Locked tests that pin `gpt.py` by digest | must stop pinning it | re-lock |

Known locked pins (grep, 2026-12-18): `tests/acceptance/FEAT-015/test_unchanged.py` (with
`files_5182212.json`) requires `gpt.py` to have its digest of `5182212`;
`tests/acceptance/FEAT-014/files_6b848b0.json` was thought to list `gpt.py` too; the search
found that it does not (correction, 2026-12-19). The FEAT-015 list drops that one file (the
other files stay pinned). **Before Gate A the
acceptance-test author searches every locked suite and the verifiers' tests for pins on
`gpt.py` and `choice.py` and reports each needed change for approval.** FEAT-016 needs the
same two tests relaxed for other files, so the two tasks can share one re-lock of FEAT-014
and FEAT-015.

## 8. Edge cases and failure paths
- `top_k = None`, `top_k = 1`, `top_k >= vocab_size`, ties at the threshold, `temperature`
  very small and very large, a draw that rounds up to the total (the fallback branch): tokens
  as at `103e62e`.
- No new error path.

## 9. Error handling requirements
Unchanged: argument errors of `generate` and `translate` are raised before any pass or draw.

## 10. Acceptance criteria
| ID | Criterion (Given / When / Then) | Level | Test type | Test(s) |
|---|---|---|---|---|
| AC-01 | For stored cases generated at `103e62e` (learned, sinusoidal and rotary positions; experts; tied weights; `use_cache` on and off; `top_k` in None, 1, 3, vocabulary size and above; temperatures 0, 0.5, 1, 2; batch of 1 and 3), `GPT.generate` returns the stored tokens and the next `B.uniform` draw equals the stored one, on numpy. | MANDATORY | acceptance | `tests/acceptance/REFAC-011/test_generate.py` |
| AC-02 | The same for `Transformer.translate` (greedy and sampled). | MANDATORY | acceptance | `test_translate.py` |
| AC-03 | On torch, `generate` and `translate` return the stored torch tokens (integration; needs torch). | MANDATORY | acceptance | `test_torch.py` |
| AC-04 | `GPT.greedy` is a static method of one argument, `GPT.sample` has arguments `(self, logits, temperature, top_k)`; on random logits with ties they return what `greedy_token` and `sample_token` return after the same seed. | MANDATORY | acceptance | `test_interface.py` |
| AC-05 | `sample_kept(logits, temperature, count)` exists in `choice.py`; `sample_token` equals it with the count of `top_k_count`; replacing `top_k_count` in `gpt.py` (and in `choice.py`) changes what `generate` (and `translate`) keeps. | MANDATORY | acceptance | `test_choice.py` |
| AC-06 | Static: `gpt.py` contains no call of `B.cumsum`, `B.uniform`, `B.take_along_axis` or `B.argsort`; it calls `top_k_count` and defines neither decision; `choice.py` follows the library rules; `decisions.py`, `transformer.py`, `sequential.py`, `trainer.py` have their digests of `103e62e`; outside `greedy` and `sample` and the import lines `gpt.py` is unchanged (compared function by function with the stored source of `103e62e`). | MANDATORY | acceptance | `test_static.py` |
| AC-07 | Changed locked tests: only the approved lines differ, and they still fail when one of the files they keep pinning is changed. | MANDATORY | acceptance | `test_changed_tests.py` |
| AC-08 | Unit, integration, regression, `tests/test_conv_pool.py` and the quick set of every earlier acceptance suite pass, each in its own subprocess (`slow`). | MANDATORY | acceptance | `test_suites.py` |
| V-01 | `benchmarks/gpt_generate.py` (defaults, 4 threads) before and after, alternating three times: the best cached and uncached times differ by less than 5%. | DESIRABLE | manual | `MANUAL.md` |

No criterion is `formal` (the proved module is not touched) or `eval`.

## 11. Testing strategy
Stored results from `103e62e` are the oracle (generated by a script kept with the tests, as
in earlier suites). Unit test of `sample_kept` by the implementer. Timing is manual.

## 12. Security and privacy
N/A: pure array arithmetic.

## 13. Risk assessment *(high risk only)*
n/a

## 14. Rollback / recovery plan *(high risk only)*
n/a

## 15. Assumptions and open questions
| # | Decision | Recommendation | Why |
|---|---|---|---|
| D1 | Do the refactor at all | Yes, but only together with FEAT-016 | Its value is small (11 duplicated lines, already guarded by a test). Alone it costs two re-locks; FEAT-016 needs the same two tests relaxed anyway, so then the extra cost is close to nothing. The alternative is to leave the two copies. |
| D2 | Shape of the shared code | `sample_kept(logits, temperature, count)` in `choice.py`; `gpt.py` keeps its own `top_k_count` call | The locked FEAT-007 and FEAT-010 to FEAT-013 tests require `gpt.py` to call `top_k_count` and replace the name in that module. With this shape they pass unchanged; the decision is called at two places, the arithmetic exists once. |
| D3 | Keep `GPT.greedy` and `GPT.sample` | Yes, as thin methods | Locked FEAT-015 tests and the verifiers' tests call them. |

- Assumption: bit-identical results are achievable because the arithmetic is moved, not rewritten.
- D1 to D3 accepted by the human as recommended, 2026-12-19. FEAT-016 and REFAC-011 are prepared
  together (one acceptance-test author, one Gate A) because they need the same locked
  "unchanged" tests relaxed; they are implemented and verified as two tasks, REFAC-011 first.
- Base moved to `6b19be5` (FEAT-017 merged): where this spec says `103e62e` for "unchanged"
  comparisons and stored results, read `6b19be5`. `Trainer.fit` now has `log`; the example
  already has the FEAT-017 defaults (`--lr 0.0003`, `--batch-size 32`, `log = False`).
- The "unchanged since a commit" tests now carry a `LATER_CHANGES` list
  (`tests/acceptance/REL-001/test_unchanged.py` pins every file under `ztlearn/`;
  `tests/acceptance/FEAT-015/test_unchanged.py` pins the model and layer files): this task's
  changed library files are added to those lists, with the human's approval at Gate A.
  `tests/acceptance/FEAT-017/test_static_docs.py` pins every file under `ztlearn/` and
  `examples/` to `ca25cee` except five: it needs the same.
- Unreleased changes are recorded under `### Unreleased` in `CHANGELOG.md` (the first `## `
  heading must stay equal to the installed version; the text must not contain a task id and
  every backticked identifier in it must exist in the library source).
- Result of the search (acceptance-test author, 2026-12-19). Locked files that this task needs
  changed, each prepared for the human's approval at Gate A: `tests/acceptance/REL-001/test_unchanged.py`,
  `tests/acceptance/FEAT-015/test_unchanged.py` and `tests/acceptance/FEAT-017/test_static_docs.py`
  (`gpt.py` and `choice.py` added to `LATER_CHANGES`), `tests/acceptance/FEAT-017/test_changed_tests.py`
  (its record of those lists). They are the same files FEAT-016 changes; the full list is in
  `docs/specifications/FEAT-016.md` section 15.
- Constraints for the implementer found by the search: `gpt.py` and `choice.py` must not contain
  the words `pytest`, `FEAT-0`, `acceptance` or `hello` (a verifier's test greps for them);
  `gpt.py` keeps its own `top_k_count` call.
- Verifiers' tests expected to fail afterwards (not acceptance tests, run by no script; the
  human decides whether they are edited): see `docs/specifications/FEAT-016.md` section 15.
- Check before the lock (orchestrator, 2026-12-19): a throw-away reference implementation in a
  scratch worktree outside the repository, removed afterwards, never shown to the implementer,
  no evidence log. Quick set against it: `81 passed`. On the real tree (feature missing):
  `12 failed, 69 passed, 33 deselected`
  (`.work/REFAC-011/evidence/20261219T113609Z-run-acceptance.log`). The full
  suite against the reference (slow tests included): `2 failed, 109 passed`; both failures were
  a bug of the test (it refused the skips that the quick sets of REFAC-005 and REFAC-008 have
  by design), corrected by the author and re-checked (`2 passed`). The list of earlier suites
  now holds only folders that contain a test file (`tests/acceptance/REFAC-001` to `REFAC-003`
  hold none in a working tree).

## 16. Approvals
| Gate | By | Date | Notes |
|---|---|---|---|
| A: spec + acceptance tests locked | | | via `scripts/lock-acceptance.sh` |
| B: human acceptance (if required) | | | not required |

## 17. Traceability (filled during delivery)
| Req | AC | Implementation files | Tests | Evidence log | Verdict |
|---|---|---|---|---|---|
