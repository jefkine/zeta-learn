# Completion report: REFAC-011

One token-choice implementation for `GPT` and `Transformer`. Medium risk
(behaviour-preserving). Base commit `6b19be5`, branch `feat-016-padding-masks`. Written by
the orchestrator on 2026-12-19. Evidence logs are under `.work/REFAC-011/evidence/`.

## Implementation summary

- `ztlearn/dl/models/choice.py`: new `sample_kept(logits, temperature, count)` holds the
  sampling arithmetic; `sample_token` calls it with the count from `top_k_count`.
- `ztlearn/dl/models/gpt.py`: `GPT.greedy` returns `greedy_token(logits)`; `GPT.sample`
  computes `count` with its own `top_k_count` call and returns `sample_kept(...)`. Two
  added `from .choice import` lines. Nothing else in the file changed.
- `docs/source/ztlearn.dl.models.rst`: one sentence.

## Changes made

| File | Change |
|---|---|
| `ztlearn/dl/models/choice.py` | `sample_kept` added, `sample_token` calls it |
| `ztlearn/dl/models/gpt.py` | two method bodies, two import lines |
| `docs/source/ztlearn.dl.models.rst` | one sentence |
| `tests/unit/test_sample_kept.py` | new (implementer, 3 tests) |
| `tests/acceptance/REFAC-011/` | new, locked (111 tests, 30 slow) |
| `tests/verification/REFAC-011/` | verifier's tests (6) |

Locked files of earlier tasks changed with the human's approval and re-locked by the human
on 2026-12-19 (one Gate A for REFAC-011 and FEAT-016 together; the full list of eleven files
is in `docs/specifications/FEAT-016.md` section 15). The ones this task needs:
`tests/acceptance/REL-001/test_unchanged.py`, `tests/acceptance/FEAT-015/test_unchanged.py`,
`tests/acceptance/FEAT-017/test_static_docs.py` (`gpt.py` and `choice.py` in `LATER_CHANGES`)
and `tests/acceptance/FEAT-017/test_changed_tests.py` (its record of those lists).

## Verification

One cycle, by a fresh independent verifier given only the mechanical brief. Verdict:
**PASS** (`docs/verification/REFAC-011-verification.md`). No remediation was needed.

| Suite | Executed | Passed | Failed | Skipped | Log |
|---|---|---|---|---|---|
| Acceptance REFAC-011 (incl. 30 slow) | 111 | 111 | 0 | 0 | `20261219T133254Z-verifier-acceptance.log` |
| Verifier's tests | 6 | 6 | 0 | 0 | `20261219T134643Z-verifier-verification.log` |
| Unit | 841 | 841 | 0 | 0 | `20261219T134444Z-verifier-unit.log` |
| Integration | 76 | 76 | 0 | 0 | `20261219T134452Z-verifier-integration.log` (1 warning) |
| Regression | 863 | 863 | 0 | 0 | `20261219T134457Z-verifier-regression.log` (4 warnings) |

The orchestrator checked each of these result lines in the logs.

- The verifier's first logged run of its own tests printed `6 failed`
  (`20261219T134610Z-verifier-verification.log`). The failing assertions were its own
  requirement of more than five distinct outcomes in a scenario that has two; it changed
  that assertion and reports the weakness (little variety in the tied-logit scenarios). Its
  report also describes an earlier invalid run in which both sides used the working tree;
  that run has no log. The implementation was not changed.
- The implementer's runs before verification: unit `841 passed`
  (`20261219T131707Z-run-unit.log`), integration `76 passed, 1 warning`
  (`20261219T131831Z-run-integration.log`), regression `863 passed, 4 warnings`
  (`20261219T131716Z-run-regression.log`), full acceptance `111 passed in 665.63s`
  (`20261219T131837Z-run-acceptance.log`). An earlier full run printed `1 failed, 110 passed`
  (`20261219T130432Z-run-acceptance.log`): the implementer's own new unit test set the
  backend itself, which a locked REFAC-009 test forbids; it now uses the existing fixture.
- Locks: all 26 printed `lock OK` (orchestrator, after Gate A; console output, not logged).
  `--all` also reports `LOCK MISSING` for REFAC-001 to REFAC-003, which hold no tests and
  never had a lock.

### Criteria

| Criterion | How | Verdict |
|---|---|---|
| AC-01 to AC-08 | tested (locked acceptance suite) | pass |
| V-01 (DESIRABLE) | manually measured, three times (below) | **not shown**: met in one measurement of three |
| Reading checks | verifier's reading of the diff against `6b19be5` | pass |

No criterion is `formal` or `eval`.

### V-01 (manually measured)

`benchmarks/gpt_generate.py`, 4 threads, base tree against working tree, alternating. Best
(minimum) times in ms, without cache / with cache. Bar: each differs by less than 5 percent.
`tokens equal: True` in every run.

| Who | Rounds | Best base | Best new | Without cache | With cache |
|---|---|---|---|---|---|
| Implementer | 3 | 405.5 / 58.8 | 444.4 / 63.0 | +9.6% (not met) | +7.1% (not met) |
| Orchestrator (`.work/REFAC-011/v01-orchestrator.txt`, `--repeats 7`) | 6 | 402.1 / 61.9 | 424.2 / 61.0 | +5.5% (not met) | -1.5% (met) |
| Verifier | 3 | 426.7 / 59.0 | 411.6 / 59.2 | -3.5% (met) | +0.3% (met) |

The three measurements disagree in sign, and the base's own times vary by up to 15 percent
between rounds of one measurement. The change adds one Python call per generated token. The
data do not show a slowdown and cannot rule out one of a few percent. The implementer did
not confirm that its base import was isolated from the installed package.

Beyond the locked tests the verifier compared tokens and the next generator draw with a
copy of the base tree over about 400 `generate` scenarios per setting (learned, rotary,
experts, tied; five temperatures; five `top_k` values; cache on and off; batch 1 and 3),
direct `greedy` / `sample` calls on tied logits, and `translate`, on numpy manual (float64,
float32), numpy auto, torch manual and torch auto: all equal.

## Findings

| ID | Severity | Finding | Status |
|---|---|---|---|
| F-01 | LOW | Spec section 15 says unreleased changes are recorded under `### Unreleased` in `CHANGELOG.md`; the file is unchanged. No criterion requires an entry, and the change is not visible to a user. | accepted by the human, 2026-12-19 |
| F-02 | information | No lock for REFAC-001 to REFAC-003 (no test files; as before). | recorded |
| F-03 | information | The verifier's base tree is a plain folder in the session scratch folder, and it left a second copy of `ztlearn/` there by accident (outside the repository; a hook refused its deletion). `tests/verification/REFAC-011/test_vs_base.py` needs a base checkout named by `BASE_TREE`; without one it cannot run. | recorded |
| O-1 | information (orchestrator) | V-01 is not shown either way (above). | accepted by the human as inconclusive, 2026-12-19 |
| O-2 | information (orchestrator) | The spec's status line still says DRAFT; it is locked, so it was not edited. | recorded |

## Not executed / not verified

- `tests/test_conv_pool.py` as a separate run and `scripts/verify-feature.sh` as one command
  (the suites were run one by one; `test_conv_pool.py` runs inside AC-08).
- The earlier verifiers' tests under `tests/verification/` after this change: not executed.
  Before the lock, against the orchestrator's throw-away reference of both tasks, those of
  FEAT-007 to FEAT-014 passed and those of FEAT-015, FEAT-017 and REL-001 had failures
  (listed in `docs/specifications/FEAT-016.md` section 15); which of them this task alone
  causes was not separated.
- The Sphinx build of the docs (Sphinx is not installed).
- A mutation check of the locked tests.
- The orchestrator did not re-run the verifier's gap tests.

## Final status

**COMPLETE AND VERIFIED** (verifier: PASS); F-01 and O-1 accepted by the human on 2026-12-19.
