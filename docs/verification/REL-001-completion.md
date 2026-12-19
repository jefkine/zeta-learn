# Completion report: REL-001

Version 2.1.0. Medium risk. Base commit `103e62e` (`master` after the fast-forward merge of
FEAT-001 to FEAT-015), branch `rel-001-version-2-1-0`. Written by the orchestrator on
2026-12-19. Evidence logs are under `.work/REL-001/evidence/`.

## Implementation summary

- `ztlearn/__version__.py`: `VERSION = (2, 1, 0)` (one line). Nothing else under `ztlearn/`
  changed.
- `CHANGELOG.md` (new): a `## 2.1.0 (2026-12-19)` entry listing what was added since 2.0.0
  and stating that no existing public name or behaviour changed.
- `README.rst`: Python versions line now "3.9 and above"; new section "Transformer models
  (version 2.1)" with two runnable snippets (a tiny `GPT` with `generate`, a tiny
  `Transformer` with `seq2seq_pairs` and `translate`).
- `docs/index.rst`: Python versions line only.

## Changes made

| File | Change |
|---|---|
| `ztlearn/__version__.py` | the version tuple |
| `CHANGELOG.md` | new |
| `README.rst`, `docs/index.rst` | as above |
| `tests/acceptance/REL-001/` | new, locked (262 tests, 26 slow) |
| `tests/verification/REL-001/` | verifier's tests (34) |

Locked files of earlier tasks changed with the human's approval, each suite re-locked by the
human on 2026-12-19:

| Decision | Files | Change |
|---|---|---|
| D1 | the fourteen version-test files (REFAC-004 `test_misc.py` and `carried_refac002/test_model.py`; REFAC-005 `test_backend_and_repo.py`; REFAC-006 `test_slow.py`; REFAC-007 and REFAC-008 `test_static.py`; `test_static_docs.py` of FEAT-007, FEAT-008, FEAT-010 to FEAT-015) | the one version test in each: three `int` parts, the string equals the dotted tuple, at least 2.0.0 (no exact number) |
| D6 | `tests/acceptance/FEAT-014/locked_files_6b848b0.json` | stored lines of FEAT-012's version test updated (FEAT-014 pins that file line by line) |
| D7 | `tests/acceptance/REFAC-010/test_refac007_recorded.py` | one test allows `REFAC-007/test_static.py` as a second changed path. Found only during implementation: the first search missed this git-based pin; the REFAC-010 quick set printed `1 failed, 188 passed` (`20261219T061757Z-run-acceptance.log`) until the approved change. |

The spec was amended after Gate A to record D7 (section 15) and re-locked by the human.

## Verification

One cycle, by a fresh independent verifier given only the mechanical brief. Verdict:
**CONDITIONAL PASS** (`docs/verification/REL-001-verification.md`): no critical, high or
medium finding; four low ones. No remediation of code was needed.

| Suite | Executed | Passed | Failed | Skipped | Log |
|---|---|---|---|---|---|
| Acceptance REL-001 (incl. 26 slow) | 262 | 262 | 0 | 0 | `20261219T065224Z-verifier-acceptance.log` |
| Unit | 828 | 828 | 0 | 0 | `20261219T070331Z-verifier-unit.log` |
| Integration | 76 | 76 | 0 | 0 | `20261219T070340Z-verifier-integration.log` (1 warning) |
| Regression | 850 | 850 | 0 | 0 | `20261219T070345Z-verifier-regression.log` (4 warnings) |
| Verifier's tests | 34 | 34 | 0 | 0 | `20261219T072441Z-run-verification.log` (re-run by the orchestrator) |

The orchestrator checked each of these result lines in the logs. The verifier's own two
runner runs of its gap tests printed `22 failed, 12 passed` and `1 failed, 33 passed`; it
reports all of those as mistakes in its own tests, corrected in the tests; the implementation
was not changed. The clean pass above is the orchestrator's re-run of the corrected file.

Before verification: the orchestrator's full acceptance run printed `262 passed in 662.01s`
(`20261219T064048Z-run-acceptance.log`); REFAC-010's quick set after D7 `189 passed, 9
deselected` (`20261219T063348Z-run-acceptance.log`). The implementer reports unit
`828 passed`, integration `76 passed`, regression `850 passed`, every other earlier quick
set passed, and the earlier verifiers' tests of FEAT-007 to FEAT-015 `102`, `53`, `110`,
`40`, `55`, `126`, `103`, `53`, `107 passed` (the verifier reports the same nine counts);
not re-checked line by line by the orchestrator.

All 23 acceptance locks printed `lock OK` (console output, not logged).

### Criteria

| Criterion | How | Verdict |
|---|---|---|
| AC-01 to AC-07 | tested (locked acceptance suite) | pass, with the note on AC-01 below |
| V-01 | verifier's reading of `git diff 103e62e` | pass |

No criterion is `formal` or `eval`.

**Note on AC-01 (orchestrator).** The spec's wording "`ztlearn.__version__ == '2.1.0'`" was
loose: `ztlearn/__init__.py` does not re-export the string, so after `import ztlearn` the
attribute `ztlearn.__version__` is the submodule, and the string is
`ztlearn.__version__.__version__` (`'2.1.0'`, checked by the orchestrator). The locked tests
check the module's string and tuple, which is what passes. This is unchanged since 2.0.0 and
could not be changed here (AC-05 forbids other changes under `ztlearn/`). See F-01.

Beyond the locked tests the verifier checked: every name and file in the changelog exists;
no public name of the 2.0.0 tree (`1682a61`) was removed and the base signatures are kept;
both README snippets run as written from an empty directory on numpy and on torch and write
nothing; only `ztlearn/__version__.py` differs from `103e62e` under `ztlearn/`; each of the
fourteen relaxed tests rejects versions below 2.0.0 and malformed ones; the REFAC-010 and
FEAT-014 pins still fail when another file or an unrelated line changes; weight files saved
at `103e62e` load with identical predictions.

## Findings

| ID | Severity | Finding | Status |
|---|---|---|---|
| F-01 | LOW | `ztlearn.__version__` after `import ztlearn` is the submodule, not the string (unchanged since 2.0.0; the spec's wording was loose). Separately, `importlib.metadata.version('ztlearn')` reports `1.1.5` in this venv: stale metadata of the editable install, not a defect of the repository. | accepted by the human, 2026-12-19 |
| F-02 | LOW | D7 lets REFAC-010 accept any later edit of `REFAC-007/test_static.py`; REL-001 AC-06 compares that file with `103e62e` only. The acceptance lock of REFAC-007 still catches unapproved edits. | accepted by the human, 2026-12-19 |
| F-03 | LOW | The changelog names `silu` but not its alias `swish`. | accepted by the human, 2026-12-19 |
| F-04 | LOW | The verifier brief's diff base was `1682a61`, not `103e62e`, so its changed-file list was not usable; the verifier used `git diff 103e62e`. | recorded (script behaviour) |
| O-1 | information (orchestrator) | `CLAUDE.md` still says 2.0.0; a hook refuses agents' edits. | closed 2026-12-19: on the human's instruction the orchestrator changed the number in `CLAUDE.md` (not independently re-verified; the file is excluded from git) |
| O-2 | information (orchestrator) | `tests/verification/FEAT-004/test_cycle2.py::test_changed_tracked_files_within_scope` compares the whole tree with commit `30df9ec` and fails since later tasks; no script runs it; unrelated to this task. | recorded |
| O-3 | information (orchestrator) | `tests/acceptance/FEAT-014/gen_stored.py` would regenerate the pre-D6 values if re-run; no test runs it. | recorded |

## Not executed / not verified

- The Sphinx build and reStructuredText validity of the README and `docs/index.rst`
  (docutils and Sphinx are not installed): not verified beyond a structure check.
- `scripts/verify-feature.sh` as one command, `--e2e`: not executed.
- A mutation check of the locked tests: not executed.
- The git tag `v2.1.0` (D4): created locally on the completion commit on the human's
  instruction (after this report was written); not pushed.
- Nothing was pushed or published.

## Final status

**COMPLETE AND VERIFIED** (verifier: CONDITIONAL PASS), F-01, F-02 and F-03 accepted
and O-1 closed by the human on 2026-12-19. Local tag `v2.1.0` on the completion commit; not pushed.
