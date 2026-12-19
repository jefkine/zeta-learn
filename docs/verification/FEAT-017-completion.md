# Completion report: FEAT-017

Steadier defaults and quieter output for the seq2seq example, and the top-level version
string. Medium risk. Base commit `ca25cee` (release 2.1.0), branch
`feat-017-steadier-example`. Written by the orchestrator on 2026-12-19. Evidence logs are
under `.work/FEAT-017/evidence/`.

## Implementation summary

- `Trainer.fit` and `Trainer.evaluate` take a last argument `log = True`. With
  `log = False` the call prints nothing (no `START:` / `FINISH:` / `TIMER:` lines, no
  progress bar) and returns the same statistics. A non-`bool` `log`, or `verbose = True`
  with `log = False`, raises `ValueError` before any batch.
- `LogIfBusy` (`ztlearn/utils/time_deco_utils.py`) binds the call to the wrapped function's
  signature and reads its `log` argument, by keyword or position; a function without a
  `log` argument is logged as before.
- `ztlearn/__init__.py`: one added line; `import ztlearn; ztlearn.__version__` is now the
  version string (finding F-01 of REL-001).
- `examples/text/seq2seq/seq2seq_transformer.py`: defaults `--lr 0.0003` and
  `--batch-size 32` (shown in the help text), `fit(..., log = False)`.
  `examples/text/shakespeare/shakespeare_gpt.py`: `fit(..., log = False)`.
- `CHANGELOG.md`: a `### Unreleased` section inside the 2.1.0 entry. One sentence in
  `README.rst` and a paragraph in `docs/source/ztlearn.dl.models.rst`.

## Changes made

| File | Change |
|---|---|
| `ztlearn/dl/models/trainer.py` | `log` on `fit` and `evaluate`, the check, docstrings |
| `ztlearn/utils/time_deco_utils.py` | `LogIfBusy` honours `log` |
| `ztlearn/__init__.py` | `from .__version__ import __version__` |
| the two text examples | as above |
| `CHANGELOG.md`, `README.rst`, `docs/source/ztlearn.dl.models.rst` | prose |
| `tests/unit/test_feat017_quiet_fit.py` | new (implementer) |
| `tests/acceptance/FEAT-017/` | new, locked (339 tests, 27 slow) |
| `tests/verification/FEAT-017/` | verifier's tests (121) and its V-01 runs |

Locked files of earlier tasks changed with the human's approval (D6), re-locked by the human
on 2026-12-19:

| File | Change |
|---|---|
| `tests/acceptance/REL-001/test_unchanged.py` | a list `LATER_CHANGES` (`ztlearn/__init__.py`, `trainer.py`, `time_deco_utils.py`) left out of the digest comparison with `103e62e`; every other library file stays pinned |
| `tests/acceptance/FEAT-015/test_unchanged.py` | a list `LATER_CHANGES` (`trainer.py`): for it the test checks only that the file exists |

## Verification

One cycle, by a fresh independent verifier given only the mechanical brief. Verdict:
**CONDITIONAL PASS** (`docs/verification/FEAT-017-verification.md`): every mandatory
criterion verified; no critical, high or medium finding. No remediation of code was needed.

| Suite | Executed | Passed | Failed | Skipped | Log |
|---|---|---|---|---|---|
| Acceptance FEAT-017 (incl. 27 slow) | 339 | 339 | 0 | 0 | `20261219T091229Z-verifier-acceptance.log` |
| Verifier's tests | 121 | 121 | 0 | 0 | `20261219T094327Z-verifier-verification.log` |
| Unit | 838 | 838 | 0 | 0 | `20261219T092721Z-verifier-unit.log` |
| Integration | 76 | 76 | 0 | 0 | `20261219T092728Z-verifier-integration.log` (1 warning) |
| Regression | 860 | 860 | 0 | 0 | `20261219T092738Z-verifier-regression.log` (4 warnings) |
| Earlier verifier's tests, FEAT-015 | 107 | 106 | **1** | 0 | `20261219T093116Z-verifier-verification.log` |
| Earlier verifier's tests, REL-001 | 34 | 33 | **1** | 0 | `20261219T093452Z-verifier-verification.log` |

The orchestrator checked each of these result lines in the logs. The verifier's first run of
its own tests printed `1 failed, 120 passed` (`20261219T090947Z-verifier-verification.log`):
a wrong assertion of its own, corrected in the test; the implementation was not changed.
The verifier reports the earlier verifiers' tests of FEAT-007 to FEAT-014 passed (`102`,
`53`, `110`, `40`, `55`, `126`, `103`, `53`); not re-checked by the orchestrator.

The two failures in earlier verifiers' tests:
- `tests/verification/FEAT-015/test_example_unchanged.py::test_files_listed_unchanged_have_no_diff`:
  it lists `trainer.py` as unchanged since `5182212`. Caused by this task, expected (D8).
- `tests/verification/REL-001/test_gaps.py::test_ztlearn_byte_identical_except_version`: it
  compares the whole tree with `103e62e` and already failed at `ca25cee`.

The implementer's runs before verification: unit `838 passed`
(`20261219T082005Z-run-unit.log`), integration `76 passed, 1 warning`
(`20261219T082011Z-run-integration.log`), regression `860 passed, 4 warnings`
(`20261219T082018Z-run-regression.log`), full acceptance `339 passed in 628.09s`
(`20261219T084226Z-run-acceptance.log`); the orchestrator checked these four lines. The
implementer also reports the quick sets of all 23 earlier suites passed; not re-checked.

All 24 acceptance locks printed `lock OK` (verifier; the orchestrator re-checked FEAT-017,
REL-001, FEAT-015 and REFAC-004; console output, not logged).

### Criteria

| Criterion | How | Verdict |
|---|---|---|
| AC-01 to AC-11 | tested (locked acceptance suite) | pass |
| V-01 | manually verified, twice (below) | pass |
| V-02 | verifier's reading of `git diff ca25cee` | pass |

No criterion is `formal` or `eval`.

### V-01 (manually verified)

`cd examples/text/seq2seq && OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MPLBACKEND=Agg ../../../.venv/bin/python seq2seq_transformer.py --seed N --show 0`, N = 1 to 8.
Valid exact match of the four epochs:

| Seed | Epochs 1 to 4 |
|---|---|
| 1 | 1.0000 1.0000 1.0000 1.0000 |
| 2 | 0.9995 1.0000 0.9920 0.9995 |
| 3 | 1.0000 0.9990 1.0000 1.0000 |
| 4 | 0.9675 0.9970 0.9995 0.9990 |
| 5 | 0.9990 0.9985 1.0000 1.0000 |
| 6 | 0.9955 0.9995 0.9995 0.9995 |
| 7 | 1.0000 0.9995 1.0000 1.0000 |
| 8 | 0.9985 1.0000 1.0000 1.0000 |

Orchestrator: `.work/FEAT-017/v01-orchestrator.txt`, 43 to 51 s per run. Verifier:
`tests/verification/FEAT-017/v01-runs.txt`, 37 to 46 s per run, the same values. Thresholds:
within 5 minutes; at least 0.95 from the second epoch on (lowest seen 0.9920); at least 0.99
at the last epoch (lowest seen 0.9990). All met. The sample is eight seeds; a ninth was not
tried. The verifier's machine was not idle (load average 2.6 to 5.5), which affects only the
times.

Beyond the locked tests the verifier checked: silence at the file-descriptor level and
identical statistics, parameters and generator state for `fit` and `evaluate` over
`Sequential`, `GPT` and `Transformer` (numpy both modes, torch); the logged output equal to
that of `ca25cee` apart from times; eleven invalid `log` values by keyword and position
leaving the model and the generator untouched and printing nothing; `LogIfBusy` on plain
functions, `*args` / `**kwargs`, keyword-only `log`, and the classical estimators;
`ztlearn.__version__` a `str` in fourteen import-order and backend cases; only the five
expected files under `ztlearn/` and `examples/` differing from `ca25cee`.

## Findings

| ID | Severity | Finding | Status |
|---|---|---|---|
| F-01 | LOW | `LogIfBusy` now raises `ValueError` for a non-`bool` `log` of any wrapped function that has a parameter named `log`; the changelog does not say so. No such function exists in the library besides `fit` and `evaluate`. | accepted by the human, 2026-12-19 |
| F-02 | LOW | D8 undecided: `tests/verification/FEAT-015/test_example_unchanged.py::test_files_listed_unchanged_have_no_diff` fails because it pins `trainer.py`; `tests/verification/FEAT-004/test_cycle2.py::test_objectives_trainer_only_expected_lines_removed` is expected to fail for the same reason and was not executed by anyone. | closed 2026-12-19: on the human's instruction the orchestrator took `trainer.py` out of the first test's list and bounded the second test's diff to `30df9ec..699b9b8` (one line and a comment each). Afterwards `scripts/test-verification.sh FEAT-015` printed `107 passed` (`20261219T103218Z-run-verification.log`) and `scripts/test-verification.sh FEAT-004` printed `1 failed, 47 passed` (`20261219T103347Z-run-verification.log`): the edited test passes; the one failure is `test_changed_tracked_files_within_scope`, which compares the whole tree with `30df9ec` and already failed before this task. Not independently re-verified. |
| F-03 | LOW | `tests/verification/REL-001/test_gaps.py::test_ztlearn_byte_identical_except_version` fails, as it did at `ca25cee`. | recorded |
| F-04 | LOW | The verifier's V-01 runs were on a machine that was not idle; values are deterministic, times are not. | recorded |
| F-05 | information | `CLAUDE.md` has no note on `log` or the version string (a hook refuses agents). | closed 2026-12-19: on the human's instruction the orchestrator added the note to `CLAUDE.md` (not independently re-verified; the file is excluded from git) |
| O-1 | information (orchestrator) | `tests/verification/REFAC-010/diff_script.py` was overwritten by accident by the acceptance-test author (it ran pytest over every file of `tests/verification/`). It is tracked, not part of this task. | closed 2026-12-19: restored by the orchestrator with `git checkout` on the human's instruction |
| O-2 | information (orchestrator) | The verifier read the two D6 diffs but did not run a mutated copy to show the relaxed pins still fail for other files; the locked FEAT-017 `test_changed_tests.py` does that (AC-09, passed). | recorded |

## Not executed / not verified

- `tests/verification/FEAT-004/test_cycle2.py` and the four other verifiers' tests listed in
  spec section 15 as already failing: not executed.
- The Sphinx build of the docs: not executed (Sphinx is not installed).
- `scripts/verify-feature.sh` as one command, `--e2e`: not executed.
- A mutation check of the locked tests: not executed.
- `GPT` and `Transformer` with `log = False` on torch in `auto` mode: not covered by the
  verifier's own tests.
- More than eight seeds for V-01.

## Final status

**COMPLETE AND VERIFIED** (verifier: CONDITIONAL PASS), F-02 and O-1 closed on the human's
instruction on 2026-12-19; F-01 accepted and F-05 closed by the human on 2026-12-19.
