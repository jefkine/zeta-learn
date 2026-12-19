# FEAT-017: Steadier defaults and quieter output for the seq2seq example, and the top-level version string

| Field | Value |
|---|---|
| Task ID | FEAT-017 |
| Risk class | medium (adds one argument to `Trainer.fit` and `Trainer.evaluate`) |
| Created | 2026-12-18 |
| Status | DRAFT (decisions accepted; awaiting acceptance tests and Gate A) |
| Base | `master` at `ca25cee` (release 2.1.0) |

## 1. Problem statement
Two findings of FEAT-015 were accepted as they were and left for later:

1. **Training is not steady for every seed.** With the defaults of
   `examples/text/seq2seq/seq2seq_transformer.py` (Adam, `--lr 0.001`, `--batch-size 64`,
   `--epochs 4`) the held-out exact match dips in the middle of the run and recovers: seed 2
   `1.0000, 0.9980, 0.8845, 0.9995`, seed 3 `0.9995, 0.9135, 1.0000, 1.0000`, seed 4
   `0.9900, 0.9340, 0.9800, 1.0000` (`.work/FEAT-015/v01-orchestrator.txt`). The default seed
   does not dip. A learner who changes the seed sees a model that seems to unlearn.
2. **The output is noisy.** `fit` is decorated with `LogIfBusy`, which always prints a
   `START:` line, a `FINISH:` line and a `TIMER:` line with blank lines around them, and `fit`
   prints a progress bar. The example calls `fit` once per epoch, so each `epoch i/n:` line is
   separated from the next by nine lines of log. The Shakespeare example has the same noise.
   `verbose` does not help: it switches between per-batch lines and the progress bar.

## 2. Functional requirements
| ID | Requirement |
|---|---|
| FR-01 | The example's default learning rate and number of epochs are changed so that the default run is steady for seeds 1 to 8 (section 10, V-01). Proposed from trials: `--lr 0.0003`, `--batch-size 32`, epochs unchanged at 4. |
| FR-02 | `Trainer.fit` and `Trainer.evaluate` take `log = True`. With `log = False` they print nothing at all: no `START:` / `FINISH:` / `TIMER:` lines, no progress bar, no blank lines. Results are unchanged. |
| FR-03 | With `log = True` (the default) the printed output of `fit` and `evaluate` is exactly what it is today, for `verbose` `False` and `True`. |
| FR-04 | The seq2seq example and the Shakespeare example call `fit` with `log = False`, so their output is the run line, the `epoch i/n:` lines and the samples or generated text. |
| FR-05 | After `import ztlearn`, `ztlearn.__version__` is the version string (today it is the submodule; finding F-01 of REL-001). `from ztlearn.__version__ import VERSION, __version__` keeps working, and `setup.py` keeps reading the file. |

## 3. Non-functional requirements
- **Compatibility.** Existing calls print and return what they do today. `log` is the last
  argument of both methods.
- **Performance.** The default example run stays well within 5 minutes (trial: about 42 s
  with 4 threads, against about 30 s today).

## 4. Public interface
```text
Trainer.fit(train_data, train_label, batch_size, epochs, validation_data = (), shuffle_data = True,
            verbose = False, log = True)
Trainer.evaluate(<its arguments of today>, verbose = False, log = True)

    log = True   as today
    log = False  nothing is printed by the call (verbose = True then raises ValueError: the two contradict)

LogIfBusy     reads the wrapped call's `log` argument, given by keyword or by position
              (bound with the wrapped function's signature); a function without a `log`
              argument is logged as today.

examples/text/seq2seq/seq2seq_transformer.py    --lr default 0.0003, --batch-size default 32 (other defaults unchanged)

ztlearn/__init__.py     from .__version__ import __version__      (one added line)
    import ztlearn; ztlearn.__version__                      -> '2.1.0' (a str, equal to the module's string)
    from ztlearn.__version__ import VERSION, __version__     -> as today
    sys.modules['ztlearn.__version__']                       -> the module, as today
    import ztlearn.__version__ as m                          -> NOT supported any more: Python binds the package attribute,
                                                                which is now the string (documented in the changelog)
```

## 5. Inputs, outputs and state changes
| Input | Expected output / state change |
|---|---|
| `model.fit(x, y, batch_size, epochs, log = False)` | returns the same statistics as with `log = True` from the same weights and seed; standard output and standard error are empty |
| `model.evaluate(x, y, log = False)` | the same |
| `model.fit(..., verbose = True, log = False)` | `ValueError` before any batch is run |
| `log` not a `bool` | `ValueError` before any batch is run |
| default example run | lines: the run line, four `epoch i/4:` lines, the sample lines; no other line |
| `import ztlearn; ztlearn.__version__` | the `str` `'.'.join(map(str, VERSION))` |

## 6. Architectural constraints
- The change is in `ztlearn/dl/models/trainer.py`, `ztlearn/utils/time_deco_utils.py` and one
  line of `ztlearn/__init__.py` only; `train_on_batch`, `test_on_batch`, `predict`, the engines and `Sequential` are not
  touched. `LogIfBusy` stays a general decorator (it must still work on a function with no
  `log` argument).
- Library rules as everywhere. No new dependency.
- No optimizer feature is added (no warm-up, no gradient clipping): the steadiness comes from
  the example's settings alone (see D1).

## 7. Affected components and dependencies
| Component | Change | Risk of side effects |
|---|---|---|
| `ztlearn/dl/models/trainer.py` | `log` argument on `fit` and `evaluate` | every caller of `fit` (default unchanged) |
| `ztlearn/utils/time_deco_utils.py` | `LogIfBusy` honours `log` | other decorated functions, if any (search) |
| `examples/text/seq2seq/seq2seq_transformer.py` | two defaults, `log = False` | FEAT-015 example tests |
| `examples/text/shakespeare/shakespeare_gpt.py` | `log = False` | FEAT-008 example tests |
| `ztlearn/__init__.py` | one import line (FR-05) | code that did `import ztlearn.__version__ as m` (search) |
| `CHANGELOG.md` | a `### Unreleased` sub-section (see D6) | REL-001 `test_changelog.py` |
| `docs/source/*.rst`, README training paragraph | one sentence | none |

Locked tests that may need an approved change (the search decides):
- **`tests/acceptance/REL-001/test_unchanged.py` pins every file under `ztlearn/` except
  `__version__.py` to its digest of `103e62e`.** That criterion (REL-001 AC-05) was right for
  the release commit but blocks every later library change; this is the first task to meet
  it. It must stop pinning the three files this task changes, or be bounded to the release
  (D6). `tests/verification/REL-001/test_gaps.py` has a similar comparison.
- `tests/acceptance/REL-001/test_changelog.py` requires the first `## ` heading of
  `CHANGELOG.md` to equal the installed version: an entry for unreleased changes must not
  break it (D6).
- `tests/acceptance/FEAT-015/test_unchanged.py` and `FEAT-014` stored digests pin
  `trainer.py` as unchanged since their base commit (`files_5182212.json` lists it).
- `tests/acceptance/FEAT-015/test_example.py` and `FEAT-008` example tests: they parse the
  `epoch` lines and should tolerate fewer other lines, but may pin a default or a `fit` call.
- REFAC-004 `test_batches.py` and others that read what `fit` / `evaluate` print: must pass
  unchanged (FR-03).

**Before Gate A the acceptance-test author searches every locked suite and the verifiers'
tests for pins on `trainer.py`, `time_deco_utils.py`, the printed output of `fit` and the two
examples, and reports each needed change for approval.**

## 8. Edge cases and failure paths
- Invalid input: `log` not a `bool`; `verbose = True` with `log = False`.
- `fit` raising an error inside the call with `log = False`: the error propagates; nothing is printed.
- `LogIfBusy` on a function without `log`, and with `log` passed by position: handled.
- `ztlearn.__version__` must be the string whether or not the submodule was imported first,
  and in a fresh interpreter on both backends.
- Missing data / permissions / dependency failure / concurrency: n/a.

## 9. Error handling requirements
`ValueError` naming `log` (and `verbose`), raised before any batch. Nothing is swallowed.

## 10. Acceptance criteria
| ID | Criterion (Given / When / Then) | Level | Test type | Test(s) |
|---|---|---|---|---|
| AC-01 | `fit` and `evaluate` have `log` as their last argument with default `True`; their other arguments and defaults are those of `ca25cee`. | MANDATORY | acceptance | `tests/acceptance/FEAT-017/test_interface.py` |
| AC-02 | With `log = False`, `fit` and `evaluate` write nothing to standard output or standard error (captured at the file-descriptor level), with and without validation data, and return statistics equal to those of a `log = True` call from the same weights and seed; on numpy in both modes, and on torch. | MANDATORY | acceptance | `test_quiet.py` |
| AC-03 | With `log = True` and with `log` omitted, the captured output of `fit` and `evaluate` equals the output stored from `ca25cee` after the time stamps and durations are replaced by a placeholder, for `verbose` `False` and `True`. | MANDATORY | acceptance | `test_logged.py` |
| AC-04 | Errors: `log` of `None`, `0`, `'no'` and `verbose = True` with `log = False` raise `ValueError` naming `log` before any batch is run (no parameter changes, no draw from the generator). | MANDATORY | acceptance | `test_errors.py` |
| AC-05 | `LogIfBusy` on a plain function without a `log` argument prints the three lines as today; on a function with `log`, passed by keyword or by position, it prints nothing for `False`. | MANDATORY | acceptance | `test_decorator.py` |
| AC-06 | Seq2seq example: `--help` shows the defaults `0.0003` (`--lr`) and `32` (`--batch-size`); a tiny run prints only the run line, the `epoch i/n:` lines and `--show` lines (no line containing `START:`, `FINISH:`, `TIMER:` or `Computing`, no empty line); the option list and error exits are those of FEAT-015. | MANDATORY | acceptance | `test_example_seq2seq.py` |
| AC-07 | Shakespeare example: a tiny run prints none of `START:`, `FINISH:`, `TIMER:`, `Computing`; its `epoch` lines and generated text are as specified in FEAT-008. | MANDATORY | acceptance | `test_example_shakespeare.py` |
| AC-11 | `import ztlearn; ztlearn.__version__` is a `str` equal to `ztlearn.__version__` of the module file's string and to the dotted `VERSION`, in a fresh subprocess, with the submodule imported before and after, on numpy and with `ZTLEARN_BACKEND=torch`; `from ztlearn.__version__ import VERSION, __version__` works; `python setup.py --version` prints the same; on numpy `import ztlearn` still does not import torch. | MANDATORY | acceptance | `test_version_string.py` |
| AC-08 | Static and docs: only the files of section 7 differ from `ca25cee` under `ztlearn/` and `examples/` (digests); the docstrings of `fit` and `evaluate` and one `.rst` page describe `log`. | MANDATORY | acceptance | `test_static_docs.py` |
| AC-09 | Changed locked tests: only approved lines differ. | MANDATORY | acceptance | `test_changed_tests.py` |
| AC-10 | Unit, integration, regression, `tests/test_conv_pool.py` and the quick set of every earlier acceptance suite pass, each in its own subprocess (`slow`). | MANDATORY | acceptance | `test_suites.py` |
| V-01 | Steadiness: the example at its defaults with `--seed 1` to `--seed 8` (`--show 0`, 4 threads). Every run: finishes within 5 minutes; the valid exact match is at least 0.95 at every epoch from the second on and at least 0.99 at the last. Run by the orchestrator and again by the verifier; all sixteen runs recorded. | MANDATORY | manual | `MANUAL.md` |
| V-02 | Reading: the diff touches only the files of section 7. | MANDATORY | manual | `MANUAL.md` |

V-01 is a manual criterion and not an `eval`: it is eight fixed, deterministic runs of a
training script, not a rate measured over held-out cases with a grader. Its sample is small:
eight seeds passing does not show that every seed will.

## 11. Testing strategy
Acceptance tests capture output at the file-descriptor level (the progress bar may write
without a newline). The steadiness runs take about 45 s each and are manual (V-01), so they do
not slow the suite. Implementer's unit tests for `LogIfBusy` and `fit(log = False)`.

Trials behind FR-01 (orchestrator, 2026-12-18, 4 threads, the valid exact match of each
epoch, no evidence log, not part of the delivery). "Worst later" is the lowest value from the
second epoch on.

| Setting | Seeds | Worst later | Worst last epoch | Notes |
|---|---|---|---|---|
| today: lr 0.001, batch 64, 4 epochs | 1 to 4 | 0.8845 | 0.9995 | dips mid-run for seeds 2, 3, 4 |
| lr 0.0005, batch 64, 6 epochs | 1 to 8 | **0.8020** | **0.8020** | seed 7: `1.0000 0.9610 0.9985 0.9980 1.0000 0.8020`; rejected |
| lr 0.001, batch 128, 8 epochs | 1 to 4 | 0.9805 | 0.9990 | first epoch as low as 0.6190; about 57 s |
| **lr 0.0003, batch 32, 4 epochs** | **1 to 8** | **0.9920** | **0.9990** | lowest first epoch 0.9675; about 42 s; **proposed** |
| gradient-norm clipping at 1.0 (throw-away patch), lr 0.001, 4 epochs | 2, 3, 4, 7 | 0.9570 | 0.9770 | no clear gain |
| clipping at 1.0, lr 0.0005, 6 epochs | 2, 3, 4, 7 | 0.9850 | 0.9980 | steadier than without, four seeds only |
| clipping at 0.5, lr 0.001, 4 epochs | 2, 3, 4, 7 | 0.8655 | 0.9760 | worse |

The eight runs of the proposed setting: seed 1 `1.0000 1.0000 1.0000 1.0000`, seed 2
`0.9995 1.0000 0.9920 0.9995`, seed 3 `1.0000 0.9990 1.0000 1.0000`, seed 4
`0.9675 0.9970 0.9995 0.9990`, seed 5 `0.9990 0.9985 1.0000 1.0000`, seed 6
`0.9955 0.9995 0.9995 0.9995`, seed 7 `1.0000 0.9995 1.0000 1.0000`, seed 8
`0.9985 1.0000 1.0000 1.0000`.

What the trials do and do not show: halving the learning rate at the same batch size did not
remove the dips (it moved one to the last epoch); a rate of 0.0003 with batches of 32 gave no
dip in eight seeds. Eight seeds is a small sample: a ninth could still dip. Gradient clipping
was tried with a throw-away patch (deleted) and did not clearly help on its own.

## 12. Security and privacy
N/A: printing and two default values.

## 13. Risk assessment *(high risk only)*
n/a

## 14. Rollback / recovery plan *(high risk only)*
n/a

## 15. Assumptions and open questions
| # | Decision | Recommendation | Why |
|---|---|---|---|
| D1 | How to make training steady | Change the example's defaults to lr 0.0003 and batch size 32 (4 epochs as today) | The only setting of those tried that gave no dip in eight seeds, at the cost of about 12 s. My first proposal (lr 0.0005, 6 epochs) failed on seed 7, and a throw-away trial of gradient clipping did not clearly help, so adding an optimizer feature for this is not justified by the evidence. Learning-rate warm-up was not tried (the library has none); it would be its own task. |
| D2 | How to make `fit` quiet | A `log = True` argument on `fit` and `evaluate` | It helps every user, not only this example. `verbose` already means something else (per-batch lines), so giving it a third value would be confusing. Writing the training loop by hand in the example avoids the library change but leaves the Shakespeare example and every user script noisy. |
| D3 | `verbose = True` with `log = False` | `ValueError` | The two ask for opposite things; an error is clearer than a silent choice. |
| D4 | Also quiet the Shakespeare example | Yes, if the FEAT-008 tests allow it without more than a small approved change | Same noise, same fix. If the search finds heavy pins, do the seq2seq example only and say so. |
| D6 | The REL-001 pins that block later work | (a) REL-001 `test_unchanged.py` keeps pinning every file under `ztlearn/` except the files named in a short list inside that test, to which an approved later task adds names (this task adds `ztlearn/__init__.py`, `ztlearn/dl/models/trainer.py`, `ztlearn/utils/time_deco_utils.py`). (b) `CHANGELOG.md` records these changes under a `### Unreleased` sub-heading placed below the `## 2.1.0` heading line, so the first `## ` heading still equals the installed version. | The smallest change that keeps the release check meaningful for every other file. The exact test diff is shown to the human at Gate A. |
| D7 | Fix the top-level version string here (FR-05) | Yes, one import line | The human asked for it together with this task. The one form that stops working, `import ztlearn.__version__ as m`, is rare and is named in the changelog. |
| D5 | V-01 thresholds | Eight seeds; at least 0.95 from the second epoch on; at least 0.99 at the last | The worst value seen for the proposed setting from the second epoch on is 0.9920 and the worst last epoch 0.9990, so the thresholds leave room without accepting a dip like today's 0.88. |

- Assumption: the results of a run do not depend on the machine's load (they are deterministic for a seed on one backend); only the time does.
- D1 to D5 accepted by the human as recommended and D7 (the version string) requested by the human, 2026-12-19 ("proceed with the follow-up and the small loose end"). D6 is for the human at Gate A, with the exact diff.
- Result of the search (acceptance-test author, 2026-12-19; digests, line pins, git-based
  comparisons, listings, output readers, version readers):
  - Locked tests the task breaks, with the prepared change (D6 (a), for the human at Gate A):
    `tests/acceptance/REL-001/test_unchanged.py` (a list `LATER_CHANGES` of the three library
    files, excluded from the digest comparison; a missing file and an added file still
    fail) and `tests/acceptance/FEAT-015/test_unchanged.py` (a list `LATER_CHANGES` with
    `trainer.py`; for it the test only checks the file exists; stored digests untouched).
  - `tests/acceptance/FEAT-014/files_6b848b0.json` does not list `trainer.py`: no change.
  - Nothing pins the signatures of `fit` / `evaluate`, the examples' `--lr` / `--batch-size`
    defaults, or the extra printed lines; the version tests accept a `str` at the top level.
  - Constraints for the implementation: the README's 2.1 section must keep exactly two
    `.. code-block:: python` snippets; `CHANGELOG.md` must not contain `FEAT-016`,
    `FEAT-017` or `REFAC-011` and every backticked identifier in it must exist in the
    library source (verifier's test of REL-001); `trainer.py` must not contain `sparse` or
    `scce` (FEAT-004).
  - Verifiers' tests (not locked, not changed; the author's hook allows it to write only
    under `tests/acceptance`): `tests/verification/FEAT-015/test_example_unchanged.py::test_files_listed_unchanged_have_no_diff`
    lists `trainer.py` and will fail after this task;
    `tests/verification/FEAT-004/test_cycle2.py::test_objectives_trainer_only_expected_lines_removed`
    counts removed lines of `trainer.py` since `30df9ec` and will fail. **D8, for the human:
    whether the orchestrator makes the two minimal edits** (drop `trainer.py` from the first
    list; bound the second diff to the FEAT-004 delivery, `30df9ec..699b9b8`, which gives the
    3 removed lines the test expects) **or they are left failing and recorded.**
  - Already failing at `ca25cee`, unrelated to this task (verifiers' tests, run by no
    script): `FEAT-004/test_cycle2.py::test_changed_tracked_files_within_scope`,
    `REFAC-002/test_gaps.py::test_sgd_batch_mean_and_grad_cleared`,
    `REFAC-003/test_gaps.py::test_no_escape_hatch`,
    `REFAC-009/test_gaps.py::test_unit_suites_pass_on_torch_auto_with_exact_count`,
    `REL-001/test_gaps.py::test_ztlearn_byte_identical_except_version` (compares the whole
    tree with `103e62e`, so it failed as soon as REL-001 was committed).
- Accident during the search: the author ran pytest over every file of `tests/verification/`,
  which executed the script `tests/verification/REFAC-010/diff_script.py` with itself as its
  output path and overwrote it. The file is tracked; `git checkout -- <file>` restores it.
  The author's hook refused that command, so it is left for the human.
- Interpretations made by the tests: the help text of `--lr` contains `0.0003` and that of
  `--batch-size` contains `32` (the help strings must show the defaults); any non-`bool`
  `log` (also `1` and `0.0`) is a `ValueError` whose message contains `log`, and for
  `verbose = True` with `log = False` also `verbose`; the docstrings of `fit` and `evaluate`
  say `log`, `False` and one of print / output / quiet / silent; one `.rst` page names `fit`,
  `evaluate`, `log` and `False` close together; D6 (b): `CHANGELOG.md` has a
  `### Unreleased` section inside the 2.1.0 entry naming `log`, `fit`, `evaluate`,
  `__version__` and the text `import ztlearn.__version__ as`; the example's output is
  exactly the run line, the epoch lines and the `--show` lines (no blank line, no carriage
  return); the expected version string is read from the `VERSION` line, not fixed at 2.1.0.
- Check before Gate A: on the real tree (feature missing) the FEAT-017 quick set printed
  `250 failed, 62 passed, 27 deselected` (`.work/FEAT-017/evidence/20261219T080232Z-run-acceptance.log`);
  with the two prepared edits REL-001 printed `236 passed, 26 deselected`
  (`.work/REL-001/evidence/20261219T080156Z-run-acceptance.log`) and FEAT-015
  `553 passed, 6 deselected` (`.work/FEAT-015/evidence/20261219T075952Z-run-acceptance.log`).
  The author reports the new suite passed against a correct state built in a temporary copy
  outside the repository (deleted), before its last edits to the AC-09 tests, which were
  re-run on the real tree (16 passed). The orchestrator built no reference of its own. The
  27 slow tests were not executed. No mutation check was run.

## 16. Approvals
| Gate | By | Date | Notes |
|---|---|---|---|
| A: spec + acceptance tests locked | | | via `scripts/lock-acceptance.sh` for FEAT-017 and each changed suite |
| B: human acceptance (if required) | | | not required |

## 17. Traceability (filled during delivery)
| Req | AC | Implementation files | Tests | Evidence log | Verdict |
|---|---|---|---|---|---|
