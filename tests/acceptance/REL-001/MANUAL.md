# REL-001 manual acceptance (reading)

## V-01: the diff touches only the files of section 7 and the task's own tests and documents

Steps (reviewer, after the implementation and before Gate B or completion):

1. `git status --short` and `git diff --stat 103e62e` (add `git ls-files --others --exclude-standard` for new files).
2. Every changed or new path must be one of:
   - `ztlearn/__version__.py` (one line: the tuple),
   - `CHANGELOG.md`, `README.rst`, `docs/index.rst`,
   - the fourteen locked test files of spec section 7 (only the version test in each; AC-06 checks this mechanically),
   - follow-on changes of other suites' stored data that the human approved in the report of the acceptance-test author (if any),
   - `tests/acceptance/REL-001/**`, `docs/specifications/REL-001.*`, `.work/REL-001/**`, `docs/verification/REL-001-*.md`, and (by the orchestrator, on the
     human's instruction at completion) the version in the Project paragraph of `CLAUDE.md`.
3. No other file under `ztlearn/`, `examples/`, `benchmarks/`, `scripts/`, `setup.py` or `tests/unit|integration|regression` is changed.
4. For each of the fourteen files, read the diff: it replaces the body and docstring of one test function, keeps its name, and nothing else changes.
5. Read `CHANGELOG.md`: the 2.1.0 entry is accurate against the FEAT-001 to FEAT-015 commit messages (`git log --oneline 69cd74e..103e62e` or the first
   commit of the series) and wording is clear; no feature is claimed that does not exist; FEAT-016, FEAT-017 and REFAC-011 are not claimed.
6. Read the README section "2.1": the prose describes the layers and models correctly and the snippets are short and readable (AC-04 runs them).

Pass: all paths are in the list, step 4 shows nothing but the version tests, and the prose of steps 5 and 6 is accurate.
Record the result and the date in the completion report.

Not tested automatically (spec section 11): the wording quality of the changelog and README.
