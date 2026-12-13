# REFAC-009: Backend-neutral unit and regression tests

| Field | Value |
|---|---|
| Task ID | REFAC-009 |
| Risk class | medium |
| Created | 2026-12-13 |
| Status | DRAFT |
| Source | Open condition of REFAC-008 (V-01): the earlier unit and regression suites do not run on the torch backend |
| Builds on | commit `e52c32d` (`master`) |

## 1. Problem statement

`tests/unit` and `tests/regression` (368 tests) were written against numpy arrays. With
`ZTLEARN_BACKEND=torch`, 191 of them fail and 177 pass, in both differentiation modes
(`.work/REFAC-008/evidence/v01-torch-manual.log`). Every failure examined comes from the test,
not the library: numpy arrays passed straight to layers, activations and objectives, results
compared with numpy types, numpy functions and attributes used on results. The torch backend
is therefore checked only by its own conformance suite (REFAC-008), and not by the tests that
are run on every change.

This task rewrites those tests so that the same test, unchanged in what it checks, runs on
whichever backend is active, and the suites pass on numpy and on torch in both modes.

## 2. Functional requirements

| ID | Requirement |
|---|---|
| FR-01 | `tests/unit` and `tests/regression` pass with the numpy backend exactly as now: same test ids, same expected values. |
| FR-02 | The same suites pass with `ZTLEARN_BACKEND=torch`, in `manual` and in `auto` mode, with no test skipped, deselected or expected to fail. |
| FR-03 | A test that checks something which exists only on the numpy backend (ztlearn's tape, `TapeEngine`, internals of `numpy_backend`) stays numpy-only: it selects the numpy backend for its own duration through one shared fixture and restores the previous backend. Such tests are few, listed, and each has a stated reason. |
| FR-04 | No test is weakened: no assertion removed, no tolerance loosened, no expected value changed, no test deleted. |
| FR-05 | The tests keep detecting faults, on each backend. |
| FR-06 | A defect of the library that the rewritten tests expose on torch is fixed as a bug: regression test shown failing first, then the fix. |

Out of scope: `tests/test_conv_pool.py` (it compares with the numpy reference implementation
by design); `tests/integration`; the locked acceptance suites; running the suites on torch
from `scripts/config.sh` or CI (human-owned files; proposed text is supplied); making layers,
activations and objectives accept numpy arrays on torch (by design they take the backend's
arrays); GPU.

## 3. Non-functional requirements

- **Run time.** The numpy run of `tests/unit` and `tests/regression` stays under 30 seconds
  on this machine; each torch run under 60 seconds.
- **No library behaviour change on numpy**: REFAC-007's recorded numbers still pass.
- **Dependencies.** The numpy run must still work with torch not installed: no test module
  under `tests/unit` or `tests/regression` imports `torch`.

## 4. Test design rules

### 4.1 How a test becomes backend-neutral

- Inputs handed to library components are made with the backend (`B.asarray(...)`), not passed
  as numpy arrays. Results are converted with `B.to_numpy(...)` before numpy comparisons.
- Result types are compared by name (`B.dtype(x) == 'float64'`), not with numpy type objects.
- Identity and aliasing checks use backend-neutral forms: `x is y` only between objects the
  library returned; "the value was written in place" is asserted only where the contract
  promises it for every backend, otherwise the test asserts the returned value.
- Shared helpers (`tests/unit/conftest.py`, `gradcheck.py`, `layer_adapter.py`) hold the
  conversions, so that individual tests change little. Helpers do not write into arrays in
  place (`parameter.value[...] = ...`); they assign.
- The helpers and tests do not ask which backend is active (`B.get_backend`) and contain no
  branch on the backend, with one exception: the numpy-only fixture of 4.2.
- Finite differences stay computed in float64 by the test itself.

### 4.2 Numpy-only tests

- One fixture, named `numpy_only`, defined in `tests/unit/conftest.py` (and made available to
  `tests/regression` if a regression test needs it): it calls `B.set_backend('numpy')`, yields,
  and restores the backend that was active.
- A numpy-only test or module requests it (`pytest.mark.usefixtures('numpy_only')` or as an
  argument). Nothing else may change the backend in these suites.
- `tests/unit/NUMPY_ONLY.md` lists every numpy-only test (or module) with one line of reason.
  Allowed reasons: it tests ztlearn's tape (`ztlearn.autodiff`) or `TapeEngine`; it tests an
  internal of `ztlearn.backend.numpy_backend` or the reference module; it tests numpy's global
  random state being left alone.
- At most 50 of the collected tests are numpy-only. If the implementer finds that more are
  needed, it stops and reports; the limit is not raised without the human.

### 4.3 What must not change

- The set of test ids collected from `tests/unit` and `tests/regression` at `e52c32d` (368,
  stored by the acceptance tests) is still collected; tests may be added, none removed or
  renamed. In particular the ids used by the locked REFAC-004 suite stay:
  `test_layer_gradients.py::test_input_gradient[Dense]`,
  `test_layer_gradients.py::test_parameter_gradient[Dense-weights]`,
  `test_activation_gradients.py::test_derivative[tanh]`,
  `test_objective_gradients.py::test_derivative[MeanSquaredError]`,
  `test_optimizer_steps.py::test_three_steps[sgd]`.
- No file under `tests/unit/` contains the text `skip` or `xfail` (locked REFAC-004 rule).
- Literal expected values and tolerances in the tests are unchanged, except where a value is
  moved into a helper unchanged.
- `tests/regression/test_objectives_3d.py` has one conditional skip today: its test that the
  objectives of commit `aba47bc` were wrong loads that old module from the untracked `.work/`
  directory and is skipped when the file is absent (as on any clone). The old module
  (`git show aba47bc:ztlearn/objectives.py`, unchanged) is committed next to the test, under
  `tests/regression/data/`, and the skip is removed, so that the test always runs. This makes
  the test stricter, not weaker.

## 5. Inputs, outputs and state changes

Test files and their helpers change. Library files change only for FR-06.

## 6. Architectural constraints

- Files that may change: `tests/unit/**`, `tests/regression/**`. For FR-06 only:
  `ztlearn/backend/torch_backend.py`, `ztlearn/backend/torch_engine.py`, and other library
  files where the defect is there, each listed with its reason.
- Not changed: `tests/acceptance/**` of earlier tasks, `tests/integration/**`,
  `tests/test_conv_pool.py`, `pytest.ini`, `scripts/**`, `.claude/**`, `CLAUDE.md`.
- Code style of `CLAUDE.md`.

## 7. Affected components and dependencies

24 test files and 3 helper modules under `tests/unit`, 1 file under `tests/regression`.
Failures on torch per file at `e52c32d`: `test_layer_gradients.py` 69,
`test_slice3_built_once_and_float.py` 25, `test_autodiff_engine.py` 14,
`test_activation_gradients.py` 13, `test_slice2_optimizers_batches.py` 12, `test_b_slice.py`
10, `test_a2_recurrent.py` 7, `test_differentiation_engines.py` 6, `test_backend_phase4.py` 6,
`test_slice_b_recurrent.py` 5, `test_autodiff_layers.py` 5, `test_a1_layers.py` 5,
`test_known_bugs.py` 3, `test_backend_extras.py` 3, `test_parameter_and_step.py` 2,
`test_c_utils_and_ml.py` 2, and 1 each in `test_save_load.py`,
`test_r1_recurrent_default_activation.py`, `test_objective_gradients.py`,
`tests/regression/test_objectives_3d.py`.

The locked suites of REFAC-004 to REFAC-008 run `tests/unit` and `tests/regression` as
subprocesses in the default configuration and with `ZTLEARN_DIFF=auto`, and sabotage the
library to check that named unit tests fail.

## 8. Edge cases and failure paths

- Tests that start a fresh process: the child inherits `ZTLEARN_BACKEND`; a test about the
  numpy default must set its child's environment itself.
- Tests that monkeypatch a backend function: patch through the active backend or be numpy-only.
- Tests that compare with `B.random_state` draws or literal seeded values: the same seed gives
  different draws on the two backends through `B.seed`; literal values from `B.seed` are
  numpy-only or compared in a backend-neutral way (shape, repeatability), without changing
  what is asserted on numpy.
- 177 tests already pass on torch; they must not be made numpy-only without need.

## 9. Error handling requirements

No warning filters are added. No broad `except` in tests or helpers.

## 10. Acceptance criteria

Tests are in `tests/acceptance/REFAC-009/`. Runs of the suites are subprocesses (`slow`).

| ID | Criterion | Level | Test type |
|---|---|---|---|
| AC-01 | Default configuration: `pytest tests/unit tests/regression -q -rA` exits 0; every result is PASSED (no failed, error, skipped, xfailed, xpassed). | MANDATORY | acceptance |
| AC-02 | `ZTLEARN_BACKEND=torch`: the same command exits 0 with every result PASSED. | MANDATORY | acceptance |
| AC-03 | `ZTLEARN_BACKEND=torch ZTLEARN_DIFF=auto`: the same. Also `ZTLEARN_DIFF=auto` on numpy: the same. | MANDATORY | acceptance |
| AC-04 | Every test id of the stored list of 368 ids collected at `e52c32d` is collected now, in each of the four configurations. | MANDATORY | acceptance |
| AC-05 | Numpy-only tests (4.2): the fixture `numpy_only` exists in `tests/unit/conftest.py`; the number of collected tests that use it (from `pytest --fixtures-per-test` or an equivalent collection hook) is at most 50; `tests/unit/NUMPY_ONLY.md` exists and names every file that has a numpy-only test; outside the body of that fixture no call of `set_backend` or `get_backend` appears under `tests/unit` or `tests/regression` (syntax-tree scan). | MANDATORY | acceptance |
| AC-06 | With `ZTLEARN_BACKEND=torch`, a test that does not use `numpy_only` runs with `B.get_backend() == 'torch'` during its call phase, and a test that uses it runs with `'numpy'` and the backend is `'torch'` again afterwards (checked with a small plugin or conftest hook supplied by the acceptance test, not by editing the unit tests). At least 318 of the 368 stored ids run with `'torch'`. | MANDATORY | acceptance |
| AC-07 | Static: no file under `tests/unit/` or `tests/regression/` imports `torch`; none contains the text `skip` or `xfail`; none contains `filterwarnings`. | MANDATORY | acceptance |
| AC-08 | Fault detection on numpy is kept: the locked REFAC-004 suite's sabotage tests still pass (run as part of AC-11). | MANDATORY | acceptance |
| AC-09 | Fault detection on torch: with `ZTLEARN_BACKEND=torch` and the library sabotaged in a scratch copy (the mechanism of the REFAC-004 carried suite), each of these makes the named test fail while it passes unsabotaged: wrong `Dense` input gradient → `test_input_gradient[Dense]`; wrong `Dense` weight gradient → `test_parameter_gradient[Dense-weights]`; wrong `tanh` derivative → `test_derivative[tanh]`; wrong mean-squared-error derivative → `test_derivative[MeanSquaredError]`; wrong SGD step → `test_three_steps[sgd]`. And a fault placed in `torch_backend` only (its `tanh` returning a wrong value) makes `test_derivative[tanh]` or another activation test fail with `ZTLEARN_BACKEND=torch` while the numpy run still passes. | MANDATORY | acceptance |
| AC-10 | With torch made unimportable (meta-path blocker in a `sitecustomize` or `-c` wrapper), the default run of AC-01 still exits 0 with every result PASSED. | MANDATORY | acceptance |
| AC-11 | Earlier suites unchanged (`slow`): `tests/acceptance/REFAC-008` passes in the default configuration (it runs REFAC-004 to REFAC-007), and `tests/integration` and `tests/test_conv_pool.py` pass. | MANDATORY | acceptance |
| V-01 | No test was weakened (FR-04): the verifier reads the diff of `tests/unit` and `tests/regression` against `e52c32d` and confirms that no assertion was removed, no tolerance loosened and no literal expected value changed, and that each numpy-only reason in `NUMPY_ONLY.md` is one of the allowed reasons and true. | MANDATORY | verifier reading |
| V-02 | Every library change is a defect fix with a regression test that was shown failing first (log cited), or there is none. | MANDATORY | verifier reading |
| V-03 | Run times of section 3, reported. | OPTIONAL | orchestrator measurement |

## 11. Testing strategy

- **Acceptance**: the suites themselves are the subject; the acceptance tests run them in four
  configurations, check which backend each test really ran on, and check by sabotage that
  they still detect faults on each backend.
- **Why rewriting existing tests is justified** (test-integrity rule): the tests assert
  properties of the library that hold on every backend, but express them through numpy-only
  operations. The rewrite changes how values are created and compared, not what is asserted.
  Expected values do not change. The human's lock of this spec is the approval for rewriting
  the files listed in section 7.
- **Regression**: the locked suites of REFAC-004 to REFAC-008 (AC-11).
- **Not tested automatically**: V-01 to V-03.

## 12. Security and privacy

None. No network, no personal data.

## 13. Risk assessment *(high risk only)*

Not high risk.

## 14. Rollback / recovery plan *(high risk only)*

Not high risk. One commit on its own branch.

## 15. Assumptions and open questions

- Assumption: the backend is chosen per run through `ZTLEARN_BACKEND`, not by parametrising
  each test over backends; this keeps the test ids that the locked REFAC-004 suite names.
- Assumption: numpy-only tests still run (and pass) in a torch run, on the numpy backend, so
  that the rule "no skipped test under `tests/unit`" holds. AC-06 makes the count visible.
- Assumption: at most 50 numpy-only tests. Estimate: 24 tape tests, about 5 `TapeEngine`
  tests, and tests of numpy-backend internals.
- Assumption: `scripts/config.sh` is not changed; proposed commands for running the suites on
  torch are supplied for the human.
- Interpretations made by the acceptance tests (recorded before Gate A):
  - The `numpy_only` fixture itself may call `get_backend` (to restore the previous backend)
    and `set_backend`; no other code in the two suites may.
  - AC-05 counts numpy-only tests from each test's fixture names in a collection run, and
    checks that the base name of every file with such a test appears in `NUMPY_ONLY.md`.
    Whether each stated reason is true is left to V-01.
  - AC-06 also requires the backend to be torch at the end of each ordinary test and after
    its teardown; the count of 318 is taken over the stored ids. It passes vacuously until
    the fixture is used.
  - AC-07 scans the `.py` files of both suites for the texts; `NUMPY_ONLY.md` is not scanned.
  - AC-08 selects the REFAC-004 sabotage tests by name (`-k ac27`, 6 tests).
  - AC-09 injects its faults by exact text into a scratch copy: `Dense.backward` (input and
    weight gradient times 1.01), the `TanH` derivative, the mean-squared-error derivative,
    `SGD.update_rule` (`lr` doubled) and `torch_backend.tanh`. If a library fix (FR-06)
    changes one of those lines the injection reports a missing anchor: that is a stale test,
    to be reported to the human, not a failure of the work.
  - The torch-only fault must make a test of `test_activation_gradients.py` fail on torch.
  - The run-time limits of section 3 have no acceptance test (V-03).
- Proof assumption: none. No criterion is `formal` or `eval`.

## 16. Approvals

| Gate | By | Date | Notes |
|---|---|---|---|
| A: spec + acceptance tests locked | | | via `scripts/lock-acceptance.sh`; includes approval to rewrite the test files of section 7 |
| B: human acceptance (if required) | | | Not required (medium risk) |

## 17. Traceability (filled during delivery)

| Req | AC | Implementation files | Tests | Evidence log | Verdict |
|---|---|---|---|---|---|
| FR-01 | AC-01, AC-04, AC-10, AC-11 | | | | |
| FR-02 | AC-02, AC-03, AC-06 | | | | |
| FR-03 | AC-05, AC-06 | | | | |
| FR-04 | AC-04, V-01 | | | | |
| FR-05 | AC-08, AC-09 | | | | |
| FR-06 | V-02 | | | | |
