# REFAC-004: what was carried from the REFAC-002 and REFAC-003 acceptance suites

Copied on 2026-12-12 from `tests/acceptance/REFAC-002/` (to `carried_refac002/`) and
`tests/acceptance/REFAC-003/` (to `carried_refac003/`). The originals are untouched. Only the
substitutions S1 to S12 of section 11 of the spec were applied. "Dropped" means the test (or the
named assertion) is not in the carried copy. Everything not listed here is a byte-for-byte copy.

## carried_refac002

| File | Test or place | Change | S |
|---|---|---|---|
| (new) `conftest.py` | autouse fixture `carried_floatx_float64` | sets `B.set_floatx('float64')` for every carried test and restores the previous setting | S2 |
| `test_layers.py` | `ROOT = HERE.parents[2]` | `parents[3]` (one directory deeper) | S9 |
| `test_suite.py` | `ROOT = HERE.parents[2]` | `parents[3]` | S9 |
| `test_slow.py` | `ROOT = HERE.parents[2]` | `parents[3]` | S9 |
| `test_layers.py` | `test_ac13_dropout_training_mask_and_backward` | `np.random.seed(3)` before the dropout forward becomes `B.seed(3)`; `from ztlearn import backend as B` added | S1 |
| `test_model.py` | `small_model` (helper), `test_ac22_stacked_model_with_frozen_submodel`, `test_ac24_seeded_builds_are_identical`, `test_ac25_linear_regression_noiseless`, `test_ac25_other_regressions_and_perceptron_run`, `test_ac25_gboptimization_run_completes` | `np.random.seed(n)` before a library draw becomes `B.seed(n)`; import of `B` added | S1 |
| `test_slow.py` | `test_ac33_digits_cnn_reaches_97_percent` | `np.random.seed(0)` becomes `B.seed(0)`; import added | S1 |
| `test_suite.py` | `test_ac29_benchmark_runs_and_writes_json` | the assertion `e['dtype'] == 'float64'` is dropped (the default type of the benchmark is float32 now; AC-25 asserts the new value). The rest of the assertion line (`optimizer == 'adam'`) is kept | S12 |

Substitutions S5 (keep a copy across `step`) and S7 (`list(...)` around `minibatches`) were not
needed in either carried suite: no carried test holds a value across a step and expects the old
numbers, and none calls `len` or indexes the result of `minibatches`.

Kept unchanged on purpose: `test_model.py::test_ac24_library_does_not_reseed_global_generator`
(its `np.random.seed(7)` checks numpy's global generator, it does not control a library draw) and
`test_layers.py::test_ac06_no_random_seed_in_library` (a text scan).

Dropped from carried_refac002: nothing.

Not run as part of the quick runs and not executed by the author: the 20 example scripts of
`test_slow.py::test_ac32_example_script_runs` are slow-marked; they were included in the
author's initial run only because `slow` is not deselected.

## carried_refac003

| File | Test or place | Change | S |
|---|---|---|---|
| `conftest.py` | `ROOT` | one more `'..'` | S9 |
| `conftest.py` | autouse fixture `carried_floatx_float64` | float64 for every carried test, restored afterwards | S2 |
| `refac003_common.py`, `refac003_scenarios.py` | file names and every import of them | renamed `carried003_common.py`, `carried003_scenarios.py` (so the originals and the copies can coexist); `ROOT` one level deeper | S9 |
| `carried003_scenarios.py` | every `np.random.seed(n)` | `B.seed(n)`; `from ztlearn import backend as B` added. The functions `recorded_scenarios` and `split_arrays` stay in the file but nothing calls them any more | S1 |
| `test_functions.py` | `test_ac05_floatx_default_is_float64` | dropped | S3 |
| `test_functions.py` | `test_ac05_creators_return_float64_by_default` (8 cases) | dropped | S3 |
| `test_functions.py` | `test_ac08_shapes_and_dtypes` | last line (`B.normal(size = (2, 2)).dtype == np.float64`, a default-type assertion) dropped | S3 |
| `test_functions.py` | `test_ac08_distribution_parameters`, `test_ac08_dropout_mask_values_and_rate`, `test_ac08_permutation_is_random`, `test_ac08_same_seed_same_values` | `np.random.seed` becomes `B.seed` | S1 |
| `test_functions.py` | `test_ac08_draws_come_from_numpy_global_generator` | dropped (expected values come from numpy's global stream) | S4 |
| `test_functions.py` | `test_ac08_no_seed_function_yet` | dropped | S10 |
| `test_layers_and_hyperparameters.py` | `test_ac21_float32_dense_model_stays_float32` | `np.random.seed(0)` becomes `B.seed(0)`; import added. Also S11: `B.set_floatx('float32')` added at the start | S1, S11 |
| `test_read_only_run.py` | `install_read_only_wrappers` | the functions of the in-place-or-return group (read from the `# in-place-or-return` comment of `numpy_backend.__all__`, plus `iadd`, `isub`, `imul`) are no longer replaced by new-array versions; they are wrapped so that their array arguments are made writable before the call and their result is frozen | S8 |
| `test_read_only_run.py` | `test_ac15_wrapper_replaces_in_place_functions` | the assertion that `iadd` returns a new array and leaves `x` unchanged is dropped; the value assertion (`x + y`) is kept | S8 (and S5, "step returns a new array") |
| `test_same_numbers.py` | `test_ac17_losses_and_parameters_equal_recorded_values` (3 cases), `test_ac17_recorded_data_is_meaningful`, `test_ac17_train_test_split_seed_5_is_unchanged` | dropped, with `generate_recorded_numbers.py` and `recorded_cd5a1c6.npz` (not copied). The seeded split is covered by AC-15 | S4 |
| `test_same_numbers.py` | `test_ac17_split_matches_the_value_pinned_by_the_unit_suite` | kept (a literal from before REFAC-002) | |
| `test_earlier_suites.py` | `test_ac18_refac002_acceptance_files_unchanged_since_base_commit`, `test_ac18_refac002_lock_still_verifies`, `test_ac18_refac002_acceptance_suite_passes` | dropped | S6 |
| `test_earlier_suites.py` | `test_ac23_benchmark_runs_with_runtime_warnings_as_errors` | the `dtype` field removed from the compared tuple (default type changed on purpose; AC-25 asserts it) | S12 |
| `MANUAL.md` | whole file | copied unchanged. It is the REFAC-003 reading list; its benchmark and V-03 steps refer to `cd5a1c6` and are superseded by V-01 to V-05 of this task | |

Kept (the unit suite and the conv/pool suite still have to pass): `test_ac19_unit_suite_all_pass`,
`test_ac19_conv_pool_suite_reports_32_passed`, `test_ac19_moved_names_still_importable`.

## Items that needed a human decision (now decided: S10 to S12 of section 11)

The list of items needing a human decision is empty.

- S10: `carried_refac003/test_functions.py::test_ac08_no_seed_function_yet` (asserts the backend has no `seed`) is dropped. Replaced by AC-11.
- S11: `carried_refac003/test_layers_and_hyperparameters.py::test_ac21_float32_dense_model_stays_float32` now calls `B.set_floatx('float32')` before building the model (after the S2 autouse fixture has set float64, which restores the old setting afterwards). Otherwise unchanged.
- S12: the benchmark `dtype == 'float64'` assertions are dropped in `carried_refac002/test_suite.py::test_ac29_benchmark_runs_and_writes_json` and `carried_refac003/test_earlier_suites.py::test_ac23_benchmark_runs_with_runtime_warnings_as_errors` (previously labelled S3 by interpretation; relabelled S12).
