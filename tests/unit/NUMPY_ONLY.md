# Numpy-only tests

A test or module listed here requests the `numpy_only` fixture of `tests/unit/conftest.py`, which
selects the numpy backend for its own duration and restores the previous backend afterwards.
Allowed reasons (REFAC-009, section 4.2): the test is about ztlearn's tape (`ztlearn.autodiff`) or
`TapeEngine`; about an internal of `ztlearn.backend.numpy_backend` or the reference module; or about
numpy's global random state being left alone.

Files of the shared helpers and gradient/layer slice (`test_layer_gradients.py`,
`test_activation_gradients.py`, `test_objective_gradients.py`, `test_optimizer_steps.py`,
`test_a1_layers.py`, `test_a2_recurrent.py`, `test_slice_b_recurrent.py`,
`test_r1_recurrent_default_activation.py`, `test_b_slice.py`): no numpy-only test.

| Test or module | Reason |
|---|---|
| `test_autodiff_engine.py::test_index_add_is_in_the_backend_namespace` | reads `numpy_backend.__all__` (internal of numpy_backend) |
| `test_autodiff_engine.py::test_manual_mode_functions_are_unwrapped` | compares `B.tanh` with `numpy_backend.tanh` (internal of numpy_backend) |
| `test_autodiff_engine.py::test_auto_mode_functions_pass_plain_arguments_through` | compares `B.tanh` with `numpy_backend.tanh` (internal of numpy_backend) |
| `test_autodiff_engine.py::test_gradient_of_a_hand_computed_function` | `ztlearn.autodiff.gradient` (the tape) |
| `test_autodiff_engine.py::test_nothing_survives_a_backward` | tape `Variable` lifetime (the tape) |
| `test_autodiff_engine.py::test_nothing_survives_a_raising_block` | tape `record` cleanup (the tape) |
| `test_autodiff_engine.py::test_parameter_listed_twice_is_restored_to_the_plain_array` | tape `record` (the tape) |
| `test_autodiff_engine.py::test_backward_inside_the_block_is_rejected` | tape `backward` rule (the tape) |
| `test_autodiff_engine.py::test_gradients_do_not_alias_each_other` | tape gradients (the tape) |
| `test_autodiff_engine.py::test_float32_gradients_stay_float32_through_maximum_where_and_clip` | tape rules (the tape) |
| `test_autodiff_engine.py::test_index_add_rule` | tape rule of `index_add` (the tape) |
| `test_autodiff_engine.py::test_variable_as_clip_bound_raises` | tape `Variable` (the tape) |
| `test_autodiff_engine.py::test_astype_to_integer_and_pad_reflect_raise` | tape rules (the tape) |
| `test_autodiff_engine.py::test_pad_forms_of_pad_width` | tape rule of `pad` (the tape) |
| `test_autodiff_engine.py::test_max_splits_the_gradient_over_ties` | tape rule of `max` (the tape) |
| `test_autodiff_engine.py::test_matmul_with_vectors_and_batches` | tape rule of `matmul` (the tape) |
| `test_autodiff_layers.py::test_detach_is_the_same_array_for_plain_input` | numpy_backend `detach` returns the same array; torch's returns a new tensor by design (internal of numpy_backend) |
| `test_autodiff_layers.py::test_detach_gives_the_plain_value_of_a_variable` | tape `Variable` (the tape) |
| `test_autodiff_layers.py::test_batch_normalization_buffers_stay_plain_in_auto_mode` | tape `record` and `Variable` (the tape) |
| `test_autodiff_layers.py::test_dense_does_not_keep_a_variable_after_the_batch` | counts tape `Variable` objects after a batch (the tape) |
| `test_autodiff_layers.py::test_batch_norm_layer_tape_gradients_match_its_hand_written_backward` (2 cases) | `autodiff.gradient` (the tape) |
| `test_differentiation_engines.py::test_get_engine_follows_the_mode` | `get_engine()` returns `TapeEngine` in auto mode (TapeEngine) |
| `test_differentiation_engines.py::test_backend_supplied_engine` | patches `numpy_backend.auto_engine` (internal of numpy_backend) |
| `test_differentiation_engines.py::test_tape_engine_agrees_with_manual_engine_and_cleans_up` | `TapeEngine` |
| `test_differentiation_engines.py::test_tape_engine_needs_auto_mode` | `TapeEngine` |
| `test_differentiation_engines.py::test_trainer_uses_only_the_engine` | patches `numpy_backend.auto_engine` (internal of numpy_backend) |
| `test_feat002_backend_functions.py::test_tape_gradients_of_the_new_functions` | tape rules of the new functions (the tape) |
