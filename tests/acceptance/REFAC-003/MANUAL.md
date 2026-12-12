# REFAC-003: criteria checked by reading, and steps that are not automated

These items cannot be tested by the syntax checks or the runtime tests in this directory. The
independent verifier performs V-01 to V-04. The orchestrator performs the benchmark comparison.

## V-01 In-place writes the syntax checks cannot see

1. `git diff --name-only cd5a1c6 -- ztlearn/dl/layers ztlearn/optimizers.py`.
2. Read every listed file. For each `x += y`, `x -= y`, `x *= y`, `x /= y`, `x[...] = v`, `x.attr[...] = v`:
   decide whether `x` can be an array. If it can, the criterion fails. Python ints, floats, lists,
   dicts and counters are fine.
3. Pass: no array is written in place by any route other than `B.iadd`, `B.isub`, `B.imul` with
   the result rebound.

## V-02 No integer-array indexing on the training path of convolution and pooling

1. Open `ztlearn/backend/numpy_backend.py` and any helper module under `ztlearn/backend/` other than `reference.py`.
2. Follow `conv2d_forward`, `conv2d_backward`, `max_pool2d_*`, `avg_pool2d_*` and the `im2col` /
   `col2im` they call.
3. Pass: every index is a basic index (integers, slices, `...`, `None`). No subscript is an integer
   array, a list or a boolean mask. `reference.py` is exempt.

## V-03 No expected value changed in the earlier unit tests

1. `git diff cd5a1c6 -- tests/unit tests/test_conv_pool.py`.
2. Pass: the only changed lines are import paths or module-private names that moved. No literal,
   tolerance, shape or expected result is different.

## V-04 No escape hatch to numpy

1. Read `ztlearn/backend/__init__.py` and `numpy_backend.py`.
2. Pass: no exported name is the numpy module; there is no function that calls a numpy function by a
   name given by the caller (`getattr(np, name)`, a generic `call(name, ...)`, `__getattr__` that
   falls through to numpy).

## Benchmark comparison (orchestrator, not a pass/fail test)

1. On the tree at `cd5a1c6` and on the finished tree, in the same session:
   `.venv/bin/python benchmarks/cnn_batch.py --json .work/REFAC-003/bench-<before|after>.json`
2. Compare `median_ms` for `cnn_8x8` and `cnn_28x28`. A median more than 15% slower than before at
   either size is reported to the human as a finding. No timing is asserted.

## Interpretation notes (for the human who locks the tests)

- AC-14 and the standard-library modules: a call such as `copy.copy(x)` is allowed because the owner
  is an imported standard-library module, not an array.
- AC-18 runs the REFAC-002 suite with `-m "not slow"`: the long example scripts stay not executed.
- `tests/acceptance/REFAC-002/test_model.py::test_ac30_version` asserts version 2.0.0 and cannot pass
  together with AC-22 (2.1.0). See the report to the orchestrator.
