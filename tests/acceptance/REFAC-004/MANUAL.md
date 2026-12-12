# REFAC-004: criteria checked by reading, and steps that are not automated

These items cannot be tested by the tests in this directory. The independent verifier performs
V-01 to V-04. The orchestrator performs V-05.

## V-01 The carried suites differ from the originals only by S1 to S9

1. `diff -r tests/acceptance/REFAC-002 tests/acceptance/REFAC-004/carried_refac002` and the same for
   REFAC-003 with `carried_refac003` (file names `refac003_common.py` and `refac003_scenarios.py` are
   `carried003_common.py` and `carried003_scenarios.py` in the copy; `generate_recorded_numbers.py` and
   `recorded_cd5a1c6.npz` are not copied).
2. Pass: every difference is listed in `CARRIED.md` with its substitution number, and every dropped
   test or assertion is listed. The three entries under "for a human decision" are resolved by the human.

## V-02 The float32 dropout mask is drawn without a float64 array of the mask's size

1. Read `dropout_mask` in `ztlearn/backend/numpy_backend.py` and the generator call it uses.
2. Pass: for `dtype` float32 the random numbers are drawn as float32 (for example
   `generator.random(shape, dtype = np.float32)`), and no `.astype` from a float64 array of the mask's
   size is made. A `float64` draw followed by a comparison or a cast fails the criterion.

## V-03 No concrete activation, objective, regularizer, initializer or decay class is built per batch

1. `grep -n "Sigmoid(\|ReLU(\|TanH(\|Softmax(\|Linear(\|ActivationFunction(\|ObjectiveFunction(\|InitializeWeights(\|RegularizationFunction(\|DecayFunction(\|Decay(" -r ztlearn`.
2. For each hit inside a method that runs once per batch or once per time step (`forward`, `backward`,
   `step`, `train_on_batch`, `get_learning_rate`, the recurrent cell code), decide whether the object is
   built there on each call, directly or through a route AC-20 does not count (for example a concrete
   class such as `Sigmoid({})` built inside another activation's method).
3. Pass: none is.

## V-04 Changes to existing tests are limited to S1, S2, S5 and S7

1. `git diff a045fdc -- tests/unit tests/test_conv_pool.py`.
2. Pass: the only changed lines are `np.random.seed` to `B.seed`, a float64 fixture, a `B.copy` before a
   step, or `list(...)` around `minibatches`. No literal, tolerance, shape or expected result differs for
   any other reason.

## V-05 Speed measurement (orchestrator; not a pass/fail test)

As in section 3 of the spec: `benchmarks/cnn_batch.py` on this tree and on a scratch checkout of
`a045fdc`, alternately, at least 3 rounds of 7 repeats, minimum and median reported, with the evidence
file named in the completion report. Targets are findings if missed, not test failures.

## Not executed by the author

- `tests/acceptance/REFAC-004/test_misc.py::test_ac27_digits_cnn_example_reaches_97_percent` (slow, trains
  the digits CNN for 12 epochs) was not run before the implementation exists.
