# Known failures of the unit suite (REFAC-001)

Every test listed here is marked `@pytest.mark.xfail(strict = True, reason = ...)`. Each was
run without its marker (`pytest tests/unit --runxfail`) and seen to fail, with the values in
the table. No library code was changed. `strict = True` means that when a phase-2 change
fixes the defect the test fails with XPASS until the marker is removed.

Tags. `KNOWN-BUG` is one of the eight bugs of the source spec (`test_known_bugs.py`, plus the
other tests that exercise the same defect). `UNLISTED` is any other library defect the tests
found; these are reported to the human and not fixed in this task.

The `Observed` column is what the library produced in that run. The `Expected` column is the
value the spec or the published rule requires. The location is the library file and line
(numbers are those of the tree at the time of the run).

Bugs not reproduced: none. All eight known-bug tests failed as the source spec predicts.

## Table

| Node ID | Tag | Observed | Expected | Library location |
|---|---|---|---|---|
| `test_activation_gradients.py::test_derivative[linear]` | UNLISTED | max abs difference 8.727673e-01 | analytic gradient within 1e-5 of the finite-difference gradient | activations.py:541 |
| `test_activation_gradients.py::test_derivative[identity]` | UNLISTED | max abs difference 8.727673e-01 | analytic gradient within 1e-5 of the finite-difference gradient | activations.py:541 |
| `test_activation_gradients.py::test_derivative[softmax]` | UNLISTED | max abs difference 7.934335e-02 | analytic gradient within 1e-5 of the finite-difference gradient | activations.py:381-383 |
| `test_activation_gradients.py::test_derivative[softplus]` | UNLISTED | TypeError: Sigmoid.__init__() missing 1 required positional argument: 'activation_dict' | analytic gradient within 1e-5 of the finite-difference gradient | activations.py:322 |
| `test_known_bugs.py::test_bug_optimizer_state_lost` | KNOWN-BUG | weight 0.761704964 | weight [0.7] (1 - 3 * lr * g / (g + eps)) | optimizers.py:195-199 |
| `test_known_bugs.py::test_bug_sgd_momentum_kwarg_ignored` | KNOWN-BUG | momentum == 0.1 | momentum == 0.9 | optimizers.py:134 |
| `test_known_bugs.py::test_bug_conv2d_input_shape_overwritten` | KNOWN-BUG | input_shape == (4, 2, 5, 5) | input_shape == (2, 5, 5) after a forward pass on a batch | convolutional.py:114 |
| `test_known_bugs.py::test_bug_batchnorm_per_pixel_parameters` | KNOWN-BUG | layer_parameters == 36 | layer_parameters == 4 (2 * channels) | normalization.py:60-61 |
| `test_known_bugs.py::test_bug_backward_uses_updated_weights` | KNOWN-BUG | max abs difference 6.6 between the returned gradient and grad @ W_before.T | input gradient == grad @ W_before.T | core.py:119-131 |
| `test_known_bugs.py::test_bug_dropout_inference_scaling` | KNOWN-BUG | output is 0.5 * input (18 of 18 elements differ) | output == input | core.py:163 |
| `test_known_bugs.py::test_bug_upsampling2d_backward_drops_gradient` | KNOWN-BUG | returned values are the one gradient element per block (36 of 36 elements differ) | sum of the upstream gradient over each 2 x 2 block | core.py:233 |
| `test_known_bugs.py::test_bug_initializer_discards_seed` | KNOWN-BUG | the two weight arrays differ (12 of 12 elements) | identical weights after the same seed | initializers.py:48, 79, 111, 143 |
| `test_layer_gradients.py::test_input_gradient[UpSampling2D]` | KNOWN-BUG | max abs difference 2.015008e+00 | analytic gradient within 1e-5 of the finite-difference gradient | core.py:233 |
| `test_layer_gradients.py::test_input_gradient[ConvLoop2D]` | UNLISTED | ValueError: setting an array element with a sequence | analytic gradient within 1e-5 of the finite-difference gradient | convolutional.py:232 |
| `test_layer_gradients.py::test_input_gradient[LayerNormalization1D]` | UNLISTED | max abs difference 5.858571e-01 | analytic gradient within 1e-5 of the finite-difference gradient | normalization.py:174 |
| `test_layer_gradients.py::test_input_gradient[RNN]` | UNLISTED | max abs difference 3.198093e-02 | analytic gradient within 1e-5 of the finite-difference gradient | rnn.py:127 |
| `test_layer_gradients.py::test_input_gradient[GRU]` | UNLISTED | max abs difference 1.226618e-01 | analytic gradient within 1e-5 of the finite-difference gradient | gru.py:126, 188-202 |
| `test_layer_gradients.py::test_input_gradient[LSTM]` | UNLISTED | max abs difference 1.593665e-01 | analytic gradient within 1e-5 of the finite-difference gradient | lstm.py:141, 197-214 |
| `test_layer_gradients.py::test_parameter_gradient[ConvLoop2D-weights]` | UNLISTED | ValueError: setting an array element with a sequence | analytic gradient within 1e-5 of the finite-difference gradient | convolutional.py:232 |
| `test_layer_gradients.py::test_parameter_gradient[ConvLoop2D-bias]` | UNLISTED | ValueError: setting an array element with a sequence | analytic gradient within 1e-5 of the finite-difference gradient | convolutional.py:232 |
| `test_layer_gradients.py::test_parameter_gradient[GRU-W_update]` | UNLISTED | max abs difference 2.214175e-02 | analytic gradient within 1e-5 of the finite-difference gradient | gru.py:126, 188-202 |
| `test_layer_gradients.py::test_parameter_gradient[GRU-W_reset]` | UNLISTED | max abs difference 2.566877e-03 | analytic gradient within 1e-5 of the finite-difference gradient | gru.py:126, 188-202 |
| `test_layer_gradients.py::test_parameter_gradient[GRU-W_cell]` | UNLISTED | max abs difference 8.839522e-02 | analytic gradient within 1e-5 of the finite-difference gradient | gru.py:126, 188-202 |
| `test_layer_gradients.py::test_parameter_gradient[GRU-b_update]` | UNLISTED | max abs difference 1.426277e-02 | analytic gradient within 1e-5 of the finite-difference gradient | gru.py:126, 188-202 |
| `test_layer_gradients.py::test_parameter_gradient[GRU-b_reset]` | UNLISTED | max abs difference 1.355628e-03 | analytic gradient within 1e-5 of the finite-difference gradient | gru.py:126, 188-202 |
| `test_layer_gradients.py::test_parameter_gradient[GRU-b_cell]` | UNLISTED | max abs difference 6.152611e-02 | analytic gradient within 1e-5 of the finite-difference gradient | gru.py:126, 188-202 |
| `test_layer_gradients.py::test_parameter_gradient[LSTM-W_input]` | UNLISTED | max abs difference 1.010773e-02 | analytic gradient within 1e-5 of the finite-difference gradient | lstm.py:141, 197-214 |
| `test_layer_gradients.py::test_parameter_gradient[LSTM-W_forget]` | UNLISTED | max abs difference 1.644091e-03 | analytic gradient within 1e-5 of the finite-difference gradient | lstm.py:141, 197-214 |
| `test_layer_gradients.py::test_parameter_gradient[LSTM-W_output]` | UNLISTED | max abs difference 2.215863e-02 | analytic gradient within 1e-5 of the finite-difference gradient | lstm.py:141, 197-214 |
| `test_layer_gradients.py::test_parameter_gradient[LSTM-W_cell]` | UNLISTED | max abs difference 3.433930e-02 | analytic gradient within 1e-5 of the finite-difference gradient | lstm.py:141, 197-214 |
| `test_layer_gradients.py::test_parameter_gradient[LSTM-b_input]` | UNLISTED | max abs difference 9.159887e-03 | analytic gradient within 1e-5 of the finite-difference gradient | lstm.py:141, 197-214 |
| `test_layer_gradients.py::test_parameter_gradient[LSTM-b_forget]` | UNLISTED | max abs difference 1.513956e-03 | analytic gradient within 1e-5 of the finite-difference gradient | lstm.py:141, 197-214 |
| `test_layer_gradients.py::test_parameter_gradient[LSTM-b_output]` | UNLISTED | max abs difference 6.865152e-02 | analytic gradient within 1e-5 of the finite-difference gradient | lstm.py:141, 197-214 |
| `test_layer_gradients.py::test_parameter_gradient[LSTM-b_cell]` | UNLISTED | max abs difference 4.897532e-02 | analytic gradient within 1e-5 of the finite-difference gradient | lstm.py:141, 197-214 |
| `test_layer_gradients.py::test_parameter_gradient[Embedding-weights]` | UNLISTED | ValueError: operands could not be broadcast together with shapes (5,3) (5,2) (5,3) | analytic gradient within 1e-5 of the finite-difference gradient | embedding.py:87 |
| `test_objective_gradients.py::test_derivative[BinaryCrossEntropy]` | UNLISTED | max abs difference 2.834265e+00 | analytic gradient within 1e-5 of the finite-difference gradient | objectives.py:248-255 |
| `test_objective_gradients.py::test_derivative[HingeLoss]` | UNLISTED | max abs difference 1.000000e+00 | analytic gradient within 1e-5 of the finite-difference gradient | objectives.py:173, 192 |
| `test_objective_gradients.py::test_derivative[HuberLoss]` | UNLISTED | shape mismatch: analytic () vs numeric (4, 3) | analytic gradient within 1e-5 of the finite-difference gradient | objectives.py:483 |
| `test_objective_gradients.py::test_derivative[KLDivergence]` | UNLISTED | max abs difference 2.081618e+00 | analytic gradient within 1e-5 of the finite-difference gradient | objectives.py:408-410 |
| `test_optimizer_steps.py::test_three_steps[adam]` | KNOWN-BUG | after step 2: element 0 is 0.97441368 | after step 2: element 0 is 0.873366299 | optimizers.py:195-199 |
| `test_optimizer_steps.py::test_three_steps[adamax]` | UNLISTED | after step 2: element 0 is 0.952631579 | after step 2: element 0 is 0.8789263 | optimizers.py:268-269 |
| `test_optimizer_steps.py::test_three_steps[adagrad]` | KNOWN-BUG | after step 2: element 0 is 0.999999996 | after step 2: element 0 is 0.944721362 | optimizers.py:312-313 |
| `test_optimizer_steps.py::test_three_steps[rmsprop]` | UNLISTED | after step 1: element 0 is 0.666671111 | after step 1: element 0 is 0.683776234 | optimizers.py:422 |
| `test_optimizer_steps.py::test_three_steps[adadelta]` | KNOWN-BUG | after step 2: element 0 is 0.999999242 | after step 2: element 0 is 0.998922891 | optimizers.py:363-367 |
| `test_optimizer_steps.py::test_three_steps[sgd_momentum]` | KNOWN-BUG | after step 2: element 0 is 0.975 | after step 2: element 0 is 0.93 | optimizers.py:134, 141-142 |
| `test_optimizer_steps.py::test_three_steps[nestrov]` | KNOWN-BUG | after step 2: element 0 is 0.9525 | after step 2: element 0 is 0.912 | optimizers.py:468-475 |

## Causes, by group

Known bugs (`test_known_bugs.py`)

- `test_bug_optimizer_state_lost`: the layers build `optimizer(self.weight_optimizer)` on every
  backward pass. A dict specification creates a new optimizer, and an instance is shallow
  copied, so `m`, `v` and the other state live on an object that is thrown away.
- `test_bug_sgd_momentum_kwarg_ignored`: `optimizers.py:134` tests `'momemtum' in kwargs`
  (misspelled), so the `momentum` argument is never read and the default 0.1 is used.
  `NesterovAcceleratedGradient` has the same misspelling at line 460, but its default equals
  the value used in `test_three_steps`.
- `test_bug_conv2d_input_shape_overwritten`: `Conv2D` forward assigns `inputs.shape` to
  `input_shape`, which also changes `output_shape`.
- `test_bug_batchnorm_per_pixel_parameters`: `gamma` and `beta` take the full input shape, so a
  `(C, H, W)` input has `2 * C * H * W` parameters.
- `test_bug_backward_uses_updated_weights`: `Dense` keeps `prev_weights = self.weights`, which is
  the same array the optimizer then updates in place, so the returned gradient uses new weights.
- `test_bug_dropout_inference_scaling`: inference mode multiplies the input by the keep
  probability although the training mask is already divided by it.
- `test_bug_upsampling2d_backward_drops_gradient` and `test_input_gradient[UpSampling2D]`: backward
  slices `grad[:, :, ::h, ::w]` and drops the other elements of each block.
- `test_bug_initializer_discards_seed`: every initializer calls `np.random.seed(random_seed)`
  with the default `None`, which reseeds the global generator from the operating system.

Optimizers (`test_optimizer_steps.py`)

- Step 1 matches the published rule for every optimizer except `rmsprop`. With the state carried
  across steps on one optimizer object, `sgd`, `nestrov`, `adam`, `adagrad` and `adadelta` match
  the hand-computed values on all three steps (checked once while writing the test), so their
  failure is the lost state. `sgd_momentum` also ignores its `momentum` keyword.
- `adamax` computes `m_hat` and `u_hat` as local variables and never stores them, so it has no
  state even when the optimizer object is kept (`optimizers.py:268-269`).
- `rmsprop` computes `cache = rho * (cache + (1 - rho)) * g^2`, which is `0.09 * g^2` on step 1
  where the published rule gives `0.1 * g^2` (`optimizers.py:422`).

Activations (`test_activation_gradients.py`)

- `softmax`: the derivative is the diagonal `s * (1 - s)`; the gradient of `sum(softmax(x) * R)`
  is `s * (R - sum(R * s))`.
- `softplus`: `SoftPlus.derivative` calls `Sigmoid()` and `Sigmoid.__init__` requires an argument.
- `linear`, `identity`: the derivative is `np.eye(rows, cols)` where an array of ones is expected.

Objectives (`test_objective_gradients.py`). The convention checked is stated at the top of that
file: derivative == batch size times the numerical gradient of the reported mean loss.

- `HingeLoss`: `np.mean(np.sum(margins, axis = 0))` divides the margin total by the class count
  instead of the batch size, and the derivative counts the correct class itself among the
  violated margins (the sum at line 192 includes its own 1), so it is `k + 1` instead of `k`.
- `BinaryCrossEntropy`: `np.sum((a, b), axis = 1)` stacks the two terms and sums over the batch
  axis, so the reported loss is `1 / (2 * classes)` of the summed loss (ratio 6 for 3 classes).
- `KLDivergence`: the derivative expression is not the derivative of the loss (`-t / p`).
- `HuberLoss`: the derivative is `np.sum` over all elements, a scalar; the test expects an
  array shaped like the predictions.

Layers (`test_layer_gradients.py`)

- `ConvLoop2D` (all three tests): forward assigns `self.bias[f]`, an array of shape `(1,)`, to a
  scalar output element, which numpy 2.5 rejects (`convolutional.py:232`). Checked separately
  with a flat bias so that the forward pass runs: the weight and bias gradients are 1 / batch
  of the true gradient (`convolutional.py:271, 275`) and the input gradient is wrong whenever
  the output is larger than the kernel (`convolutional.py:284-293` loops over kernel offsets
  instead of output positions).
- `LayerNormalization1D` input gradient: backward uses the batch-axis formula of
  `BatchNormalization` (sums over axis 0, divides by `grad.shape[0]`) although forward normalizes
  over the last axis (`normalization.py:174`). Its parameter gradients pass.
- `RNN` input gradient: `next_grad[:, t]` is only the local term of step `t`
  (`rnn.py:127`). With `W_recur` set to zero the gradient matches (difference 2.9e-11, checked
  while writing the test). All five `RNN` parameter gradients pass.
- `GRU` and `LSTM` (input gradient and every parameter except the output layer): forward builds
  `z = concat(inputs, states)` once, before the loop, while `states` is still zero, so the gates
  never see the hidden state (`gru.py:126`, `lstm.py:141`; `gru.py:133` also reads `z_tilde` of
  the previous step). Backward applies the gate and activation derivatives to already activated
  values although `derivative` expects the pre-activation input (`gru.py:188, 197, 202`;
  `lstm.py:197, 209, 214`). `GRU` allocates `W_states` and `b_states` but never uses them, so
  their tests pass with a zero gradient on both sides. `W_final` and `b_final` pass in both layers.
- `Embedding` weights: `dweights = np.sum(grad @ self.weights.T, axis = 1)` has shape
  `(batch, input_dim)` and is transposed to `(input_dim, batch)`, but the weights are
  `(input_dim, output_dim)` (`embedding.py:87-88`); the update raises a broadcast error.
