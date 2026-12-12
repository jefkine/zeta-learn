# REFAC-007: Backend refactor phase 7: differentiation engines

| Field | Value |
|---|---|
| Task ID | REFAC-007 |
| Risk class | medium |
| Created | 2026-12-12 |
| Status | DRAFT |
| Source | `../notes/backend-refactor-spec.md` (revised Dec 12, 2026): "Differentiation", "Engines", migration phase 7 |
| Builds on | REFAC-006 (commit `23a88c2`, branch `refac-006-autodiff`) |
| Roadmap | `docs/architecture/backend-refactor-roadmap.md` |

## 1. Problem statement

After REFAC-006 the trainer chooses between the two differentiation modes with an `if`, and
holds about 50 lines that exist only for the tape (recording, and cleaning traced values out
of the layers). The next phase adds a third way to get gradients (`torch.autograd`). Without
a seam the trainer's branch grows and the trainer has to know every backend's differentiation.

Phase 7 puts each way of computing gradients behind one interface, an engine, in
`ztlearn/differentiation/`. The trainer asks for the active engine and calls it. The
hand-written backward passes stay in the layers. Nothing a user sees changes.

## 2. Functional requirements

| ID | Requirement |
|---|---|
| FR-01 | `ztlearn/differentiation/` provides `ManualEngine`, `TapeEngine` and `get_engine`. |
| FR-02 | An engine has `gradients(model, objective, batch_data, batch_label)`, which sets the gradient of every trainable parameter and returns `(loss, acc)`, and `release(model)`. |
| FR-03 | `ManualEngine` drives the layers' hand-written `backward` methods; `TapeEngine` records the forward pass on ztlearn's tape. |
| FR-04 | `get_engine()` returns `ManualEngine` in `manual` mode. In `auto` mode it returns the active backend's own engine when the backend supplies one, otherwise `TapeEngine`. |
| FR-05 | `train_on_batch` gets its gradients only through `get_engine()`. Code under `ztlearn/dl/` neither asks for the mode nor imports the tape. |
| FR-06 | Behaviour is unchanged in both modes: seeded training gives the same numbers as at `23a88c2`. |
| FR-07 | The Sphinx docs describe the engines. Replacement text for `CLAUDE.md` is supplied, not applied. |

Out of scope: moving any layer's `backward` out of its layer; the PyTorch backend and its
engine (phase 8); a way to force the tape on a backend that has its own engine; estimators
of `ztlearn/ml`.

## 3. Non-functional requirements

- **Speed.** Measured by the orchestrator, alternating with a scratch checkout of `23a88c2`,
  at least 3 rounds of 7 repeats, best minimum times: each mode at most 1.10 times its time
  at `23a88c2` at both sizes (finding if missed).
- **Compatibility.** No public name of `23a88c2` is removed: `Sequential.forward`,
  `Sequential.backward`, `train_on_batch`, `B.set_differentiation`, `ztlearn.autodiff` stay.
  The trainer's helper methods added in REFAC-006 (`auto_gradients`, `plain_state`,
  `release_traced_state`) were never specified and may move or go. Version stays 2.0.0.
- **Dependencies.** None added.

## 4. Public interface

```python
from ztlearn import differentiation

engine    = differentiation.get_engine()
loss, acc = engine.gradients(model, objective, batch_data, batch_label)
engine.release(model)

differentiation.__all__ == ['get_engine', 'ManualEngine', 'TapeEngine']
```

### 4.1 Engine contract

`gradients(model, objective, batch_data, batch_label)`:

- `model` has `forward(inputs, training)`, `layers` and `parameters()` (a `Sequential`);
  `objective` is an `ObjectiveFunction`; the batch arrays are plain backend arrays, already
  in `floatx` (the trainer converts them, as today).
- It runs the forward pass with `training = True` exactly once.
- It returns `(loss, acc)`, both `isinstance(..., float)`: the mean loss and the accuracy of
  that forward pass.
- On return every trainable parameter that the loss depends on has `grad` set to a plain
  backend array with the shape and dtype of its value. `ManualEngine` leaves the `grad` of
  frozen parameters as the layers leave it today; `TapeEngine` leaves it untouched and gives
  zeros to a trainable parameter the loss does not depend on (as REFAC-006).
- It does not change any parameter value, does not call the optimizer, and does not clear
  gradients. On return every `p.value` is a plain backend array and no record is open.
- Layer state that the forward pass updates (dropout masks, batch-normalisation buffers, the
  backend generator) is updated exactly as a training forward pass updates it today.

`release(model)`: called by the trainer once after every batch, also when `gradients` or the
optimizer step raised. After it nothing the engine created is reachable from the model (for
`TapeEngine`: no `Variable`). It is safe to call twice and to call without a preceding
`gradients`. `ManualEngine.release` changes nothing.

`ManualEngine().gradients` works in either mode setting, because it uses no traced value.
`TapeEngine().gradients` raises `RuntimeError` in `manual` mode (the tape needs `auto`, as
REFAC-006 specifies for `record`).

### 4.2 Choosing the engine

- `get_engine()` in `manual` mode returns an instance of `ManualEngine`, whatever the backend.
- In `auto` mode: if the active backend module has an attribute `auto_engine`, `get_engine()`
  returns `auto_engine()`; otherwise an instance of `TapeEngine`. `auto_engine` is not part of
  a backend's `__all__` and is not reachable as `B.auto_engine`.
- The numpy backend defines no `auto_engine`.
- `get_engine()` reads the mode at each call. Whether it returns a new instance each time is
  not specified; engines keep no state between batches.

### 4.3 Trainer

`train_on_batch` behaves as specified in REFAC-004 and REFAC-006: convert the batch, get the
gradients, `optimizer.step`, clear the gradients, return `(loss, acc)` as floats. It now gets
the gradients as `get_engine().gradients(self, self.objective, data, label)` and afterwards
always calls that engine's `release(self)` once. `Sequential.backward(grad)` stays and still
walks the layers in reverse.

## 5. Inputs, outputs and state changes

None new. No file, format or process state changes.

## 6. Architectural constraints

- No file under `ztlearn/dl/` imports `ztlearn.autodiff` or refers to `get_differentiation`
  or `set_differentiation`. Only `ztlearn/backend/`, `ztlearn/autodiff/` and
  `ztlearn/differentiation/` may.
- The module that defines `ManualEngine` does not import `ztlearn.autodiff`.
- `ztlearn/differentiation/` imports no numpy and does not name any backend (`numpy`, `torch`)
  in code. The rules of REFAC-003 to REFAC-006 stay.
- No layer, activation or objective changes in this task.
- Code style of `CLAUDE.md`.

## 7. Affected components and dependencies

| Component | Change |
|---|---|
| `ztlearn/differentiation/**` (new) | engines and `get_engine` |
| `ztlearn/dl/models/trainer.py` | calls the engine; tape-specific code moves out |
| `ztlearn/backend/__init__.py` | only if needed to let `get_engine` see the backend module's `auto_engine` |
| `docs/source/differentiation.rst`, `README.rst` | engines |

Existing tests: `tests/unit` (345), `tests/regression` (14), REFAC-004 (1,284), REFAC-005
(202) and REFAC-006 (569) acceptance suites.

### Change to one locked test of REFAC-006

REFAC-006's test `test_static.py::test_ac22_only_backend_autodiff_and_models_know_the_mode`
allows references to the tape and the mode in `ztlearn/backend/`, `ztlearn/autodiff/` and
`ztlearn/dl/models/` only. The engines package must refer to both. With the human's approval,
given by locking this spec and re-locking REFAC-006, the acceptance-test author adds
`ztlearn/differentiation/` to that test's allowed list (one line) and changes nothing else in
REFAC-006's tests. This task's AC-09 is stricter than the old rule for `ztlearn/dl/`.

## 8. Edge cases and failure paths

- `gradients` raises inside the forward pass: every `p.value` is plain afterwards, no record
  is open; after `release` no `Variable` is alive; the next batch works.
- A model with frozen layers; a stacked model with a frozen second half.
- A model whose layer has no `backward`: `ManualEngine.gradients` raises the
  `NotImplementedError` of REFAC-006; `TapeEngine` trains it.
- An engine returned by a backend's `auto_engine` that raises in `gradients`: `release` is
  still called once, gradients are still cleared, the exception propagates.
- Both float types.

## 9. Error handling requirements

As section 4. No warning is suppressed.

## 10. Acceptance criteria

Tests are in `tests/acceptance/REFAC-007/`. Tests restore the mode, `floatx` and seed state
they change. Model set M: the MLP with batch normalisation and dropout, the CNN, the
Embedding model, and the RNN, GRU and LSTM models that REFAC-006's tests build.

| ID | Criterion | Level | Test type |
|---|---|---|---|
| AC-01 | `ztlearn.differentiation.__all__` is `['get_engine', 'ManualEngine', 'TapeEngine']`. `get_engine()` returns a `ManualEngine` instance in `manual` mode and a `TapeEngine` instance in `auto` mode, following a mode change between calls. | MANDATORY | acceptance |
| AC-02 | `ManualEngine().gradients` on each model of M (float64, seeded): returns two floats equal to `float(B.mean(objective.forward(p, y)))` and `float(objective.accuracy(p, y))` for `p = model.forward(x, True)` on an identically seeded copy; every trainable parameter's `grad` is bit-for-bit equal to the one produced on that copy by `model.backward(objective.backward(p, y))`; no parameter value changes; the optimizer's `state_dict()` is unchanged. | MANDATORY | acceptance |
| AC-03 | `TapeEngine().gradients` in `auto` mode on each model of M: same returned floats as `ManualEngine` on an identically seeded copy (bit-for-bit); gradients agree with `ManualEngine`'s within `1e-9` relative plus `1e-12` absolute and are plain arrays of the parameter's shape and dtype; on return every `p.value` is the identical plain array object as before and no record is open; after `release(model)` and `gc.collect()` no `Variable` is alive. In `manual` mode it raises `RuntimeError`. | MANDATORY | acceptance |
| AC-04 | For both engines and each model of M: the forward pass runs exactly once per `gradients` call (counted on the first layer); batch-normalisation buffers and the backend generator's next draw afterwards equal those after one plain `model.forward(x, True)` on a seeded copy. | MANDATORY | acceptance |
| AC-05 | Driving a model by hand, `gradients`, then `optimizer.step(model.parameters(), epoch)`, then clearing gradients, then `release`, for 5 batches gives bit-for-bit the parameters and losses of 5 `train_on_batch` calls on a seeded copy, in each mode, for the MLP and the CNN. | MANDATORY | acceptance |
| AC-06 | `release`: callable twice, and before any `gradients`, without error, for both engines; `ManualEngine.release` leaves every attribute of every layer the identical object. | MANDATORY | acceptance |
| AC-07 | Backend-supplied engine: with an attribute `auto_engine` set on the active backend module (a function returning a test engine), `get_engine()` in `auto` mode returns that function's result and in `manual` mode still returns a `ManualEngine`; `B.auto_engine` raises `AttributeError`; the numpy backend module has no `auto_engine` attribute of its own. | MANDATORY | acceptance |
| AC-08 | The trainer uses only the engine: with the test engine of AC-07 (its `gradients` sets every trainable parameter's `grad` to ones and returns `(1.5, 0.25)`) and `sgd` with learning rate 0.5 and no decay, `train_on_batch` returns `(1.5, 0.25)`, every trainable parameter value drops by exactly 0.5, `gradients` was called once with `(model, model.objective, data, label)` where data and label are `floatx` arrays, `release(model)` was called exactly once after the step, and every `grad` is `None` afterwards. When the test engine's `gradients` raises, the exception propagates, `release` was still called exactly once, and every `grad` is `None`. | MANDATORY | acceptance |
| AC-09 | Syntax-tree scan: no file under `ztlearn/dl/` imports `ztlearn.autodiff` or refers to `get_differentiation` / `set_differentiation`; outside `ztlearn/backend/`, `ztlearn/autodiff/` and `ztlearn/differentiation/` no file under `ztlearn/` does; the file defining `ManualEngine` does not import `ztlearn.autodiff`; no file under `ztlearn/differentiation/` imports numpy or contains the string `torch`. | MANDATORY | acceptance |
| AC-10 | Same numbers as before: for the MLP (with dropout and batch normalisation), the CNN and the LSTM model, float64, `B.seed(7)`, 5 `train_on_batch` calls with `adam`: the losses and the final parameters equal bit-for-bit the values recorded from commit `23a88c2`, in `manual` mode and in `auto` mode. | MANDATORY | acceptance |
| AC-11 | A layer without `backward` (as in REFAC-006 AC-18): `ManualEngine().gradients` raises `NotImplementedError` naming the class; `TapeEngine().gradients` in `auto` mode gives its parameters gradients. | MANDATORY | acceptance |
| AC-12 | Earlier suites, run as subprocesses (`slow`): in the default mode `tests/unit`, `tests/regression`, `tests/test_conv_pool.py`, `tests/acceptance/REFAC-004`, `REFAC-005` and `REFAC-006` pass; with `ZTLEARN_DIFF=auto`, `tests/unit`, `tests/regression` and `tests/acceptance/REFAC-005` pass. `ztlearn.__version__` is `2.0.0`. | MANDATORY | acceptance |
| AC-13 | `docs/source/differentiation.rst` mentions `get_engine`, `ManualEngine`, `TapeEngine`, `gradients`, `release` and `auto_engine`. | MANDATORY | acceptance |
| V-01 | `ztlearn/dl/models/trainer.py` contains no tape-specific code: no handling of `Variable`, no recording, no cleaning of traced values. | MANDATORY | verifier reading |
| V-02 | No file under `ztlearn/dl/layers/`, `activations.py` or `objectives.py` is changed; no existing file under `tests/unit/`, `tests/regression/`, `tests/acceptance/REFAC-004/` or `REFAC-005/` is changed; in `tests/acceptance/REFAC-006/` only the one line of section 7 is changed. | MANDATORY | verifier reading |
| V-03 | The speed measurement of section 3 was made and is reported with its evidence file. | MANDATORY | orchestrator measurement |

## 11. Testing strategy

- **Acceptance**: as above. **Recorded numbers for AC-10**: the acceptance-test author writes
  a small generator script in the acceptance directory, runs it on the tree at `23a88c2` (the
  current tree before implementation), and stores its output as a data file next to the
  tests. The script uses only `Sequential`, `compile` and `train_on_batch`. Expected values
  come from running existing code because this task's requirement is "same results as before".
- **Unit**: implementers add unit tests for each engine.
- **Regression**: the unit, regression and earlier acceptance suites (AC-12).
- **Not tested automatically**: V-01 to V-03; long examples.

## 12. Security and privacy

N/A: an internal restructuring with no new input, file, network access or personal data.

## 13. Risk assessment *(high risk only)*

Not high risk.

## 14. Rollback / recovery plan *(high risk only)*

Not high risk. One commit on its own branch above `23a88c2`.

## 15. Assumptions and open questions

- Assumption (human decision of 2026-12-12): option B. The hand-written backward passes stay
  in the layers; a module holds the engines that drive each mode.
- Assumption: the package is `ztlearn/differentiation/` with both engines, and
  `ztlearn/autodiff/` stays the standalone tape. The human was offered `ztlearn/manualdiff/`
  beside `ztlearn/autodiff/` as the other layout and chose option B without naming one.
- Assumption: the engine for `auto` mode is supplied by the backend (`auto_engine`), with the
  tape as the fallback; there is no table of backend and mode pairs.
- Assumption: the tape engine is named `TapeEngine`, not `AutoEngine`, because from phase 8
  `auto` mode has more than one engine.
- Assumption: one locked REFAC-006 test gets a one-line change (section 7).
- Assumption: the version stays 2.0.0.
- Interpretations made by the acceptance tests (recorded before Gate A):
  - "Identically seeded copy": both models are built after `B.seed(3)` and run after `B.seed(5)`.
  - AC-04 compares buffers within `1e-12` relative plus `1e-14` absolute, and the generator's
    next draw exactly.
  - AC-02 and AC-03 compare trainable parameters; frozen ones are compared with a frozen copy.
  - AC-07 sets `auto_engine` on `ztlearn.backend.numpy_backend` and also requires that
    `get_engine` reads the attribute at each call.
  - AC-08 also covers the optimizer step raising (release still called once) and inputs given
    as float64 arrays or lists.
  - AC-09 checks the string `torch` on the raw text of the files, comments included.
  - AC-10 numbers are stored as hexadecimal floats in `recorded_23a88c2.json`, generated twice
    with identical output on a tree whose `ztlearn/` equals `23a88c2`; accuracies are compared
    too; parameter names and order must match the record.
  - AC-12 follows its text: `tests/test_conv_pool.py` runs in the default mode only here
    (REFAC-006's own suite still runs it in `auto` mode).
  - Not tested: `TapeEngine` giving zeros to a trainable parameter the loss does not depend on
    (REFAC-006 AC-19 covers that through the trainer); that `ManualEngine` in `auto` mode
    creates no `Variable`; a real `TapeEngine` batch whose optimizer step raises.
- Proof assumption: none. No criterion is `formal` or `eval`.

## 16. Approvals

| Gate | By | Date | Notes |
|---|---|---|---|
| A: spec + acceptance tests locked | | | via `scripts/lock-acceptance.sh REFAC-007`; also re-lock REFAC-006 for the one-line change of section 7 |
| B: human acceptance (if required) | | | Not required (medium risk) |

## 17. Traceability (filled during delivery)

| Req | AC | Implementation files | Tests | Evidence log | Verdict |
|---|---|---|---|---|---|
| FR-01 | AC-01 | | | | |
| FR-02 | AC-02 to AC-06 | | | | |
| FR-03 | AC-02, AC-03, AC-11 | | | | |
| FR-04 | AC-01, AC-07 | | | | |
| FR-05 | AC-08, AC-09, V-01 | | | | |
| FR-06 | AC-05, AC-10, AC-12, V-02, V-03 | | | | |
| FR-07 | AC-13 | | | | |
