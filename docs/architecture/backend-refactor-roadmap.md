# Backend refactor roadmap

Source: `../notes/backend-refactor-spec.md` (Dec 12, 2026). The source spec's eight phases are
delivered as eight tasks (six until the revisions of Dec 12, 2026, which added automatic
differentiation as phase 6 and differentiation engines as phase 7, and moved the second
backend to phase 8). Each has its own specification, Gate A lock, independent verification
and completion report, and each ends with all tests passing so it can be merged on its own.

| Task | Phase | Scope | Risk | Status |
|---|---|---|---|---|
| REFAC-001 | 1. Safety net | Gradient tests for every layer, objective and activation; three-step optimizer tests; known-bug tests as strict expected failures; `benchmarks/cnn_batch.py`; Python >= 3.9 | medium | Committed `7707026`; conditional pass, human sign-off pending |
| REFAC-002 | 2. Parameters and one optimizer step | `Parameter`, new `Layer` base, `backward` sets gradients only, `Optimizer.step` with per-parameter state, the eight known bugs fixed, version 2.0.0 | medium | Committed `cd5a1c6`; conditional pass, human sign-off pending |
| REFAC-003 | 3. Backend module | `ztlearn/backend/` with `numpy_backend.py`; convolution and pooling as backend primitives; numpy calls replaced by `B` | medium | Committed `a045fdc`; conditional pass, human sign-off pending |
| REFAC-004 | 4. Float type, randomness and speed | float32 default, backend random generator, `isub` and scratch arrays, objects built once, `minibatches` generator | medium | Committed `ac4c41e`; conditional pass, human sign-off pending |
| REFAC-005 | 5. Save and load | `save_weights`, `load_weights`, optimizer `state_dict` | medium | Committed `aba47bc`; conditional pass, human sign-off pending |
| REFAC-006 | 6. Automatic differentiation | `ZTLEARN_DIFF` and `B.set_differentiation` (`manual` default, `auto`); `ztlearn/autodiff/` tape on the numpy backend; every forward pass traceable; suite runs once per mode | medium | Committed `23a88c2`; conditional pass, human sign-off pending |
| REFAC-007 | 7. Differentiation engines | `ztlearn/differentiation/` with `ManualEngine`, `TapeEngine`, `get_engine`; the trainer calls the engine and no longer knows the mode; a backend may supply its own `auto` engine | medium | Committed (`811297e`); pass |
| REFAC-008 | 8. Second backend | `torch_backend.py` on CPU (GPU left for a later phase, human decision of 2026-12-13); `manual` with hand-written backward passes, `auto` with its own engine on `torch.autograd`; own conformance suite against the numpy backend | medium | Implemented; conditional pass, awaiting human acceptance |

## Decisions carried from the source spec

The source spec's "Open decisions" table is taken as written unless changed before the phase
that needs it: array operations only for non-numpy backends (phase 3); float32 default
(phase 4); old layer method names removed, release 2.0.0 (phase 2); PyTorch as second backend
(phase 8); minimum Python 3.9 (phase 1).

## Carried between phases

- Layer tests reach layers only through `tests/unit/layer_adapter.py`, so phase 2 rewrites the
  adapter and not each test.
- Strict expected failures written in phase 1 turn into failures when phase 2 fixes the bug;
  phase 2 removes each marker as it fixes the bug behind it.
- Each phase records its `benchmarks/cnn_batch.py` numbers in its completion report.
- Source-spec acceptance items that only the last phases can satisfy (no numpy import outside
  the backend, both backends green, digits CNN at 97%, docs updated) are assigned to the task
  that completes them and are not claimed earlier.

## Not assigned to a phase

- Batched recurrent maths (source spec, "Still required in the refactor"): no migration phase
  names it. REFAC-004 leaves it out; the human decides where it goes.
