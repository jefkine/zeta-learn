# Backend refactor roadmap

Source: `../notes/backend-refactor-spec.md` (Dec 12, 2026). The source spec's six phases are
delivered as six tasks. Each has its own specification, Gate A lock, independent verification
and completion report, and each ends with all tests passing so it can be merged on its own.

| Task | Phase | Scope | Risk | Status |
|---|---|---|---|---|
| REFAC-001 | 1. Safety net | Gradient tests for every layer, objective and activation; three-step optimizer tests; known-bug tests as strict expected failures; `benchmarks/cnn_batch.py`; Python >= 3.9 | medium | Committed `7707026`; conditional pass, human sign-off pending |
| REFAC-002 | 2. Parameters and one optimizer step | `Parameter`, new `Layer` base, `backward` sets gradients only, `Optimizer.step` with per-parameter state, the eight known bugs fixed, version 2.0.0 | medium | Committed `cd5a1c6`; conditional pass, human sign-off pending |
| REFAC-003 | 3. Backend module | `ztlearn/backend/` with `numpy_backend.py`; convolution and pooling as backend primitives; numpy calls replaced by `B` | medium | Committed `a045fdc`; conditional pass, human sign-off pending |
| REFAC-004 | 4. Float type, randomness and speed | float32 default, backend random generator, `isub` and scratch arrays, objects built once, `minibatches` generator | medium | Spec drafted, waiting for Gate A |
| REFAC-005 | 5. Save and load | `save_weights`, `load_weights`, optimizer `state_dict` | medium | Not started |
| REFAC-006 | 6. Second backend | `torch_backend.py` on CPU then GPU; suite runs once per backend | medium | Not started |

## Decisions carried from the source spec

The source spec's "Open decisions" table is taken as written unless changed before the phase
that needs it: array operations only for non-numpy backends (phase 3); float32 default
(phase 4); old layer method names removed, release 2.0.0 (phase 2); PyTorch as second backend
(phase 6); minimum Python 3.9 (phase 1).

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
