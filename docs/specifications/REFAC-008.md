# REFAC-008: Backend refactor phase 8: PyTorch backend (CPU)

| Field | Value |
|---|---|
| Task ID | REFAC-008 |
| Risk class | medium |
| Created | 2026-12-13 |
| Status | DRAFT |
| Source | `../notes/backend-refactor-spec.md` (revised Dec 12, 2026): "Backend interface", "Differentiation", "Engines", migration phase 8 |
| Builds on | REFAC-007 (commit `811297e`, branch `refac-007-engines`) |
| Roadmap | `docs/architecture/backend-refactor-roadmap.md` |

## 1. Problem statement

Phases 3 to 7 put a backend module, a differentiation choice and an engine seam between the
library and numpy, but only one backend exists, so none of that has been shown to work for a
second array library. Phase 8 adds a PyTorch backend on CPU. In `manual` mode the existing
hand-written backward passes run on torch tensors. In `auto` mode the backend supplies its
own engine on `torch.autograd` through the `auto_engine` hook of REFAC-007.

GPU support is out of scope by the human's decision of 2026-12-13: this machine has no GPU,
so it could not be verified.

## 2. Functional requirements

| ID | Requirement |
|---|---|
| FR-01 | `ZTLEARN_BACKEND=torch` or `B.set_backend('torch')` selects `ztlearn/backend/torch_backend.py`. numpy stays the default. PyTorch stays an optional dependency: `import ztlearn` on the numpy backend does not import torch. |
| FR-02 | The torch backend offers every function of the numpy backend's `__all__`, with the same names, arguments and results (as values), on torch tensors. Its functions also accept numpy arrays and Python sequences where the numpy backend does. |
| FR-03 | The network primitives of the torch backend give the same results as the numpy backend's and follow the same cache contract. |
| FR-04 | In `manual` mode every layer, activation, objective and optimizer gives the same results on torch as on numpy, from the same weights and inputs. |
| FR-05 | The torch backend defines `auto_engine()`, returning an engine that gets gradients from `torch.autograd`. In `auto` mode on torch ztlearn's tape is not used. |
| FR-06 | Models train in both modes on torch; seeding, float type, frozen layers, save and load work as on numpy. |
| FR-07 | Weight files are backend-independent: a file written under one backend loads under the other. |
| FR-08 | The numpy backend's behaviour is unchanged. |
| FR-09 | `benchmarks/cnn_batch.py` can run on either backend. The docs describe the torch backend. `setup.py` declares torch as an optional extra. Replacement text for `CLAUDE.md` is supplied, not applied. |

Out of scope: GPU and any device API; mixed backends in one model; forcing ztlearn's tape on
the torch backend; moving a built model between backends other than through a weight file;
estimators of `ztlearn/ml` on torch beyond what AC-17 states; notebooks; long examples.

## 3. Non-functional requirements

- **Speed.** Measured by the orchestrator, alternating with a scratch checkout of `811297e`,
  at least 3 rounds of 7 repeats, best minimum times: numpy in each mode at most 1.10 times
  its time at `811297e` (finding if missed). Torch times in both modes are measured and
  reported; no limit.
- **Compatibility.** No public name changes. Version stays 2.0.0.
- **Dependencies.** `torch` is optional (`extras_require = {'torch': ['torch']}`); the library
  installs and all numpy-backend suites run without it. Developed against torch 2.15.0 (CPU).
- **Threads.** The backend sets no thread count.

## 4. Public interface

### 4.1 Selection

```python
B.set_backend('torch')        # or ZTLEARN_BACKEND=torch before importing ztlearn
B.get_backend()               # 'torch'
```

- `set_backend('torch')` (and the environment variable) raises `ImportError` whose message
  names `torch` when PyTorch is not installed, and leaves the active backend as it was.
- An unknown name still raises `ValueError`; its message now lists `numpy` and `torch`.
- Users choose the backend before building a model; one backend per model. For tests,
  switching with `set_backend` between two models in one process is supported: objects built
  afterwards use the new backend. Each backend keeps its own `floatx` setting and its own
  generator. The differentiation mode is independent of the backend and survives a switch.
- In a fresh process with the numpy backend, `'torch' not in sys.modules` after
  `import ztlearn` and after building and training a model.
- The backend package offers a public way for `ztlearn/differentiation/` to obtain the active
  backend's `auto_engine` (for example a function of the package); `get_engine` no longer
  reads a private name of the backend package.

### 4.2 Function surface

- `set(torch_backend.__all__) == set(numpy_backend.__all__)`.
- Array results are `torch.Tensor` on the CPU. `B.to_numpy(x)` gives a `numpy.ndarray`;
  `B.tolist`, `B.shape` (tuple of ints), `B.dtype` (the dtype name as a string, as on numpy),
  `B.ndim`, `B.size`, `B.floatx`, `B.array_str` give the Python values they give on numpy.
- For every function, on the same inputs, `B.to_numpy(result)` equals the numpy backend's
  result: exactly for integer, boolean and shape results; within `1e-12` relative for float64
  and `1e-5` for float32 otherwise. Result dtypes are the same as on numpy for float32,
  float64, int64 and bool inputs.
- Array arguments may be `torch.Tensor`, `numpy.ndarray` or Python sequences wherever the
  numpy backend accepts an array-like.
- `floatx` defaults to `'float32'`; creation and random functions follow it; `set_floatx`
  accepts the same two names. Elementwise functions given a Python number return a Python
  `float` (as REFAC-004).
- Random: `B.seed(n)` (same argument checks as numpy) seeds the torch backend's own generator;
  the same calls after the same seed give the same values, in one process and across
  processes; `torch.manual_seed`, `np.random.seed` and the numpy backend's generator do not
  affect it, and it does not change them. Values for a seed differ from the numpy backend's;
  distributions are the same. `B.random_state(seed)` with a seed gives the same permutation
  and choices as on the numpy backend, so `train_test_split(..., random_seed = s)` splits
  identically on both backends.
- In-place-or-return functions return their result and callers rebind; on torch they may
  write in place.
- `save_arrays` writes the same `.npz` format; `load_arrays` returns tensors and never
  unpickles.
- `detach`, `index_update` and `index_add` return new tensors; none of the functions that the
  forward passes use writes into an argument.

### 4.3 Primitives

Same signatures and cache contract as REFAC-003. Results equal the numpy backend's within the
tolerances of 4.2, for the same configurations (strides, `'same'` and `'valid'` padding,
pool sizes). Max pooling sends the gradient to the first maximum in row-then-column order, as
on numpy. Results do not share memory with the cache (REFAC-003 remediation).

### 4.4 Differentiation on torch

- `manual`: `get_engine()` is `ManualEngine`, and the hand-written backward passes run.
- `auto`: `get_engine()` returns the torch backend's `auto_engine()`. Its `gradients` and
  `release` follow the engine contract of REFAC-007 section 4.1: one training forward pass;
  `(loss, acc)` as floats; every trainable parameter the loss depends on gets `grad`, a plain
  tensor (`requires_grad` false) of the value's shape and dtype; zeros for a trainable
  parameter the loss does not depend on; frozen parameters untouched; no parameter value
  changes. After `gradients` and `release`, no parameter value, buffer or layer attribute
  requires grad or holds a graph (`grad_fn is None`).
- No layer `backward`, activation `backward` or objective `backward` is called in `auto` mode.
- A layer with only `build`, `forward` and parameters trains in `auto` mode on torch.
- When the active backend supplies its own engine, `getattr(B, name)` is the backend module's
  own function in both modes (ztlearn's tape dispatch is not installed), and
  `autodiff.record()` and `autodiff.gradient(fn)` raise `RuntimeError` whose message says the
  tape is not used with this backend.
- `predict`, `test_on_batch` and `evaluate` build no graph: their results have
  `requires_grad` false.

### 4.5 Benchmark

`benchmarks/cnn_batch.py` gains `--backend {numpy,torch}` (default `numpy`), sets it before
anything else, and writes it in a `backend` field of its JSON.

## 5. Inputs, outputs and state changes

On the torch backend `predict` and the other array-returning calls return torch tensors;
`B.to_numpy` converts. Loss and accuracy are Python floats on both backends. No file format
change.

## 6. Architectural constraints

- `torch` is imported only by files under `ztlearn/backend/` (the torch backend and its
  engine). REFAC-007's rule stays: nothing under `ztlearn/differentiation/` contains the
  string `torch`.
- numpy is imported only where REFAC-003 allows. The torch backend may import numpy for
  conversion, files and `random_state`.
- Code outside `ztlearn/backend/` does not ask which backend is active
  (`get_backend`), except `benchmarks/` and tests.
- Layers, activations, objectives, optimizers and utilities change only where their code is
  not portable to torch tensors; every such change is listed with its reason, and numpy
  results stay bit-for-bit the same (REFAC-007's recorded numbers still pass).
- The numpy backend module changes only if a shared signature must be clarified; listed.
- Code style of `CLAUDE.md`.

## 7. Affected components and dependencies

| Component | Change |
|---|---|
| `ztlearn/backend/torch_backend.py` (new), torch engine file under `ztlearn/backend/` (new) | backend and engine |
| `ztlearn/backend/__init__.py` | registers `torch`; public accessor for `auto_engine`; no tape dispatch on a backend with its own engine |
| `ztlearn/differentiation/__init__.py` | uses the accessor |
| `ztlearn/**` elsewhere | portability fixes only |
| `benchmarks/cnn_batch.py`, `setup.py`, `docs/source/`, `README.rst` | option, extra, docs |

Existing tests: `tests/unit` (354), `tests/regression` (14), acceptance suites REFAC-004 to
REFAC-007.

## 8. Edge cases and failure paths

- numpy arrays given to a model on torch (`fit`, `predict`): converted by the trainer.
- Integer token inputs for `Embedding`.
- Zero-size and scalar arrays in the function surface; negative axes; `keepdims`.
- A model with dropout and batch normalisation in `auto` mode: masks and running statistics
  carry no graph.
- An exception in a forward pass in `auto` mode on torch: afterwards no parameter requires
  grad, and the next batch works.
- Both float types.
- torch not installed: numpy backend unaffected; selecting torch raises `ImportError`.

## 9. Error handling requirements

As section 4. No warning is suppressed; the benchmark runs with `-W error::RuntimeWarning` on
both backends.

## 10. Acceptance criteria

Tests are in `tests/acceptance/REFAC-008/`. Tests restore the backend, mode, `floatx` and
seed state they change. Cross-backend comparisons build the same architecture on each backend
and copy the weights from the numpy model (through `B.asarray` of `B.to_numpy` values, or a
weight file). Layer set L, model set M and the registries are those of REFAC-006/007.
"Within tolerance" means float64, `1e-9` relative plus `1e-12` absolute unless stated.

| ID | Criterion | Level | Test type |
|---|---|---|---|
| AC-01 | Selection (4.1): `ZTLEARN_BACKEND=torch` in a fresh process gives `get_backend() == 'torch'`; `set_backend('torch')` and back works; unknown name raises `ValueError` listing both names; the mode survives a switch; each backend keeps its own `floatx`. | MANDATORY | acceptance |
| AC-02 | Fresh process, numpy backend: after `import ztlearn`, building and training a small model, `'torch' not in sys.modules`. With torch made unimportable (a meta-path blocker installed before importing ztlearn), `import ztlearn` and numpy training work and `set_backend('torch')` raises `ImportError` naming `torch`, leaving `get_backend() == 'numpy'`. | MANDATORY | acceptance |
| AC-03 | `set(torch_backend.__all__) == set(numpy_backend.__all__)`, and every name is callable on the package when torch is active. | MANDATORY | acceptance |
| AC-04 | Function conformance: for every function of the surface except random, file and primitive functions, a table of cases (float32, float64, int64 and bool inputs where the function takes them; axis, negative axis and keepdims variants; broadcasting; a zero-size and a 0-d case where numpy accepts them): the torch result converted with `to_numpy` equals the numpy backend's result in value (tolerances of 4.2), shape and dtype name. A guard test fails if a function of `__all__` has no case and is not in an explicit exclusion list with a reason. | MANDATORY | acceptance |
| AC-05 | Each function of AC-04 called with numpy arrays and with nested lists (where the numpy backend accepts a list) gives the same result as with tensors; array results are `torch.Tensor`; elementwise functions given `2.0` and `2` return a Python `float`. | MANDATORY | acceptance |
| AC-06 | Information and conversion: `shape`, `dtype`, `ndim`, `size`, `tolist`, `to_numpy`, `array_str`, `floatx`, `set_floatx` checks of 4.2; creation and random functions follow `floatx` under both settings; explicit dtype wins. | MANDATORY | acceptance |
| AC-07 | Random (4.2): repeatability after `B.seed` in process and across processes; different seeds differ; `torch.manual_seed` and `np.random.seed` between draws do not change the sequence; a model build and a `fit` with dropout and shuffling leave `torch.random.get_rng_state()` and `np.random.get_state()` unchanged; `normal` and `uniform` moments and `dropout_mask` rate within statistical bounds; `seed` argument checks; `random_state(s)` permutation and choice equal the numpy backend's; `train_test_split(x, y, random_seed = 3)` gives equal splits on both backends. | MANDATORY | acceptance |
| AC-08 | In-place-or-return functions give the numpy backend's values for the returned result; `detach`, `index_update`, `index_add` do not change their arguments. | MANDATORY | acceptance |
| AC-09 | Primitives (4.3): for convolution (strides (1, 1), (2, 1), (2, 2); `'same'` and `'valid'`; two kernel sizes), max and average pooling (the configurations of REFAC-003's tests) and embedding: forward results and every backward result equal the numpy backend's within tolerance; max-pool ties go to the first maximum; outputs share no memory with later-modified inputs (writing into the input tensor after the forward call does not change the backward result). | MANDATORY | acceptance |
| AC-10 | `save_arrays` / `load_arrays` on torch: round trip of float32, float64, int64, bool and string arrays; the file is readable with `numpy.load(allow_pickle = False)`; an object-array file and a pickled-code file are rejected with `ValueError` without running the code. | MANDATORY | acceptance |
| AC-11 | Manual mode, per component, torch against numpy from the same values: each activation `forward` and `backward`; each objective `forward`, `backward` and `accuracy` (2-D, and 3-D where REFAC-006 tests it); each layer of L `forward(training = True)` (layers with random draws: dropout rate 0 or compared in inference) and `backward` input gradient and parameter gradients; each optimizer over 3 steps. All within tolerance. | MANDATORY | acceptance |
| AC-12 | On torch, for each layer of L, each activation and each objective: gradients in `manual` mode agree with central finite differences within `1e-5` (layers) or `1e-6`, and gradients from the torch engine agree with the `manual` ones within tolerance. | MANDATORY | acceptance |
| AC-13 | Engine contract on torch `auto` (4.4) for each model of M: `get_engine()` is the object `auto_engine()` returns and is neither `ManualEngine` nor `TapeEngine`; returned floats; gradients are plain tensors of the right shape and dtype; frozen parameters untouched; zeros for a parameter the loss does not depend on; no parameter value changes; after `release` nothing on the model requires grad or has a `grad_fn`; `release` is safe twice and before `gradients`; a forward pass that raises leaves no parameter requiring grad and the next batch works. | MANDATORY | acceptance |
| AC-14 | On torch in `auto` mode, with every layer, activation and objective `backward` replaced by functions that raise: each model of M trains and its loss on a fixed batch after 20 batches is below the first. A layer without `backward` trains in `auto` mode and raises `NotImplementedError` in `manual` mode. `getattr(B, name) is getattr(torch_backend, name)` for every name in both modes; `autodiff.record()` and `autodiff.gradient(lambda a: a)` raise `RuntimeError`. | MANDATORY | acceptance |
| AC-15 | Training equivalence, float64, models of M without dropout, weights copied from the numpy model, no shuffling: after one `train_on_batch` every parameter agrees between (numpy, manual), (torch, manual) and (torch, auto) within `1e-9` relative plus `1e-9` absolute; after 10 batches the losses agree within `1e-6` relative. For the MLP this holds for each optimizer. | MANDATORY | acceptance |
| AC-16 | On torch, each mode: with dropout and shuffling, two seeded `fit` runs give identical loss lists and another seed differs; under float32 every parameter stays float32 after 3 batches of each model of M and under float64, float64; loss and accuracy are Python floats; `predict`, `test_on_batch`, `evaluate` results have `requires_grad` false; frozen layers stay bit-for-bit unchanged and the stacked generator and frozen discriminator model updates only the generator. | MANDATORY | acceptance |
| AC-17 | On torch, with numpy arrays as data: `fit`, `evaluate`, `predict` work on each model of M; `LinearRegression`, `LogisticRegression` and `Perceptron` `fit` and `predict` give finite results that agree with the numpy backend's within `1e-6` relative from the same initial weights, or, where the initial weights cannot be copied, reach a training loss below their first-epoch loss. | MANDATORY | acceptance |
| AC-18 | Weight files across backends, both directions, with and without optimizer state: a model trained 3 batches on one backend and saved, loaded into the same architecture on the other backend, gives `predict` results that agree within `1e-10` (float64); with `optimizer = True`, 3 further batches on each side give parameters that agree within `1e-9` relative plus `1e-9` absolute. On torch alone, resume is bit-for-bit as REFAC-005 AC-14 (MLP and CNN without dropout, `adam` and `sgd_momentum`, both modes). | MANDATORY | acceptance |
| AC-19 | Syntax-tree and text scan: `torch` is imported only under `ztlearn/backend/`; no file under `ztlearn/` outside `ztlearn/backend/` calls `get_backend` or `set_backend`; `ztlearn/differentiation/` neither contains the string `torch` nor accesses an attribute of the backend package whose name starts with `_`; numpy imports only where REFAC-003 allows. | MANDATORY | acceptance |
| AC-20 | numpy unchanged, run as subprocesses in the default configuration (`slow`): `tests/unit`, `tests/regression`, `tests/test_conv_pool.py` and `tests/acceptance/REFAC-007` (which runs REFAC-004 to REFAC-006) pass. `ztlearn.__version__` is `2.0.0`. | MANDATORY | acceptance |
| AC-21 | Examples on torch (`slow`; run from their directory, `MPLBACKEND=Agg`, one at a time): with `ZTLEARN_BACKEND=torch` each of the 20 short scripts of REFAC-006 AC-25 exits 0 and `digits_cnn.py` prints a `Model Accuracy` of at least 97.00%; with `ZTLEARN_BACKEND=torch ZTLEARN_DIFF=auto`, `digits_cnn.py`, `digits_mlp.py` and the three scripts under `examples/sequences/` exit 0 and `digits_cnn.py` reaches at least 97.00%. | MANDATORY | acceptance |
| AC-22 | `benchmarks/cnn_batch.py --size 8 --repeats 2 --warmup 1 --json <path>` writes `backend` `numpy`; with `--backend torch`, `torch`, in each `--diff` mode; `--backend nope` exits 2; all run under `-W error::RuntimeWarning`. `setup.py` declares the extra `torch`, and `torch` is not in `install_requires`. | MANDATORY | acceptance |
| AC-23 | `docs/source/backend.rst` (or a page linked from the index) describes the torch backend: mentions `ZTLEARN_BACKEND`, `torch`, `set_backend`, that it is optional, CPU only, that results are tensors and `to_numpy` converts, and `auto_engine` / `torch.autograd`. | MANDATORY | acceptance |
| V-01 | `tests/unit` and `tests/regression` were run with `ZTLEARN_BACKEND=torch` in each mode; the counts are reported and every failure is classified as either a test that assumes numpy arrays by construction or a defect. Defects are fixed or listed. | MANDATORY | verifier run |
| V-02 | Every change outside `ztlearn/backend/` and `ztlearn/differentiation/__init__.py` is a portability fix, listed with its reason; no existing test file is changed. | MANDATORY | verifier reading |
| V-03 | The torch backend sets no thread count, uses no global torch seed, and no function used by a forward pass writes into its arguments. | MANDATORY | verifier reading |
| V-04 | The speed measurement of section 3 was made and is reported with its evidence file. | MANDATORY | orchestrator measurement |

## 11. Testing strategy

- **Acceptance**: the numpy backend is the reference for the torch backend's values
  (AC-04 to AC-11, AC-15, AC-18); finite differences are the independent check for gradients
  (AC-12); the two torch modes check each other (AC-12, AC-15).
- **Why the earlier suites are not required to pass on torch.** The source spec says the whole
  suite runs once per backend. The suites of phases 1 to 7 were written against numpy arrays:
  they compare with `numpy` functions directly, check memory sharing and allocation with numpy
  tools, and name `numpy_backend`. Most of their failures on torch would be about the tests,
  not the library. This task therefore tests the torch backend with its own conformance suite
  (the criteria above cover the same ground: functions, primitives, layers, activations,
  objectives, optimizers, seeding, float types, save and load, engines, examples), and V-01
  runs the unit and regression suites on torch for information. **This is a deviation from
  the source spec's wording and needs the human's agreement at Gate A.**
- **Unit**: implementers add unit tests for the torch backend that skip when torch is absent.
- **Regression**: the numpy suites (AC-20).
- **Not tested automatically**: V-01 to V-04; GPU; long examples; notebooks.

## 12. Security and privacy

`load_arrays` on torch must not unpickle (AC-10); `torch.load` is not used. No network, no
personal data. PyTorch is a third-party dependency installed from the PyTorch package index
(CPU wheel) with the human's approval of 2026-12-13.

## 13. Risk assessment *(high risk only)*

Not high risk.

## 14. Rollback / recovery plan *(high risk only)*

Not high risk. One commit on its own branch above `811297e`; numpy remains the default and
torch is optional.

## 15. Assumptions and open questions

- Assumption (human decision of 2026-12-13): CPU only; GPU is a later phase on a machine that
  has one.
- Assumption: the earlier suites are not required on torch; see section 11.
- Assumption: torch backend functions accept numpy arrays and lists, so that the examples,
  which load data with numpy, run unchanged.
- Assumption: values drawn for a seed differ between the backends; explicit `random_seed`
  arguments give the same split on both.
- Assumption: with a backend that has its own engine, the tape is not available (no tape on
  torch tensors).
- Assumption: array-returning calls return tensors on torch; no automatic conversion back to
  numpy.
- Assumption: switching backends in one process is supported for tests and not recommended to
  users.
- Assumption: the version stays 2.0.0.
- Interpretations made by the acceptance tests (recorded before Gate A):
  - AC-04 has 1,536 cases, all evaluated on the numpy backend. numpy's result dtypes are
    required on torch also where torch's own defaults differ: int64 `divide`, `exp`, `log`,
    `sqrt`, `tanh`, `mean`, `var`, `std` give float64; `asarray` of Python floats and `arange`
    of floats give float64 whatever `floatx` is.
  - "Relative `1e-12`" is implemented as that relative tolerance plus an absolute tolerance of
    `1e-12` times the largest reference magnitude of the array.
  - `linalg_svd` is compared by singular values and by the reconstruction from its three
    factors (the factors' signs are not unique). `pad` is tested for constant, `edge` and
    `reflect` modes. `reciprocal` is tested for floats only; `subtract`, `power`, `abs`,
    `sign`, `ptp` are not tested on bool; mixed int and float array promotion is not tested.
  - Python-number results are required for the seven functions of REFAC-004 only.
  - `detach` must give a new object without history; `index_update` and `index_add` results
    must not share memory with their argument.
  - AC-05's list variant is skipped for the 159 cases that have no array argument to convert.
  - AC-11 builds Dropout with rate 0 and compares batch normalisation in training and in
    inference, buffers included.
  - AC-12 compares the torch engine with `manual` per layer through a one-layer model with the
    mse loss, so on parameter gradients only; input gradients are checked against finite
    differences in `manual` mode. Activations and objectives are compared with
    `torch.autograd` applied to their `forward`.
  - AC-13: "is the object `auto_engine()` returns" is tested by type and by replacing
    `torch_backend.auto_engine` with a function returning a sentinel. The raising forward
    pass is tested through `train_on_batch`.
  - AC-17 makes initial weights equal with the `zeros` initializer, so all three estimators
    are compared with numpy within `1e-6`.
  - AC-22 accepts the `backend` field at the top level of the JSON or in its first result.
  - AC-23 matches its terms without regard to case; "CPU only" is checked by the word `CPU`.
  - None of the torch-side assertions could be run before the implementation exists. A
    correct implementation may still expose a mistake in a test; such a case is reported to
    the human and not worked around.
- Correction after Gate A (human approved 2026-12-13, re-locked): the AC-13 test
  `test_ac13_dropout_masks_and_running_statistics_carry_no_graph` recorded batch
  normalisation's running statistics before the first forward pass, when they do not exist
  yet (REFAC-005), so its "at least one changed" check ran over an empty set and could never
  hold. It now makes one call first, requires the recorded set to be non-empty, and makes the
  second call with a different batch. The different batch is needed because the same batch
  with unchanged weights leaves the running statistics exactly as they are, on both backends
  (measured: change 0.0 with the same batch, 0.0135 with another). The orchestrator's first
  proposed correction missed that; the criterion itself is unchanged.
- Proof assumption: none. No criterion is `formal` or `eval`.

## 16. Approvals

| Gate | By | Date | Notes |
|---|---|---|---|
| A: spec + acceptance tests locked | | | via `scripts/lock-acceptance.sh`; includes agreement to section 11's deviation |
| B: human acceptance (if required) | | | Not required (medium risk) |

## 17. Traceability (filled during delivery)

| Req | AC | Implementation files | Tests | Evidence log | Verdict |
|---|---|---|---|---|---|
| FR-01 | AC-01, AC-02, AC-19 | | | | |
| FR-02 | AC-03 to AC-08, AC-10 | | | | |
| FR-03 | AC-09 | | | | |
| FR-04 | AC-11, AC-12, AC-15 | | | | |
| FR-05 | AC-12, AC-13, AC-14 | | | | |
| FR-06 | AC-14, AC-16, AC-17, AC-21 | | | | |
| FR-07 | AC-18 | | | | |
| FR-08 | AC-20, V-02, V-04 | | | | |
| FR-09 | AC-22, AC-23 | | | | |
