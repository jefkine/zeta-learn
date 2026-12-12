# REFAC-005: Backend refactor phase 5: save and load

| Field | Value |
|---|---|
| Task ID | REFAC-005 |
| Risk class | medium |
| Created | 2026-12-12 |
| Status | DRAFT |
| Source | `../notes/backend-refactor-spec.md` (Dec 12, 2026): "Save and load", "Optimizer", migration phase 5 |
| Builds on | REFAC-004 (commit `ac4c41e`, branch `refac-004-float-random-speed`) |
| Roadmap | `docs/architecture/backend-refactor-roadmap.md` |

## 1. Problem statement

A trained `Sequential` model cannot be kept: there is no way to write its weights to a file or
read them back, and no way to continue training later with the optimizer's moments and step
counts. Phase 5 adds weight files and optimizer state. It adds behaviour and changes none.

## 2. Functional requirements

| ID | Requirement |
|---|---|
| FR-01 | `Sequential.save_weights(path)` writes every parameter value, and every piece of layer state that predictions depend on, to one `.npz` file. |
| FR-02 | `Sequential.load_weights(path)` reads such a file into a model of the same architecture, checks names and shapes first, and raises on any mismatch without changing the model. |
| FR-03 | A model saved and loaded into a fresh model of the same architecture gives identical predictions. |
| FR-04 | `Optimizer.state_dict()` and `load_state_dict(state)` give and take the per-parameter state and step counts. |
| FR-05 | `save_weights(path, optimizer = True)` also writes the optimizer state, and `load_weights(path, optimizer = True)` restores it, so that training continued after a load gives the same numbers as training that was never interrupted. |
| FR-06 | Files are plain `.npz` archives of numeric and string arrays, readable with `numpy.load(path, allow_pickle = False)`, and independent of the backend that wrote them. Loading never unpickles. |
| FR-07 | File reading and writing goes through two new backend functions; no file outside the allowed places imports numpy. |
| FR-08 | The Sphinx docs describe saving and loading. Replacement text for `CLAUDE.md` is supplied, not applied. |

Out of scope: saving the architecture, the loss or hyperparameters; saving estimators of
`ztlearn/ml`; other file formats; partial or non-strict loading; the second backend.

## 3. Non-functional requirements

- **Compatibility.** No existing public name or behaviour changes. Version stays 2.0.0.
- **Dependencies.** None added.
- **Speed.** Nothing on the training path changes; no benchmark is required. The verifier
  confirms by reading the diff that `step`, `forward` and `backward` are untouched except
  where section 4.3 requires.

## 4. Public interface

### 4.1 Model

```python
written = model.save_weights(path, optimizer = False)   # -> str, the path of the file written
model.load_weights(path, optimizer = False)             # -> None
```

- `path` is a `str` or `os.PathLike`. On save, `'.npz'` is appended unless the path already
  ends with it; the path actually written is returned. An existing file is overwritten. The
  directory must exist (`FileNotFoundError` otherwise). On load the path is used as given;
  a file that does not exist raises `FileNotFoundError`.
- Saved: the value of every parameter of `model.parameters()`, frozen ones included, under
  its `Parameter.name`; and every layer **buffer** (4.2).
- Saving a model with no layers or no parameters raises `ValueError`. Saving a model whose
  parameter names are not unique raises `ValueError`.
- `save_weights` does not change the model, the optimizer, the backend generator or numpy's
  global state.
- `load_weights` first checks everything, then changes the model:
  - parameter names in the file and in the model must be the same set;
  - each shape must be equal;
  - buffer names in the file must belong to the model's layers, with broadcast-free equal
    shapes where the model's buffer is already set;
  - every array must be numeric (floating, integer or boolean); 
  - the file must be a ztlearn weight file (it carries the format marker of 4.4).
  Any failure raises `ValueError` whose message names at least one offending parameter, and
  the model's parameters, buffers and optimizer are left bit-for-bit as they were.
- After a successful load: each parameter value equals the saved one, converted to the dtype
  the model's parameter had (so a float64 file loads into a float32 model as float32); the
  value is the model's own array (later changes to it do not touch the file or any other
  model); `grad` and `trainable` are untouched; every buffer equals the saved one, and a
  buffer absent from the file is unset (`None`) in the model.
- `load_weights(path)` with `optimizer = False` leaves the model's optimizer state untouched,
  whether or not the file contains optimizer state.
- `save_weights(path, optimizer = True)` and `load_weights(path, optimizer = True)` raise
  `RuntimeError` when the model is not compiled. On load they raise `ValueError`, before
  changing anything, when the file has no optimizer state, when the optimizer class name in
  the file differs from the model's optimizer class, or when a state array's shape differs
  from its parameter's shape.
- The model does not need to be compiled for `save_weights(path)` and `load_weights(path)`.

### 4.2 Layer buffers

```python
layer.buffers()               # -> dict: short name -> array or None; {} by default
layer.load_buffers(mapping)   # set every buffer; names missing from mapping become None
```

A buffer is state of a layer that is not a `Parameter` but that `forward(x, training = False)`
depends on. `BatchNormalization` has `running_mean` and `running_var`. Any other layer with
such state gets the same treatment; layers without it keep the default. In a file a buffer's
key is `<layer.name>/<short name>`. `load_buffers` with an unknown name raises `ValueError`.

### 4.3 Optimizer

```python
state = optimizer.state_dict()
optimizer.load_state_dict(state)
```

`state_dict()` returns

```python
{'optimizer' : 'Adam',                      # class name
 'parameters': {'dense_1/weights': {'t': 3, 'state': {'m': <numpy array>, 'v': <numpy array>}},
                ...}}
```

- One entry per parameter the optimizer has stepped. `t` is a Python `int`. The arrays are
  numpy arrays (`B.to_numpy`) and are copies: changing them does not change the optimizer,
  and later steps do not change them. State names are those the optimizer keeps (`SGD` has
  none: its `state` is `{}`). Work arrays and hyperparameters are not included. A fresh
  optimizer returns `{'optimizer': <name>, 'parameters': {}}`.
- `load_state_dict(state)` replaces all per-parameter state and step counts with copies of
  the given ones, in the backend's array type. It raises `ValueError`, changing nothing, when
  `state['optimizer']` is not the optimizer's class name, when a parameter entry lacks a state
  name the optimizer keeps or has one it does not keep, or when `t` is not an `int >= 0`
  (`bool` is rejected). Hyperparameters (`lr`, betas, decay settings) are not touched: the
  caller builds the optimizer with them, as today.
- `step` after `load_state_dict(optimizer.state_dict())` on another optimizer of the same
  class and hyperparameters gives the same values as `step` on the original.

### 4.4 File format

A `.npz` archive (uncompressed) with these keys:

| Key | Content |
|---|---|
| `__ztlearn__/format` | integer array, value `1` |
| `<Parameter.name>` | the parameter value, in the dtype it had in the model |
| `<layer.name>/<buffer name>` | a buffer that was set |
| `__optimizer__/class` | string array with the optimizer class name (only with `optimizer = True`) |
| `__optimizer__/<Parameter.name>/t` | integer array, the step count |
| `__optimizer__/<Parameter.name>/<state name>` | state array |

A layer or parameter name starting with `__` cannot be saved (`ValueError`). A file with a
format value other than `1` raises `ValueError` on load.

### 4.5 Backend

```python
B.save_arrays(path, arrays)   # arrays: dict str -> array (numeric or string); writes one .npz at exactly `path`
B.load_arrays(path)           # -> dict str -> array; never unpickles; object arrays raise ValueError
```

Both are in `__all__` and in `docs/source/backend.rst`. `load_arrays` raises
`FileNotFoundError` for a missing file and `ValueError` for a file that is not a readable
`.npz` archive. `save_arrays` converts with `to_numpy`.

## 5. Inputs, outputs and state changes

New files on disk at the caller's path. No new process state. No existing output changes.

## 6. Architectural constraints

- All rules of REFAC-003 and REFAC-004 stay: numpy is imported only under `ztlearn/backend/`,
  `ztlearn/datasets/` and `ztlearn/utils/plot_utils.py`; no in-place write or `out=` outside
  the backend; no global-stream random call.
- No `pickle`, `eval`, `exec` or `allow_pickle = True` anywhere in the new code.
- `ztlearn/datasets/cifar/cifar_10/cifar_10.py` already imports `pickle`, because the CIFAR-10
  download is distributed as pickled batches. That loader is not changed by this task.
- Code style of `CLAUDE.md`.

## 7. Affected components and dependencies

| Component | Change |
|---|---|
| `ztlearn/dl/models/sequential.py` (or `trainer.py`) | `save_weights`, `load_weights` |
| `ztlearn/dl/layers/base.py`, `normalization.py` | `buffers`, `load_buffers` |
| `ztlearn/optimizers.py` | `state_dict`, `load_state_dict` |
| `ztlearn/backend/numpy_backend.py` | `save_arrays`, `load_arrays` |
| `docs/source/`, `README.rst` | a short section |

Existing tests that cover these: `tests/unit` (310) and the REFAC-004 acceptance suite (1,284).

## 8. Edge cases and failure paths

- Batch normalisation never run in training: its buffers are unset, are not written, and are
  unset after load.
- Frozen parameters and frozen models (`model.trainable = False`) are saved and loaded.
- Models built with `layer_prefix`: each model saves its own file; loading the generator's
  file into the discriminator raises `ValueError`.
- A parameter the optimizer never stepped has no optimizer entry; after a load it starts from
  step 1 as usual.
- A float64 file into a float32 model, and the reverse.
- A file truncated or not an archive; a `.npz` written by other code without the format key;
  a `.npz` containing an object array.
- `path` given as `pathlib.Path`.
- Saving twice to the same path.

## 9. Error handling requirements

Every error of section 4 is raised before any state of the model or optimizer changes.
Messages name the path and at least one offending key. No warning is suppressed.

## 10. Acceptance criteria

All tests are in `tests/acceptance/REFAC-005/`, use temporary directories, and restore
`floatx` and the seed state they change. "Each optimizer" means each class in
`OptimizationFunction._optimizers`. Model set M: an MLP with batch normalisation and dropout,
a CNN with batch normalisation and pooling, an Embedding model, and an RNN, a GRU and an LSTM
model.

| ID | Criterion | Level | Test type |
|---|---|---|---|
| AC-01 | For each model of M, after 3 training batches: `save_weights(p)` returns a path ending in `.npz` that exists; a fresh model of the same architecture, built after a different `B.seed`, gives different predictions before `load_weights` and bit-for-bit identical `predict(x)` after it (and identical `predict(x, True)` for models without dropout, after the same `B.seed`). | MANDATORY | acceptance |
| AC-02 | After the load of AC-01 every parameter value is equal to the saved model's and is not the same memory (`np.shares_memory` false); training the loaded model for one batch leaves the first model's values and a re-read of the file unchanged. | MANDATORY | acceptance |
| AC-03 | The file of AC-01, read with `numpy.load(path, allow_pickle = False)`, contains `__ztlearn__/format` equal to 1, one key per parameter name with the parameter's shape and dtype, and `<layer>/running_mean` and `<layer>/running_var` for each batch normalisation layer; and no key starting with `__optimizer__`. | MANDATORY | acceptance |
| AC-04 | Path handling of 4.1: suffix appended only when missing; `pathlib.Path` accepted; existing file overwritten; missing directory and missing file raise `FileNotFoundError`. | MANDATORY | acceptance |
| AC-05 | `load_weights` raises `ValueError` and leaves every parameter, buffer and optimizer state bit-for-bit unchanged for: a file from a model with one more layer; one layer fewer; a layer of another width (same names, other shape); another `layer_prefix`; a `.npz` without the format key; a format value of 2; a file with an object array; a text file renamed to `.npz`. The message contains the name of an offending key, or for the last three cases the path. | MANDATORY | acceptance |
| AC-06 | A batch-normalisation model never run in training saves without buffer keys; loading that file into a trained model of the same architecture leaves its batch-normalisation buffers `None`. | MANDATORY | acceptance |
| AC-07 | A model saved under `floatx` float64 loads into the same architecture built under float32: every parameter is float32 and equals the float64 value cast to float32. The reverse gives float64 parameters. | MANDATORY | acceptance |
| AC-08 | A frozen model (`trainable = False`) saves and loads; `trainable` flags and `grad` of the target model are unchanged by `load_weights`. | MANDATORY | acceptance |
| AC-09 | `save_weights` on a model with no layers, and on a model whose layers have no parameters, raises `ValueError`. `save_weights(p, optimizer = True)` and `load_weights(p, optimizer = True)` on an uncompiled model raise `RuntimeError`. | MANDATORY | acceptance |
| AC-10 | For each optimizer: a fresh optimizer's `state_dict()` is `{'optimizer': <class name>, 'parameters': {}}`; after 3 steps on two parameters it has both names, `t == 3` as `int`, numpy arrays under exactly the optimizer's state names with the parameters' shapes and dtypes, and no other keys. | MANDATORY | acceptance |
| AC-11 | For each optimizer: the arrays of `state_dict()` do not change when the optimizer steps again, and writing into them does not change the optimizer's next step. | MANDATORY | acceptance |
| AC-12 | For each optimizer: optimizer A steps 3 times; optimizer B (same class and hyperparameters) does `load_state_dict(A.state_dict())`; then A and B each step twice on equal copies of the parameters with equal gradients: the values are bit-for-bit identical, and differ from those of a third fresh optimizer for every optimizer that keeps state or uses the step count. | MANDATORY | acceptance |
| AC-13 | `load_state_dict` raises `ValueError` and leaves `state_dict()` unchanged for: another class name; a missing state name; an extra state name; `t` of `-1`, `1.5`, `True`. | MANDATORY | acceptance |
| AC-14 | For each optimizer and for the MLP and CNN of M with dropout removed, training without shuffling: run 1 trains 6 batches; run 2 trains 3 batches, `save_weights(p, optimizer = True)`, then a fresh compiled model does `load_weights(p, optimizer = True)` and trains the other 3 batches (with the same `epoch_num` values as run 1). The final parameters of run 1 and run 2 are bit-for-bit identical. With `load_weights(p)` (no optimizer) they differ for every optimizer that keeps state or uses the step count. | MANDATORY | acceptance |
| AC-15 | The file of `save_weights(p, optimizer = True)` contains `__optimizer__/class` and, for each stepped parameter, `__optimizer__/<name>/t` and one key per state name. `load_weights(p, optimizer = True)` raises `ValueError`, changing nothing, for a file saved without optimizer state, for a model compiled with another optimizer class, and for a file whose state array has another shape. `load_weights(p)` on a file with optimizer state leaves the model's optimizer state unchanged. | MANDATORY | acceptance |
| AC-16 | `save_weights` (with and without optimizer) leaves bit-for-bit unchanged: every parameter, buffer, the optimizer's `state_dict()`, `np.random.get_state()`, and the next draw of the backend generator. | MANDATORY | acceptance |
| AC-17 | `B.save_arrays` / `B.load_arrays` round-trip a dict of float32, float64, int64, bool and string arrays with keys containing `/`; `load_arrays` raises `FileNotFoundError` for a missing file and `ValueError` for an object-array file and for a non-archive; both names are in the backend's `__all__` and in `docs/source/backend.rst`. | MANDATORY | acceptance |
| AC-18 | A file whose pickled object array would run code when unpickled (a class with `__reduce__` writing a marker file) is rejected by `load_weights` and `load_arrays` with `ValueError`, and the marker file is not created. | MANDATORY | acceptance |
| AC-19 | Syntax-tree scan of `ztlearn/`: no import of `pickle`, `marshal`, `shelve` or `dill` outside `ztlearn/datasets/`; no `allow_pickle` keyword with a value other than the literal `False`; no call of `eval` or `exec`; and no numpy import outside `ztlearn/backend/`, `ztlearn/datasets/`, `ztlearn/utils/plot_utils.py`. | MANDATORY | acceptance |
| AC-20 | Two models with different `layer_prefix` (a generator and a discriminator) save to two files; each loads its own file; loading the other's raises `ValueError`. | MANDATORY | acceptance |
| AC-21 | The REFAC-004 acceptance suite, the unit suite and `tests/test_conv_pool.py` pass unchanged (run as subprocesses; marked `slow`). `ztlearn.__version__` is `2.0.0`. | MANDATORY | acceptance |
| AC-22 | The Sphinx sources under `docs/source/` mention `save_weights`, `load_weights`, `state_dict` and `load_state_dict`. | MANDATORY | acceptance |
| V-01 | Every layer class with inference-relevant state outside its parameters exposes it through `buffers()`; none is missed. | MANDATORY | verifier reading |
| V-02 | The diff changes nothing on the training path (`step`, `forward`, `backward`, `train_on_batch`) beyond what 4.2 and 4.3 need. | MANDATORY | verifier reading |
| V-03 | No existing file under `tests/unit/` or `tests/acceptance/REFAC-004/` is changed. | MANDATORY | verifier reading |

## 11. Testing strategy

- **Acceptance**: as above, on the numpy backend, in both float types where stated.
- **Unit**: implementers add unit tests for the backend functions, buffers and state dicts.
- **Regression**: the unit suite and the REFAC-004 acceptance suite (AC-21).
- **Not tested automatically**: V-01 to V-03; loading under another backend (phase 6).

## 12. Security and privacy

Weight files may come from other people. Loading must never unpickle (FR-06, AC-18, AC-19):
numpy's `.npz` reader executes arbitrary code from object arrays only when `allow_pickle` is
true. Paths are used as given, with the caller's permissions; nothing is fetched from a
network. No personal data or secrets are involved.

## 13. Risk assessment *(high risk only)*

Not high risk.

## 14. Rollback / recovery plan *(high risk only)*

Not high risk. One commit on its own branch above `ac4c41e`.

## 15. Assumptions and open questions

- Assumption: the source spec says `save_weights` writes "every parameter value", but batch
  normalisation keeps running statistics outside its parameters, and the source spec also
  requires identical predictions after a load. Buffers (4.2) are added so both hold.
- Assumption: `load_weights(path, optimizer = True)` is the counterpart of
  `save_weights(path, optimizer = True)`; the source spec names only the save side.
- Assumption: loading is strict (same names and shapes); no partial loading.
- Assumption: `state_dict` holds per-parameter state and step counts only, as the source spec
  says; hyperparameters are not saved.
- Assumption: values are converted to the target model's float type on load.
- Assumption: estimators of `ztlearn/ml` are not saved in this phase.
- Assumption: the version stays 2.0.0.
- Known and left alone: the CIFAR-10 loader unpickles the files it downloads. That is a
  pre-existing risk of that dataset's format, outside this task; it is reported to the human.
- Interpretations made by the acceptance tests (recorded before Gate A):
  - Optimizer state names are read from each class's `state_names` attribute; "keeps state"
    in AC-12 and AC-14 means that attribute is not empty. `SGD` must equal a fresh optimizer.
  - AC-05: for a file without the format key the message may name the path or
    `__ztlearn__/format`; for format 2, an object array and a text file it names the path.
    Also tested from section 4.1 and 8: truncated file, non-numeric array, unknown buffer key,
    buffer shape mismatch, duplicate and `__` names on save.
  - AC-06: "never run in training" is a model on which `forward` was never called, because
    `BatchNormalization.forward` sets its buffers on an inference call too.
  - AC-07 fixes the converted dtype for parameters; buffers only need to be a float type.
  - AC-08 checks `grad` by value, not identity.
  - AC-13: the "missing state name" case does not apply to `SGD` and is skipped for it.
  - AC-14 trains 4-sample batches with `epoch_num` = batch index + 1, and also compares the
    resumed optimizer's `state_dict()` with the uninterrupted run's.
  - AC-17: `save_arrays` writes exactly the given path, whatever its suffix.
  - `save_weights` given a `Path`: only `str(result)` is checked.
- Proof assumption: none. No criterion is `formal` or `eval`.

## 16. Approvals

| Gate | By | Date | Notes |
|---|---|---|---|
| A: spec + acceptance tests locked | | | via `scripts/lock-acceptance.sh` |
| B: human acceptance (if required) | | | Not required (medium risk) |

## 17. Traceability (filled during delivery)

| Req | AC | Implementation files | Tests | Evidence log | Verdict |
|---|---|---|---|---|---|
| FR-01 | AC-01, AC-03, AC-04, AC-09, AC-16, V-01 | | | | |
| FR-02 | AC-02, AC-05 to AC-08, AC-20 | | | | |
| FR-03 | AC-01 | | | | |
| FR-04 | AC-10 to AC-13 | | | | |
| FR-05 | AC-14, AC-15 | | | | |
| FR-06 | AC-03, AC-18, AC-19 | | | | |
| FR-07 | AC-17, AC-19 | | | | |
| FR-08 | AC-22 | | | | |
