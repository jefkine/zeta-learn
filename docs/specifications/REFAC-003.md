# REFAC-003: Backend refactor phase 3: backend module and numpy backend

| Field | Value |
|---|---|
| Task ID | REFAC-003 |
| Risk class | medium |
| Created | 2026-12-12 |
| Status | DRAFT |
| Source | `../notes/backend-refactor-spec.md` (Dec 12, 2026), "Backend interface", "Numpy backend", migration phase 3 |
| Builds on | REFAC-002 (commit `cd5a1c6`, branch `refac-002-parameters`) |
| Roadmap | `docs/architecture/backend-refactor-roadmap.md` |

## 1. Problem statement

After REFAC-002 the layers, optimizers and estimators still call numpy directly: 518 `np.`
calls in 33 files under `ztlearn/`, with in-place writes that TensorFlow and JAX arrays do not
allow. No second backend can be added without editing every layer.

Phase 3 puts one module between the library and numpy. Library code imports
`from ztlearn import backend as B` and stops importing numpy. Convolution, pooling and
embedding maths move into backend primitives. Behaviour does not change: this is a refactor
with the same results, the same float type (float64) and the same random stream.

## 2. Functional requirements

| ID | Requirement |
|---|---|
| FR-01 | `ztlearn/backend/` exists with `set_backend`, `get_backend`, selection by `ZTLEARN_BACKEND`, and `numpy_backend.py` as the reference implementation. |
| FR-02 | The backend offers the function surface of section 4.2. |
| FR-03 | Convolution, pooling and embedding are backend primitives with a forward function returning an output and an opaque cache, and a matching backward function. |
| FR-04 | No file under `ztlearn/` imports numpy, except under `ztlearn/backend/`, `ztlearn/datasets/` and `ztlearn/utils/plot_utils.py`. |
| FR-05 | Code outside the backend makes no in-place write to an array, passes no `out=` argument, and where an in-place update matters calls `iadd`, `isub` or `imul` and rebinds the result. |
| FR-06 | The numpy backend follows the implementation rules of the source spec: dtype preserved, no `np.add.at`, no fancy indexing on the training path of convolution and pooling, C-contiguous results, no thread-count setting. |
| FR-07 | Behaviour is unchanged: the REFAC-002 acceptance suite, the unit suite and `tests/test_conv_pool.py` pass without any change to their expected values. |
| FR-08 | The Sphinx docs describe the backend module; replacement text for `CLAUDE.md` is supplied. |

## 3. Non-functional requirements

- **Speed.** `benchmarks/cnn_batch.py` is recorded before and after, in the same session. No
  timing is asserted. A median more than 15% slower than "before" at either size is reported
  to the human as a finding.
- **Compatibility.** No public name of version 2.0.0 is removed. Names that move
  (`im2col`, `col2im`, `im2col_indices`, `col2im_indices`, `get_pad`, `pad_inputs`,
  `get_window_dims`) stay importable from `ztlearn.utils` and `ztlearn.utils.im2col_utils`.
  The version stays 2.0.0: phases 2 to 6 are released together as one refactor.
- **Dependencies.** None added. The numpy backend imports numpy only.
- **Numerics.** float64 stays the default (`floatx()` returns `'float64'`). float32 as the
  default, the backend's own random generator and `B.seed` are phase 4.

## 4. Public interface

### 4.1 Selection (`ztlearn/backend/__init__.py`)

```python
from ztlearn import backend as B

B.get_backend()          # -> 'numpy'
B.set_backend(name)      # 'numpy' is the only name available in this phase
B.zeros((2, 3))          # every function of section 4.2 is an attribute of the package
```

- At import the name is read from the environment variable `ZTLEARN_BACKEND`; unset or empty
  means `'numpy'`. The name is case-sensitive.
- `set_backend(name)` and an environment value that is not a known backend raise `ValueError`
  whose message lists the available names. With the environment variable, the error is raised
  when `ztlearn.backend` is imported.
- After `set_backend`, attribute access on the package (`B.zeros`) resolves to the newly
  active backend. Library code always calls `B.<function>` at call time and never binds a
  backend function at import (`from ztlearn.backend import zeros` is not used inside `ztlearn/`).
- `B.<name>` for a name that is not in the surface raises `AttributeError`.
- One backend is active per process. `set_backend` is meant to be called before any model is
  built; calling it later is not detected.

### 4.2 Function surface (`ztlearn/backend/numpy_backend.py`)

Arrays are numpy arrays. `dtype` arguments accept a string name (`'float32'`, `'float64'`,
`'int64'`, `'bool'`) or `None`.

| Group | Signatures |
|---|---|
| Creation | `zeros(shape, dtype = None)`, `ones(shape, dtype = None)`, `zeros_like(x, dtype = None)`, `eye(n_rows, n_cols = None, dtype = None)`, `arange(start, stop = None, step = 1, dtype = None)`, `asarray(obj, dtype = None)` |
| Elementwise | `add(x1, x2)`, `subtract(x1, x2)`, `multiply(x1, x2)`, `divide(x1, x2)`, `exp(x)`, `log(x)`, `sqrt(x)`, `square(x)`, `abs(x)`, `maximum(x1, x2)`, `clip(x, min = None, max = None)`, `where(condition, x1, x2)`, `tanh(x)`, `sign(x)` |
| Reductions | `sum`, `mean`, `var`, `max`, `prod`, each `(x, axis = None, keepdims = False)`; `argmax(x, axis = None, keepdims = False)` |
| Linear algebra | `matmul(x1, x2)`, `transpose(x, axes = None)`, `tensordot(x1, x2, axes = 2)` |
| Shape | `reshape(x, shape)`, `concatenate(arrays, axis = 0)`, `stack(arrays, axis = 0)`, `repeat(x, repeats, axis = None)`, `pad(x, pad_width, mode = 'constant', constant_values = 0)` |
| Random | `normal(loc = 0.0, scale = 1.0, size = None, dtype = None)`, `uniform(low = 0.0, high = 1.0, size = None, dtype = None)`, `dropout_mask(shape, keep_prob, dtype = None)`, `permutation(n)` |
| In-place-or-return | `iadd(x, y)`, `isub(x, y)`, `imul(x, y)` |
| Network primitives | section 4.3 |
| Conversion | `to_numpy(x)`, `floatx()`, `set_floatx(name)`, `shape(x)`, `dtype(x)` |

- Semantics are those of the numpy function of the same name with those arguments
  (`transpose` with `axes = None` reverses the axes; `clip` with `None` leaves that side open).
- **Float type.** `floatx()` returns `'float64'` unless changed; `set_floatx` accepts
  `'float32'` and `'float64'` and raises `ValueError` otherwise. `zeros`, `ones`, `eye`,
  `normal`, `uniform` and `dropout_mask` return `floatx()` when `dtype` is `None`.
  `zeros_like` and `asarray` keep the dtype of their argument when `dtype` is `None`;
  `arange` with integer arguments returns an integer array.
- **Dtype preservation.** A function whose array inputs are all float32 returns float32
  (`argmax`, `permutation`, `shape`, `dtype`, and comparisons excepted). A Python `float` or
  `int` argument never upcasts a float32 array.
- **Random.** In this phase the four random functions draw from numpy's global generator, so
  `np.random.seed(n)` by the user still makes runs repeatable, exactly as after REFAC-002.
  `dropout_mask(shape, keep_prob)` returns an array whose elements are `0` or `1 / keep_prob`,
  each kept with probability `keep_prob`. `permutation(n)` returns the integers `0 .. n - 1`
  in random order. `B.seed` does not exist yet.
- **In-place-or-return.** `iadd(x, y)` returns `x + y`. On the numpy backend it writes into
  `x` and returns the same object. Callers rebind (`p.value = B.isub(p.value, delta)`) and must
  not rely on `x` having changed.
- `to_numpy(x)` returns a numpy array with the same values (the same object is allowed);
  `shape(x)` returns a tuple of Python ints; `dtype(x)` returns the dtype name as a string.
- **Extra functions.** Library code needs more than this list (for example `power`,
  `expand_dims`, `argmin`, `linalg_svd`). The backend may offer further functions, named and
  ordered as in the Python Array API standard where it defines them. Every function the
  backend exports is listed, with its signature, in `docs/source/backend.rst`, and
  `numpy_backend.__all__` is that list. Nothing reaches numpy through an escape hatch: the
  backend does not export the `numpy` module or a generic "call numpy by name" function.

### 4.3 Network primitives

Image layout is `(N, C, H, W)`. `strides` and `pool_size` are pairs `(height, width)`.
`padding` is `'valid'` or `'same'`, with the meaning the layers give those words today
(`get_pad`).

```python
out, cache          = B.conv2d_forward(x, weights, bias, strides, padding)
dx, dweights, dbias = B.conv2d_backward(grad, cache)

out, cache = B.max_pool2d_forward(x, pool_size, strides, padding)
dx         = B.max_pool2d_backward(grad, cache)

out, cache = B.avg_pool2d_forward(x, pool_size, strides, padding)
dx         = B.avg_pool2d_backward(grad, cache)

out      = B.embedding_lookup(weights, indices)
dweights = B.embedding_backward(grad, indices, num_embeddings)
```

- `conv2d`: `weights` is `(F, C, kh, kw)`, `bias` is `(F, 1)`; `out` is `(N, F, H_out, W_out)`;
  `dx`, `dweights`, `dbias` have the shapes of `x`, `weights`, `bias`.
- `cache` is opaque: callers pass it to the matching backward function and do nothing else
  with it. A backward function does not modify its cache, so it may be called twice with the
  same cache and give the same result.
- Max pooling sends the gradient of each window to its first maximum in row-then-column order.
- `embedding_lookup`: `weights` is `(num_embeddings, D)`, `indices` an integer array of any
  shape; `out` has shape `indices.shape + (D,)`. `embedding_backward`: `grad` has the shape of
  `out`; the result is `(num_embeddings, D)` and a row used several times receives the sum.
- `Conv2D`, `MaxPooling2D`, `AveragePool2D` and `Embedding` call these primitives and contain
  no convolution, pooling or lookup maths of their own. `ConvLoop2D` and `ConvToeplitzMat`
  stay as layer code written with `B` functions (they are the teaching versions).
- The slice-based `im2col` and `col2im` move into the numpy backend. The fancy-indexing
  `im2col_indices` and `col2im_indices` move to `ztlearn/backend/reference.py`, which is the
  test reference and is exempt from the rules of section 6 marked "training path".

### 4.4 Rules for code outside `ztlearn/backend/`

1. No `import numpy` and no `from numpy ...`, except in `ztlearn/datasets/**` and
   `ztlearn/utils/plot_utils.py`.
2. No in-place write to an array: no `x[idx] = ...`, no `x[idx] += ...`, no `+=`, `-=`, `*=`,
   `/=` on an array, no `out =` argument.
3. Where an in-place update matters for speed: `iadd`, `isub`, `imul`, rebinding the result.
4. Allowed on arrays without going through `B`: the Python operators `+ - * / ** @`, unary
   minus, comparisons, basic indexing and slicing for reading, and the attribute `.shape`.
   Array methods and other attributes (`.sum()`, `.reshape()`, `.T`, `.astype()`, `.copy()`,
   `.dtype`) are not used; the `B` function is.
5. Hyperparameters are Python floats, never numpy scalars. `get_learning_rate`, decayers and
   regularizer weights return or hold Python `float`.

### 4.5 Unchanged interfaces

Everything in REFAC-002 section 4 (`Parameter`, the layer contract, `Optimizer.step`,
`Sequential`, objectives, activations, estimators) keeps its signatures and results.
`ztlearn.utils` keeps every name it exports today. Functions in `ztlearn.utils` and the
estimators accept numpy arrays and return backend arrays, which on the numpy backend are
numpy arrays, so the examples run unchanged.

## 5. Inputs, outputs and state changes

| Input | Expected output / state change |
|---|---|
| `ZTLEARN_BACKEND` unset, `import ztlearn.backend as B` | `B.get_backend() == 'numpy'` |
| `ZTLEARN_BACKEND=nope python -c "import ztlearn.backend"` | Non-zero exit; `ValueError` naming `numpy` |
| `B.set_backend('nope')` | `ValueError`; the active backend is unchanged |
| `B.zeros((2, 3))` | float64 zeros of shape `(2, 3)`; after `B.set_floatx('float32')`, float32 |
| `B.multiply(B.ones((2,), 'float32'), 0.5)` | float32 |
| `x2 = B.isub(x, y)` on numpy | `x2 is x`; values `x_before - y` |
| `B.conv2d_forward` then `B.conv2d_backward` | Equal to `Conv2D` at commit `cd5a1c6` for the same inputs, within `1e-12` |
| Training any model with every array made read-only on return from the backend | Same losses and weights as normal; no "read-only" error |

## 6. Architectural constraints

- `numpy_backend.py` (and helper modules it imports under `ztlearn/backend/`, other than
  `reference.py`):
  - no `np.add.at` anywhere;
  - on the training path of convolution and pooling, no fancy (integer-array) indexing;
  - arrays returned by the network primitives are C-contiguous;
  - no function creates a float64 array from float32 inputs;
  - sets no thread count and imports no thread-control package.
- The backend is a module of plain functions over the backend's own array type. No array
  wrapper class, no automatic differentiation (source spec open decision 1, as assumed).
- Layers keep their hand-written backward passes and their docstrings with paper references.
- Random draws keep the order and the generator they have at `cd5a1c6`, so that seeded runs
  give the same numbers before and after this task (see AC-17).
- Dataset loaders and `plot_utils.py` stay numpy-only and are not edited, except where they
  call a moved helper.
- Code style follows `CLAUDE.md`. `ztlearn/__init__.py` and the package `__init__.py` files
  re-export `backend`.
- Tests may import numpy. `tests/unit/**` and `tests/test_conv_pool.py` change only where an
  import path or a module-private name they used has moved; no expected value changes.

## 7. Affected components and dependencies

| Component | Change | Risk of side effects |
|---|---|---|
| `ztlearn/backend/__init__.py`, `numpy_backend.py`, `reference.py` (new) | Backend, primitives, reference im2col | New code under every other module |
| `ztlearn/utils/im2col_utils.py`, `conv_utils.py` | Become re-exports or `B`-based helpers | Import paths used by tests and examples |
| `dl/layers/**` | All maths through `B`; conv, pooling, embedding call primitives; loops that wrote into arrays rebuilt without in-place writes | High: every layer is touched; covered by the gradient tests and REFAC-002 acceptance |
| `activations.py`, `objectives.py`, `optimizers.py`, `initializers.py`, `regularizers.py`, `decayers.py` | Through `B`; Python-float hyperparameters | Medium |
| `dl/models/trainer.py`, `sequential.py` | Through `B` | Low |
| `ml/**`, `toolkit/optviz.py` | Through `B` (needs extra backend functions such as SVD) | Medium |
| `utils/data_utils.py`, `sequence_utils.py`, `text_utils.py` | Through `B`; seeded helpers keep their results | Medium: `train_test_split` results are pinned by a unit test |
| `docs/source/backend.rst` (new), other docs | Backend page | Low |
| `tests/acceptance/REFAC-002/**` | Not edited; must keep passing | See section 15 |

## 8. Edge cases and failure paths

- Invalid input: unknown backend name (argument or environment) raises `ValueError`;
  `set_floatx` with another name raises `ValueError`; an unknown attribute on the package
  raises `AttributeError`. Shape errors inside backend functions surface as the numpy error.
- Missing data: `ZTLEARN_BACKEND` unset or empty selects numpy.
- Permissions: not applicable.
- Dependency failure / timeout: not applicable. A backend whose library is not installed is a
  phase 6 concern; in this phase only `'numpy'` is a known name.
- Duplicates / concurrency: `set_backend('numpy')` when numpy is already active is a no-op.
  `set_floatx` is process-wide state; tests that change it restore it.
- Empty inputs: `concatenate` and `stack` of an empty list raise the numpy error. `iadd` with
  shapes that do not broadcast into `x` raises and leaves `x` unchanged.
- Integer inputs: `embedding_lookup` with a float index array raises `TypeError` or
  `IndexError`, as numpy does; recurrent layers given integer input arrays still work, as
  after REFAC-002.

## 9. Error handling requirements

Errors from the array library are not caught or translated. Messages for the two `ValueError`
cases of the backend name and float type list the accepted values.

## 10. Acceptance criteria

| ID | Criterion (Given / When / Then) | Level | Test type | Test(s) |
|---|---|---|---|---|
| AC-01 | With `ZTLEARN_BACKEND` unset or empty, `ztlearn.backend.get_backend()` is `'numpy'`; with `ZTLEARN_BACKEND=numpy` the same; with `ZTLEARN_BACKEND=nope`, importing `ztlearn.backend` in a subprocess exits non-zero with a `ValueError` whose message contains `numpy`. | MANDATORY | acceptance | `tests/acceptance/REFAC-003/` |
| AC-02 | `set_backend('numpy')` succeeds; `set_backend('nope')` raises `ValueError` and leaves `get_backend()` unchanged; an attribute not in the surface raises `AttributeError`. `ztlearn.backend` is reachable as `ztlearn.backend` and `from ztlearn import backend`. | MANDATORY | acceptance | same |
| AC-03 | Every function named in section 4.2 and 4.3 is an attribute of `ztlearn.backend` and accepts the listed arguments by position and by keyword name. | MANDATORY | acceptance | same |
| AC-04 | Each creation, elementwise, reduction, linear-algebra and shape function returns the same values as the numpy function of that name on float64 inputs (compared with `numpy` called directly in the test), including `axis` and `keepdims` variants, `transpose` with and without `axes`, `clip` with one side `None`, and `pad` with constant mode. | MANDATORY | acceptance | same |
| AC-05 | Float type: `floatx()` is `'float64'` by default; `zeros`, `ones`, `eye`, `normal`, `uniform`, `dropout_mask` return float64, and float32 after `set_floatx('float32')`; an explicit `dtype` wins; `set_floatx('float16')` raises `ValueError`; `zeros_like` and `asarray` keep their argument's dtype; `arange(5)` is an integer array. | MANDATORY | acceptance | same |
| AC-06 | Dtype preservation: for every elementwise, reduction (other than `argmax`), linear-algebra and shape function, `iadd`, `isub`, `imul`, and every network primitive, float32 array inputs give float32 results, also when a second operand is a Python `float` or `int`. | MANDATORY | acceptance | same |
| AC-07 | `iadd`, `isub`, `imul` return `x + y`, `x - y`, `x * y`; on the numpy backend the returned object is `x`. | MANDATORY | acceptance | same |
| AC-08 | Random functions: shapes and dtypes as requested; `dropout_mask` contains only `0` and `1 / keep_prob` with a kept fraction within 0.02 of `keep_prob` over 100,000 elements; `permutation(n)` is a permutation of `0 .. n - 1`; after `np.random.seed(s)` each function returns the same values on two calls with the same seed. `ztlearn.backend` has no attribute `seed`. | MANDATORY | acceptance | same |
| AC-09 | `conv2d_forward` and `conv2d_backward` equal a reference built in the test from `im2col_indices` and `col2im_indices` within `1e-10`, for strides `(1, 1)` and `(2, 1)`, padding `'valid'` and `'same'`; the three gradients also match finite differences within `1e-5`. Calling the backward function twice with one cache gives equal results. | MANDATORY | acceptance | same |
| AC-10 | Max and average pooling primitives: forward equals a direct loop over windows written in the test; backward matches finite differences within `1e-5` (inputs without ties for max); with a tie, the whole gradient of the window goes to its first maximum in row-then-column order; for pool sizes `(2, 2)` and `(3, 2)`, strides `(1, 1)` and `(2, 2)`, both paddings. | MANDATORY | acceptance | same |
| AC-11 | `embedding_lookup` returns `weights[indices]` with shape `indices.shape + (D,)`; `embedding_backward` returns `(num_embeddings, D)`, equal to the sum of gradient rows per index, including an index used twice and an index never used (zero row). | MANDATORY | acceptance | same |
| AC-12 | Results of the network primitives (outputs and gradients) are C-contiguous. | MANDATORY | acceptance | same |
| AC-13 | No `.py` file under `ztlearn/` outside `ztlearn/backend/`, `ztlearn/datasets/` and `ztlearn/utils/plot_utils.py` contains an import of numpy in any form (`import numpy`, `from numpy`, `__import__('numpy')`, `importlib.import_module('numpy')`), checked on the syntax tree; and none contains `from ztlearn.backend import <function>` or `from ztlearn.backend.numpy_backend import`. | MANDATORY | acceptance | same |
| AC-14 | In the same set of files, checked on the syntax tree: no call passes a keyword argument named `out`; no augmented assignment has a subscript as its target; no call is made to a method named `sum`, `mean`, `reshape`, `astype`, `copy`, `transpose`, `dot`, `flatten`, `ravel`, `squeeze`, `fill`, `argmax`, `max`, `min`, `var`, `std`, `clip`, `repeat`, `tolist` on anything other than the name `B` or a builtin container literal; no attribute `.T` is read. | MANDATORY | acceptance | same |
| AC-15 | Read-only run. With every function of `ztlearn.backend` wrapped so that each array it returns is marked read-only, and `iadd`, `isub`, `imul` replaced by versions that return a new array: one `fit` epoch and one `predict` run to completion for (a) the digits CNN architecture on random data, (b) a model with `Embedding`, `RNN`, `GRU`, `LSTM` layers in turn, (c) a model with `ConvLoop2D`, `AveragePool2D`, `UpSampling2D`, `LayerNormalization1D`, `Reshape`, and (d) `LinearRegression`, `LogisticRegression`, `Perceptron`, `KMeans` and `PCA` `fit` and `predict` (or `transform`); for each of the eight optimizers on a `Dense` model. No error is raised, and losses and final parameter values equal those of the same seeded run without the wrapping within `1e-10`. | MANDATORY | acceptance | same |
| AC-16 | `ztlearn/backend/numpy_backend.py` and the modules it imports under `ztlearn/backend/` except `reference.py` do not contain `add.at`, `threadpoolctl`, `set_num_threads`, `OMP_NUM_THREADS`, `MKL_NUM_THREADS` or `OPENBLAS_NUM_THREADS`. The backend exports no attribute that is the `numpy` module. `numpy_backend.__all__` exists, every name in it is callable, and every name in it appears in `docs/source/backend.rst`. | MANDATORY | acceptance | same |
| AC-17 | Same numbers as before the task. After `np.random.seed(0)`, building the digits CNN, the GRU sequence model and a `Dense` MLP and training each for three batches on fixed random data gives losses and parameter values equal, within `1e-9`, to the values recorded from commit `cd5a1c6` and stored in the acceptance test directory. `train_test_split(random_seed = 5)` returns the same split as at `cd5a1c6`. | MANDATORY | acceptance | same |
| AC-18 | `pytest tests/acceptance/REFAC-002 -q`, slow tests included, passes with the files of that directory unchanged from commit `cd5a1c6` (its lock still verifies). | MANDATORY | acceptance | same (marked `slow`) |
| AC-19 | `pytest tests/unit -q -rA` exits 0 with zero failed, errors, skipped, xfailed and xpassed and at least 137 passed; `pytest tests/test_conv_pool.py -q` reports `32 passed`; `ztlearn.utils` and `ztlearn.utils.im2col_utils` still export `im2col`, `col2im`, `im2col_indices`, `col2im_indices`, `get_pad`, `pad_inputs`, `get_window_dims`. | MANDATORY | acceptance | same |
| AC-20 | `Conv2D`, `MaxPooling2D`, `AveragePool2D` and `Embedding` reach their maths through the primitives: with a `ztlearn.backend` primitive replaced by a recording wrapper, one forward and backward pass of each layer calls its forward and backward primitive exactly once each. | MANDATORY | acceptance | same |
| AC-21 | Hyperparameters are Python floats: `get_learning_rate` returns `float` for every optimizer with and without decay; every `DecayFunction` result is `float`; training a `Dense` model whose parameters were cast to float32 with `sgd` and with `adam` leaves the parameter values float32. | MANDATORY | acceptance | same |
| AC-22 | `docs/source/backend.rst` exists, is included from the docs index, and describes selection, the function groups, the primitives and the rules of section 4.4. | MANDATORY | acceptance | same |
| AC-23 | `benchmarks/cnn_batch.py --size 8 --repeats 2 --warmup 1 --json PATH` exits 0 with `-W error::RuntimeWarning` and writes JSON in the REFAC-001 format. | MANDATORY | acceptance | same |

Criteria the independent verifier judges by reading:

- V-01 (MANDATORY): outside the backend, no array is written in place by a route the syntax
  checks of AC-14 cannot see (for example `x += y` on an array, or `x[i] = v`): read every
  changed file under `ztlearn/dl/layers/` and `ztlearn/optimizers.py`.
- V-02 (MANDATORY): on the training path of convolution and pooling the numpy backend uses no
  integer-array indexing.
- V-03 (MANDATORY): no expected value in `tests/unit/**` or `tests/test_conv_pool.py` changed
  (compare with `cd5a1c6`).
- V-04 (MANDATORY): the backend has no escape hatch to numpy (a generic dispatcher, an
  exported module, or `getattr(np, name)` on caller-supplied names).

## 11. Testing strategy

- **Acceptance** (`tests/acceptance/REFAC-003/`): function-by-function comparison with numpy
  (AC-04 to AC-08), primitives against references and finite differences (AC-09 to AC-12),
  syntax-tree scans (AC-13, AC-14, AC-16), the read-only run (AC-15), recorded numbers from
  the previous commit (AC-17), and the earlier suites (AC-18, AC-19).
- **Recorded numbers for AC-17.** The acceptance-test author writes a small generator script
  in the acceptance directory, runs it on the tree at `cd5a1c6` (the current tree before
  implementation), and stores its output as a data file next to the tests. The script uses
  only the public interface of REFAC-002. This is the one place where expected values come
  from running existing code; the justification is that this task's requirement is "same
  results as before".
- **Unit**: the implementers add unit tests for the backend functions they add beyond
  section 4.2 and for each primitive.
- **Regression**: the unit suite and the REFAC-002 acceptance suite.
- **Not tested automatically**: V-01 to V-04; benchmark comparison (orchestrator); the long
  examples, which stay not executed as in REFAC-002.
- The read-only run finds writes into arrays that came from the backend. It cannot find a
  write into an array produced by a Python operator outside the backend; V-01 covers that.

## 12. Security and privacy

N/A. Numerical library code; no credentials, personal data or network input. The environment
variable selects among built-in names only and is never used to import an arbitrary module.

## 13. Risk assessment *(high risk only)*

Not high risk.

## 14. Rollback / recovery plan *(high risk only)*

Not high risk. One commit on a branch; reverting it restores the state of commit `cd5a1c6`.

## 15. Assumptions and open questions

- Assumption (source spec open decision 1, taken as written): a backend provides array
  operations only.
- Assumption: the source spec's final acceptance item ("no file outside `ztlearn/backend/`,
  `ztlearn/datasets/` and `plot_utils.py` imports numpy") is met in this phase for the whole
  library, including `ztlearn/ml`, `ztlearn/toolkit` and the other `ztlearn/utils` modules,
  although the migration plan names only layers, activations, objectives, optimizers,
  initializers, regularizers and decayers for phase 3. No later phase would otherwise do it.
- Assumption: `B.seed` and the backend-owned generator are phase 4 ("move all random draws to
  the backend generator"). In this phase the random functions use numpy's global generator, so
  REFAC-002's seeding behaviour and its acceptance test AC-24 keep holding.
- Assumption: `floatx` and `set_floatx` exist now with float64 as the default; the default
  changes to float32 in phase 4. Training end to end in float32 is not claimed in this phase
  beyond AC-06 and AC-21.
- Assumption: Python operators, read indexing and `.shape` on arrays are allowed outside the
  backend (section 4.4 rule 4), because every candidate backend supports them. The source spec
  lists `add`, `multiply`, `matmul` and the rest as functions but does not forbid operators.
- Assumption: the surface of the source spec is a minimum; the extra functions the library
  needs are added and documented (section 4.2).
- Assumption: the version stays 2.0.0. The REFAC-002 acceptance suite, which AC-18 requires
  to pass unchanged, asserts 2.0.0; nothing has been released between the phases.
- Interpretations made by the acceptance tests (recorded before Gate A):
  - AC-14 does not flag a method call whose owner is an imported standard-library module
    (for example `copy.copy(...)`).
  - AC-09: `im2col_indices` takes one scalar stride, so for strides `(2, 1)` the reference is
    the stride-1 reference sub-sampled by the strides, with padding from `get_pad`.
  - `'same'` padding is zero padding, also for max pooling, as the layers do at `cd5a1c6`.
    Pooling is tested only on sizes where the windows tile the padded input exactly, which
    the layers require today.
  - AC-13 allows `from ztlearn.backend import reference` and forbids importing anything else
    by name from `ztlearn.backend` or from `ztlearn.backend.numpy_backend`.
  - AC-08: `normal`, `uniform` and `permutation` are compared with the matching `np.random`
    call under the same seed; `dropout_mask` is checked statistically.
  - AC-22 checks for keywords in `backend.rst` (`ZTLEARN_BACKEND`, the group names, the
    primitive names, "in-place", "import numpy").
  - AC-19 and AC-23 tests that start subprocesses are marked `slow`; nothing deselects `slow`.
  - Section 4.4 rule 5 is tested for learning rates and decay results only; regularizer
    weights are left to the verifier's reading.
- The REFAC-002 acceptance suite is expected to stay valid through this phase and is run as
  AC-18. Phase 4 will invalidate parts of it (seeding through `B.seed`, float32 defaults);
  that is handled in the phase 4 spec.
- Still open from REFAC-002 and not part of this task: human sign-off on its conditional pass,
  deletion of the obsolete REFAC-001 acceptance tests and lock, the `CLAUDE.md` text, and the
  long examples that were never executed.
- `CLAUDE.md` text for the backend rules is supplied in an implementation report for the
  human to apply.
- Proof assumption: none. No criterion is `formal`.

## 16. Approvals

| Gate | By | Date | Notes |
|---|---|---|---|
| A: spec + acceptance tests locked | | | via `scripts/lock-acceptance.sh` |
| B: human acceptance (if required) | | | Not required (medium risk) |

## 17. Traceability (filled during delivery)

| Req | AC | Implementation files | Tests | Evidence log | Verdict |
|---|---|---|---|---|---|
| FR-01 | AC-01, AC-02 | | | | |
| FR-02 | AC-03 to AC-08 | | | | |
| FR-03 | AC-09 to AC-12, AC-20 | | | | |
| FR-04 | AC-13, V-04 | | | | |
| FR-05 | AC-14, AC-15, V-01 | | | | |
| FR-06 | AC-06, AC-12, AC-16, V-02 | | | | |
| FR-07 | AC-17, AC-18, AC-19, AC-23, V-03 | | | | |
| FR-08 | AC-22 | | | | |
