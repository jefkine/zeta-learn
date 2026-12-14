# FEAT-002: Backend functions for sequence models

| Field | Value |
|---|---|
| Task ID | FEAT-002 |
| Risk class | medium |
| Created | 2026-12-13 |
| Status | DRAFT |
| Source | Human request of 2026-12-13 (LLM building blocks as layers), step 2 of the plan, first half. The second half (GELU, SiLU, last-axis `LayerNormalization`, `RMSNorm`) is a separate task, FEAT-003. |
| Builds on | commit `cf4503e` (branch `feat-001-composite-layers`) |

## 1. Problem statement

The later steps of the plan (activations, the language-model loss, attention, positional
encodings, mixture of experts, text generation) need array operations that the backend does
not have:

| Needed by | Operation | Missing function |
|---|---|---|
| Sinusoidal positional encodings, rotary embeddings | sine and cosine | `sin`, `cos` |
| GELU (exact form) | error function | `erf` |
| Causal attention mask | lower triangle | `tril` |
| Sparse cross-entropy (pick the target's log-probability) | index along an axis | `take_along_axis` |
| Top-k routing in a mixture of experts, top-k sampling | ordering | `argsort` |
| Nucleus (top-p) sampling | running sum | `cumsum` |

Library code may not import numpy, so each must be a backend function, on both backends, with
a tape rule where it is differentiable. This task adds these seven functions and nothing that
uses them. All backend additions of the plan are collected here because every addition needs
changes to three locked suites (section 7); doing it once means one round of re-locks.

Deliberately **not** added: `softmax` / `log_softmax` (written in library code from `max`,
`exp`, `sum`, `log`, which the tape already traces), a sampling function (Gumbel-max sampling
needs only `uniform`, `log`, `argmax`), `triu`, `sort`, `topk`, `einsum`.

## 2. Functional requirements

| ID | Requirement |
|---|---|
| FR-01 | `sin`, `cos`, `erf`, `tril`, `cumsum`, `take_along_axis` and `argsort` exist on the numpy backend and on the torch backend, in both `__all__` lists, with the signatures and results of section 4. |
| FR-02 | The two backends give the same values, shapes and dtype names for the same inputs; numpy's result types are the rule. |
| FR-03 | On the numpy tape (`auto` mode), `sin`, `cos`, `erf`, `tril`, `cumsum` and `take_along_axis` are differentiable with respect to `x`; `argsort` is an information function (its result is a plain array and it accepts a traced `Variable`). On torch, `torch.autograd` differentiates the first six. |
| FR-04 | `docs/source/backend.rst` names and describes the seven functions. |
| FR-05 | Nothing else changes: every existing backend function, layer, model and file behaves as before. |

Out of scope: any layer, activation or objective that uses the new functions; GPU; the
functions listed as not added in section 1.

## 3. Non-functional requirements

- **Compatibility.** Existing names keep their position in both `__all__` lists; the seven
  new names are added, so each list has 119 names. Version stays 2.0.0.
- **Accuracy.** float64 `erf` within `1e-15` absolute of the exact value on [-6, 6]; float32
  within `1e-6`.
- **Speed.** `benchmarks/cnn_batch.py` and `benchmarks/rnn_batch.py` (numpy, `manual`, 4
  threads): at most 1.05 times the time at `cf4503e` (orchestrator measurement).
- **Import rule.** On the numpy backend `import ztlearn` still does not import torch.

## 4. Public interface

All seven are reached as `B.<name>` and accept backend arrays, numpy arrays and lists, like
the existing functions. "Float rule" below means the rule of the existing `exp` and `tanh`:
a float array keeps its dtype; an integer or bool array gives float64; a Python `int` or
`float` gives a Python `float`.

```text
sin(x)                                  elementwise sine, float rule
cos(x)                                  elementwise cosine, float rule
erf(x)                                  elementwise error function 2/sqrt(pi) * integral_0^x exp(-t^2) dt, float rule
tril(x, k = 0)                          x with the elements above the k-th diagonal of the last two axes set to zero
cumsum(x, axis = None)                  running sum along axis; axis None runs over the flattened array (1-D result)
take_along_axis(x, indices, axis)       values of x picked by indices along axis
argsort(x, axis = -1, descending = False)   int64 indices that sort x along axis
```

- **`tril`**: `x` needs at least 2 dimensions (`ValueError` otherwise, on both backends; this
  differs from numpy, which turns a 1-D input into a matrix). Any `k`, also negative and
  beyond the shape. dtype and shape kept, for float, integer and bool arrays.
- **`cumsum`**: result dtype as numpy: floats kept; bool and integers narrower than 64 bits
  give int64. A negative `axis` counts from the end; an axis out of range raises.
- **`take_along_axis`**: `indices` is an integer array with the same number of dimensions as
  `x`; on the other axes each size of `indices` and of `x` must be equal or 1 (broadcast), as
  in numpy. Negative indices count from the end. An index out of range raises `IndexError`
  on both backends. `axis` is required and is an integer (numpy's `axis = None` form is not
  offered). The result has the dtype of `x`.
- **`argsort`**: stable on both backends: among equal elements the one with the lower index
  comes first, **for both directions** (so `descending = True` is not the reverse of the
  ascending result when there are ties). bool, integer and float inputs. Result dtype int64,
  shape of `x`. The position of NaN is not specified.
- **Tape (numpy, `auto` mode)**, gradients with respect to `x` for upstream gradient `g`:
  `sin`: `g * cos(x)`; `cos`: `-g * sin(x)`; `erf`: `g * 2/sqrt(pi) * exp(-x^2)`;
  `tril`: `tril(g, k)`; `cumsum`: the running sum of `g` taken from the end of the axis
  (reshaped to the shape of `x` when `axis` is None); `take_along_axis`: `g` added into a zero
  array of the shape of `x` at the picked positions, a position picked several times
  receiving the sum. `k`, `axis` and `indices` are constants: a traced `Variable` given for
  `indices` is used as its plain value. `argsort` is in the tape's information set.
- The implementation of `erf` on numpy may use `scipy.special` (scipy is already a required
  dependency) or numpy only; scipy may be imported only under `ztlearn/backend/`.

## 5. Inputs, outputs and state changes

| Input | Expected output |
|---|---|
| `B.sin(0.0)`, `B.cos(0)`, `B.erf(0.0)` | `0.0`, `1.0`, `0.0`, each a Python `float` |
| `B.erf([-1.0, 0.5])` | `[-0.8427007929497149, 0.5204998778130465]`, float64 |
| `B.tril(ones((3, 3)))` | `[[1, 0, 0], [1, 1, 0], [1, 1, 1]]` |
| `B.tril(ones((3, 3)), k = -1)` | `[[0, 0, 0], [1, 0, 0], [1, 1, 0]]` |
| `B.cumsum([[1, 2], [3, 4]], axis = 1)` | `[[1, 3], [3, 7]]`, int64 |
| `B.cumsum([[1, 2], [3, 4]])` | `[1, 3, 6, 10]` |
| `B.take_along_axis([[10, 20, 30], [40, 50, 60]], [[2], [0]], axis = 1)` | `[[30], [40]]` |
| `B.argsort([3, 1, 3, 2])` | `[1, 3, 0, 2]` |
| `B.argsort([3, 1, 3, 2], descending = True)` | `[0, 2, 3, 1]` |

No state is changed and no file format is touched.

## 6. Architectural constraints

- Files that may change: `ztlearn/backend/numpy_backend.py`, `ztlearn/backend/torch_backend.py`,
  `ztlearn/autodiff/rules.py`, `docs/source/backend.rst`, `CLAUDE.md` (only if a stated fact
  becomes wrong), new unit, integration and regression tests. Any other library file only
  with a reason in the implementation report. `ztlearn/autodiff/dispatch.py` should not need
  a change.
- The two backends keep the same `__all__` set, the same argument names and defaults.
- The rules in `rules.py` are written against the backend (`B.<function>`), as the existing
  ones, and use no in-place write.
- No library code outside `ztlearn/backend/` and `ztlearn/autodiff/rules.py` uses the new
  functions in this task.
- No test file under `tests/unit/` contains the text `skip` or `xfail`. No existing test file
  changes other than those of section 7.
- Code style of `CLAUDE.md`.

## 7. Changes to locked tests of earlier tasks

Adding a backend function contradicts three locked suites as they stand. The human's lock of
this task and re-lock of each suite below is the approval of these changes; the acceptance-test
author makes them before Gate A, and nothing else in those suites changes.

| Suite and file | Why it breaks | Change |
|---|---|---|
| REFAC-008 `tests/acceptance/REFAC-008/test_functions.py` | `test_ac04_guard_every_function_has_a_case_or_a_reason` requires a conformance case (numpy against torch) for every name of `__all__`. | Add cases for the seven functions to the table, in its existing style: every dtype group the function accepts, 0-d and empty arrays where valid, every argument form of section 4. Nothing is added to the exclusion list. No existing case changes. |
| REFAC-010 `tests/acceptance/REFAC-010/test_static_docs.py` | `test_ac12_backend_all_lists_are_unchanged` requires each `__all__` to equal the list stored at `e2a2e47`. That criterion was a constraint on REFAC-010 itself ("this task adds no function"), written as a permanent one. | The comparison becomes: the current list **with the names that are not in the stored list removed** equals the stored list (same names, same order). The stored file is not changed. A removed, renamed or reordered name still fails. |
| FEAT-001 `tests/acceptance/FEAT-001/test_static_docs.py` | `test_ac15_backend_all_lists_are_unchanged`: the same, against the list stored at `1682a61`. | The same change. |

Before Gate A the acceptance-test author also searches every acceptance suite for any other
test that reacts to new backend names, new entries of `RULES` or of the tape's information
set, or the count 112, and reports each one; a further change needs the human's approval and
is added to this table.

## 8. Edge cases and failure paths

- Shapes: 0-d (where the function allows it), empty arrays (`(0, 3)`), 1-D, 3-D and 4-D;
  `tril` on a batch of matrices `(2, 3, 4, 4)` and on non-square matrices.
- dtypes: float32, float64, int32, int64, bool; Python numbers for `sin`, `cos`, `erf`.
- `erf` at 0, at ±1e-300, at ±6 and beyond (±1.0 exactly from about ±6), at ±inf; odd
  symmetry `erf(-x) == -erf(x)`.
- `cumsum` of an empty array; along each axis of a 3-D array; negative axis.
- `take_along_axis`: repeated indices, negative indices, broadcasting in both directions, an
  out-of-range index, `indices` with a wrong number of dimensions (raises on both backends),
  indices given as int32 and as a list.
- `argsort`: all equal elements, already sorted, reverse sorted, ties in both directions,
  each axis of a 3-D array, bool input, a single element, an empty axis.
- Tape: each rule on inputs used twice in one expression; `take_along_axis` with repeated
  indices; `cumsum` with `axis = None`; a traced `Variable` passed to `argsort`.
- The functions accept lists and numpy arrays on the torch backend and return tensors.

## 9. Error handling requirements

`tril` of an array with fewer than 2 dimensions: `ValueError`. `take_along_axis` with an
out-of-range index: `IndexError`; with `indices` of a different number of dimensions:
`ValueError`. An axis out of range: the exception numpy raises (`AxisError`, which is an
`IndexError` and a `ValueError`) on numpy, and an `IndexError` on torch. The exception types
are the same on both backends where a type is named here.

## 10. Acceptance criteria

Tests are in `tests/acceptance/FEAT-002/`. Expected values come from the definitions: closed
forms, Python's `math` module, the `decimal` module for `erf`, and plain Python loops over
lists for `tril`, `cumsum`, `take_along_axis` and `argsort`. They are not taken from numpy
calls of the same name alone.

| ID | Criterion | Level | Test type |
|---|---|---|---|
| AC-01 | Names: the seven functions are in both `__all__` lists, each list has 119 unique names and the same set; each is callable as `B.<name>` on numpy and on torch, in `manual` and in `auto` mode; argument names and defaults are those of section 4 on both backends (`inspect.signature`). | MANDATORY | acceptance |
| AC-02 | `sin`, `cos`: against `math.sin` / `math.cos` on a grid of 2,001 points in [-20, 20] within `1e-15` absolute (float64) and `1e-6` (float32); float rule for float32, float64, int32, int64, bool and Python numbers; shapes kept, including 0-d and empty. | MANDATORY | acceptance |
| AC-03 | `erf`: against values computed with the `decimal` module (series and continued fraction, 40 digits) on a grid in [-6, 6] within `1e-15` absolute (float64) and `1e-6` (float32); the values of section 5; odd symmetry exact; `erf(±inf) == ±1`; monotone non-decreasing on a sorted grid; float rule and shapes as AC-02. | MANDATORY | acceptance |
| AC-04 | `tril`: equals a Python-loop reference for the shapes of section 8, `k` in {-5, -1, 0, 1, 2, 9}, each dtype (dtype and shape kept); the input is not modified; fewer than 2 dimensions raises `ValueError`. | MANDATORY | acceptance |
| AC-05 | `cumsum`: equals a Python-loop reference along every axis and for `axis = None`; dtype rule of section 4 for each dtype; empty input; negative axis; the input is not modified. | MANDATORY | acceptance |
| AC-06 | `take_along_axis`: equals a Python-loop reference for every case of section 8; result dtype is that of `x`; the error cases raise the stated types. | MANDATORY | acceptance |
| AC-07 | `argsort`: the result is int64, a permutation along the axis, sorts the values (non-decreasing, or non-increasing with `descending = True`), and among equal values the indices increase, in both directions; the values of section 5; every case of section 8. | MANDATORY | acceptance |
| AC-08 | Backends agree: for every case of AC-02 to AC-07, torch gives the same values (exactly for `tril`, `cumsum` of integers, `take_along_axis`, `argsort`; within `1e-12` float64 and `1e-5` float32 otherwise), the same shape and the same dtype name as numpy; torch results are tensors; lists and numpy arrays are accepted on torch. | MANDATORY | acceptance |
| AC-09 | Tape gradients (numpy, `auto` mode, float64): for each of the six differentiable functions, on the cases of section 8 that have float inputs, the gradient of `sum(f(x) * R)` (R fixed random) from `autodiff.gradient` agrees with central differences within `1e-6`, and equals the closed form of section 4 within `1e-12`. An input used twice in one expression gets the sum of both gradients. | MANDATORY | acceptance |
| AC-10 | Tape behaviour: results of the six functions on a traced input are `Variable`s; `argsort` of a traced input returns a plain int64 array and its result can be passed as `indices` to `take_along_axis` (top-k of a traced array is differentiable; checked against central differences); a traced `Variable` given as `indices` is used as its value; on plain arrays in `auto` mode the functions return plain arrays. | MANDATORY | acceptance |
| AC-11 | Torch autograd: with torch active, in both modes, the gradient of `sum(f(x) * R)` through `torch.autograd` for the six differentiable functions agrees with the numpy tape gradient within `1e-9`. | MANDATORY | acceptance |
| AC-12 | Composition: a causal log-softmax written by the test from backend functions only (`tril` mask, `where`, `max`, `exp`, `sum`, `log`, then `take_along_axis` with integer targets) gives, on both backends in `auto` mode, a loss equal to a Python-loop reference within `1e-10` and a gradient within `1e-6` of central differences. | MANDATORY | acceptance |
| AC-13 | Static and docs: `docs/source/backend.rst` names each of the seven functions; `rules.py` has entries for the six and `argsort` is in its information set; no file outside `ztlearn/backend/` imports scipy, numpy or torch beyond the present exceptions; importing `ztlearn` on the numpy backend does not import torch (subprocess); existing names keep their relative order in both `__all__` lists against a stored copy taken at `cf4503e`. | MANDATORY | acceptance |
| AC-14 | The changed locked tests (section 7): the REFAC-008 conformance table has at least one case per new function and its guard passes with nothing new in the exclusion list; the REFAC-010 and FEAT-001 list tests pass, and each still fails when one stored name is removed from, renamed in or moved within a copy of the current list (checked by the test on perturbed copies). | MANDATORY | acceptance |
| AC-15 | Suites (`slow`): `tests/unit` and `tests/regression` pass in the four configurations (numpy and torch, `manual` and `auto`); `tests/integration` and `tests/test_conv_pool.py` pass; `tests/acceptance/FEAT-001` passes in the default configuration (it runs REFAC-010 and, through it, the earlier suites). | MANDATORY | acceptance |
| V-01 | Speed limits of section 3, with the evidence files. | MANDATORY | orchestrator measurement |
| V-02 | Changes are confined to the files of section 6; no existing test file changed other than the three of section 7, and those changed only as section 7 says. | MANDATORY | verifier reading |

## 11. Testing strategy

- **Acceptance**: each function is checked against a reference the test computes itself
  (AC-02 to AC-07), against the other backend (AC-08), and its gradient against central
  differences, the closed form and `torch.autograd` (AC-09 to AC-11). AC-12 checks the
  functions together in the way the later tasks will use them.
- **Unit** (implementer): one file per function group; rules in `rules.py`.
- **Integration** (implementer): torch-specific behaviour.
- **Regression**: all earlier suites (AC-15).
- **Not tested automatically**: V-01, V-02.
- No criterion is `formal` or `eval`.

## 12. Security and privacy

N/A: pure array functions; no I/O, no file format, no deserialisation.

## 13. Risk assessment *(high risk only)*

Not high risk.

## 14. Rollback / recovery plan *(high risk only)*

Not high risk. One commit on its own branch.

## 15. Assumptions and open questions

- Assumption: step 2 of the plan is split. This task holds the backend functions; FEAT-003
  will add GELU, SiLU, last-axis `LayerNormalization` and `RMSNorm`. Reason: the two halves
  trip different locked guards, and FEAT-003 depends on `erf` from this task.
- Assumption: the set is these seven functions (section 1), chosen from what steps 3 to 6 of
  the plan need. A function found missing later needs the same three test changes again.
- Assumption: `softmax` and `log_softmax` stay library code, not backend functions.
- Assumption: `argsort` plus `take_along_axis` replaces a `topk` function; sorting all
  elements to take the first k is acceptable at this library's sizes.
- Assumption: `tril` rejects 1-D input instead of following numpy (section 4).
- Assumption: descending `argsort` keeps the lower index first among ties (section 4); numpy
  has no descending argument, so there is no numpy behaviour to follow.
- Assumption: the REFAC-010 and FEAT-001 list tests are relaxed from "equal" to "equal after
  removing new names" (section 7), which keeps what they protect (no name removed, renamed
  or reordered) and drops only the ban on additions.
- Human decision of 2026-12-13 ("yes"): the function set, `erf` being allowed to use
  `scipy.special` under `ztlearn/backend/`, `tril` rejecting 1-D input, the tie rule of
  descending `argsort`, and the relaxation of the REFAC-010 and FEAT-001 list tests
  (section 7) are accepted as written. The assumptions above that cover them are decisions.
- Interpretations made by the acceptance tests (recorded before Gate A):
  - Float rule for bool input of `sin`, `cos`, `erf`: float64 on both backends, as section 4
    says. This differs from the existing `exp` and `tanh` on the numpy backend, which give
    float16 for a bool array (numpy's own rule) and are not changed by this task; the new
    functions must convert bool themselves.
  - `erf` near zero (±1e-300; float32 ±1e-30): within `1e-12` relative (`1e-6` float32) of
    `2x/sqrt(pi)`, because an absolute tolerance would accept 0. Exactly ±1.0 for `|x| >= 6`.
  - 0-d results on numpy may be a numpy scalar or a 0-d array; on torch they are tensors.
  - `cumsum`: int8, int16, int32 and bool give int64; unsigned integers are not tested.
  - An axis out of range is an `IndexError` on both backends, for `cumsum`,
    `take_along_axis` and `argsort`.
  - `tril`: `ValueError` for 0-d, 1-D and empty 1-D input, also when given as lists.
  - `take_along_axis`: `ValueError` when `indices` has another number of dimensions (0-d
    included); `IndexError` for an index outside `[-n, n - 1]`; leaving out `axis` is a
    `TypeError`.
  - AC-08 float tolerance is `tol * max(scale of the values, 1)`, as in REFAC-008.
  - AC-09 includes 0-d and empty inputs for the elementwise functions.
  - AC-12: the mask is `tril` of a bool `ones((T, T))`, masked scores are `-1e9`, N = 2,
    T = 4; the gradient at masked positions must be exactly zero.
  - AC-13 "present exceptions": the five files under `ztlearn/datasets/` that import numpy at
    `cf4503e` (no other file outside the backend does). The docs check is a whole-word
    mention of each name.
  - AC-14 runs the real REFAC-010 and FEAT-001 test functions on a stand-in module with a
    perturbed `__all__`, and checks through sha256 digests stored at `cf4503e`
    (`refac008_cases_cf4503e.json`) that no existing REFAC-008 case changed. The REFAC-008
    table gains 315 cases; Python-number inputs, error cases and int32 cannot be held by
    that table and are covered in this task's own tests.
  - AC-15: the FEAT-001 suite stands for the chain of earlier suites.
  - Not specified and not tested: float or bool `indices`; `cumsum` and `argsort` of a 0-d
    input; `argsort` with NaN; a non-integer `k`.
- Constraints found by the search of section 7 (no test change needed; the implementation
  must respect them):
  - The new names must not be listed directly under the `# in-place-or-return` comment of
    `numpy_backend.__all__`: locked tests read every name up to the next blank line there as
    an in-place function.
  - No file under `ztlearn/backend/` may contain the text `add.at` (locked REFAC-004 scan),
    so the scatter of `take_along_axis`'s gradient cannot use `np.add.at`.
  - `rules.py` is under a locked AST scan: only `B.<function>` calls, no array method calls
    such as `.sum` or `.reshape`, no `.T`, no `out=`, no in-place indexing.
  - On torch the functions must be plain module-level functions in both modes; in `manual`
    mode on numpy `B.<name>` is the backend's own function object.
  - `docs/source/backend.rst` must name every function of `__all__` (locked REFAC-004 check).
- Proof assumption: none.

## 16. Approvals

| Gate | By | Date | Notes |
|---|---|---|---|
| A: spec + acceptance tests locked | | | via `scripts/lock-acceptance.sh FEAT-002`; includes section 7 (re-locks of REFAC-008, REFAC-010 and FEAT-001) |
| B: human acceptance (if required) | | | Not required (medium risk) |

## 17. Traceability (filled during delivery)

| Req | AC | Implementation files | Tests | Evidence log | Verdict |
|---|---|---|---|---|---|
| FR-01 | AC-01 to AC-07 | | | | |
| FR-02 | AC-08 | | | | |
| FR-03 | AC-09 to AC-12 | | | | |
| FR-04 | AC-13 | | | | |
| FR-05 | AC-13 to AC-15 | | | | |
