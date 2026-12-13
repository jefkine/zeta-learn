Differentiation
===============

Gradients in ``ztlearn`` come from one of two places. The choice is the differentiation mode,
a setting next to the backend.

``manual``
    The default. Each layer's hand-written ``backward`` and each objective's ``backward``
    compute the gradients. Nothing about this mode has changed.

``auto``
    ``Sequential.train_on_batch`` runs the existing forward code under a record, a reverse-mode
    tape written by ``ztlearn`` against the backend, and gets every trainable parameter's
    gradient from the tape. No layer ``backward``, activation derivative or objective
    ``backward`` is called.

Selection
---------

.. code-block:: python

    from ztlearn import backend as B

    B.get_differentiation()           # 'manual' in a fresh process
    B.set_differentiation('auto')     # 'manual' or 'auto'; anything else raises ValueError

The environment variable ``ZTLEARN_DIFF`` is read when ``ztlearn`` is imported; unset or empty
means ``manual`` and an unknown value makes ``import ztlearn`` raise ``ValueError`` naming
``manual`` and ``auto``. A model uses the mode that is active when ``train_on_batch`` is
called. Choose the mode before building a model. In ``manual`` mode the attributes of
``ztlearn.backend`` are the backend module's own functions, with no wrapper. Layers,
activations and objectives never ask for the mode.

Engines: ``ztlearn.differentiation``
------------------------------------

``Sequential.train_on_batch`` does not compute gradients itself. It asks ``get_engine()`` for the
engine of the active mode, calls ``engine.gradients(model, objective, batch_data, batch_label)``,
takes the optimizer step, clears the gradients and calls ``engine.release(model)`` once, also
when an earlier step raised.

``gradients``
    Runs the forward pass once with ``training = True``, sets the ``grad`` of every trainable
    parameter to a plain array of the parameter's shape and dtype, and returns ``(loss, acc)`` as
    floats. It changes no parameter value and does not call the optimizer.

``release``
    Drops whatever the engine left in the model. It is safe to call twice and without a
    preceding ``gradients``.

``ManualEngine``
    Drives the layers' hand-written ``backward`` methods. It works in either mode setting.

``TapeEngine``
    Records the forward pass on the ``ztlearn.autodiff`` tape. It raises ``RuntimeError`` in
    ``manual`` mode. Its ``release`` replaces the ``Variable`` objects that layers kept as backward
    caches by plain arrays.

``get_engine()``
    Reads the mode at each call. In ``manual`` mode it returns a ``ManualEngine``. In ``auto`` mode
    it returns ``auto_engine()`` when the active backend module defines a function ``auto_engine``,
    and a ``TapeEngine`` otherwise. ``auto_engine`` is not in a backend's ``__all__`` and is not
    reachable as ``B.auto_engine``; the numpy backend defines none.

A layer without ``backward``
----------------------------

A layer that implements only ``build``, ``forward`` and ``parameters`` trains in ``auto`` mode.
In ``manual`` mode ``train_on_batch`` raises ``NotImplementedError`` from the base
``Layer.backward``, naming the class and mentioning ``auto``.

``RNN`` and ``bptt_truncate``
-----------------------------

``RNN`` truncates backpropagation through time only in its hand-written ``backward``: in ``manual``
mode the gradient of the output at step ``t`` flows back through at most ``bptt_truncate`` earlier
steps. In ``auto`` mode no ``backward`` is called and the forward code has no cut, so the gradient is
the full, untruncated one, on the numpy tape and on torch autograd alike; ``bptt_truncate`` has no
effect there.

The two modes agree to rounding when ``time_steps - 1 <= bptt_truncate`` and differ otherwise. To get
the full gradient in ``manual`` mode, set ``bptt_truncate >= time_steps - 1``. ``GRU`` and ``LSTM``
have no truncation, so this does not apply to them.

The tape: ``ztlearn.autodiff``
------------------------------

``ztlearn.autodiff`` exports ``Variable``, ``record``, ``backward`` and ``gradient``. It imports
no numpy and is written against ``ztlearn.backend``.

.. code-block:: python

    from ztlearn import backend as B
    from ztlearn import autodiff

    B.set_differentiation('auto')

    x = autodiff.Variable(array)            # .value, .grad (None), .shape, .ndim
    with autodiff.record():
        y = B.sum(B.tanh(x) * 2.0)          # a Variable
    autodiff.backward(y, [x])               # x.grad: a plain array shaped like x.value

    autodiff.gradient(lambda a, b: B.sum(B.tanh(a @ b)))(a, b)   # (grad_a, grad_b)

``Variable``
    Wraps a backend array. Supports ``+ - * / @ **``, unary minus, the reflected forms with
    plain arrays and numbers, and read indexing (ints, slices, ``None``, ``...``, integer
    arrays and tuples of these). Comparisons give plain boolean arrays; ``float``, ``int`` and
    ``bool`` raise ``TypeError``. An operation records only inside ``record()``; outside it the
    result is a ``Variable`` with no history.

``record(parameters = None)``
    A context manager. It raises ``RuntimeError`` in ``manual`` mode and when a record is
    already open. Given a list of ``Parameter`` objects, the trainable ones are traced inside
    the block: the forward code reads ``p.value`` as usual and gets a traced value. After the
    block, normal or not, ``p.value`` is the same plain array object as before.

``backward(output, targets)``
    ``output`` must be a ``Variable`` from the most recent record with exactly one element
    (``ValueError`` otherwise). For each ``Variable`` target and each trainable ``Parameter``
    target ``.grad`` is set to a plain array with the shape and dtype of the value: the
    gradient, or zeros when ``output`` does not depend on it. A frozen ``Parameter`` is left
    as it was. A second ``backward`` on one record raises ``RuntimeError``; backward releases
    the record.

``gradient(fn)``
    Returns a function of plain arrays that returns the gradient of the one-element result of
    ``fn`` with respect to each argument (an array for one argument, a tuple for several).

Rules
-----

Every vector-Jacobian product is one entry in the table ``RULES`` in
``ztlearn/autodiff/rules.py``, keyed by the backend function name. A rule returns the result
and a function from the output gradient to the gradients of the differentiated arguments;
broadcasting is undone by summing back to the argument's shape.

======================  =====================================================================
Group                   Functions with a rule
======================  =====================================================================
Arithmetic              ``add subtract multiply divide power reciprocal square sqrt abs``
Exponential, smooth     ``exp expm1 log logaddexp tanh``
Selection               ``maximum minimum clip where max min``
Reductions              ``sum mean var std``
Linear algebra          ``matmul tensordot transpose``
Shape                   ``reshape concatenate stack repeat pad expand_dims squeeze``
Indexing                ``index_update index_add`` (read indexing through ``Variable``)
Conversion              ``astype`` (to a float type) ``copy asarray``
Network primitives      ``conv2d_forward max_pool2d_forward avg_pool2d_forward``
                        ``embedding_lookup``
======================  =====================================================================

The network primitives are differentiated as single operations through their backward
primitives. Information functions (``shape``, ``dtype``, ``ndim``, ``size``, ``argmax``,
``argmin``, ``any``, ``all``, ``count_nonzero``, ``nonzero``, ``sign``, ``zeros_like``,
``ones_like``, ``to_numpy``, ``tolist``, ``detach``) return plain results when given a
``Variable``. Any other backend function given a ``Variable`` raises ``NotImplementedError``
naming the function, and the in-place functions raise ``TypeError``. At ties and kinks
(``max``, ``min``, ``maximum``, ``minimum``, ``abs``, ``clip``) a valid subgradient is used;
max pooling keeps the first-maximum rule of its backward primitive.

Limits
------

- ``pad`` has a rule only for ``mode = 'constant'``; ``astype`` only to float types.
- ``index_update`` with repeated indices: the gradient is not exact (the last write wins).
- Forward code must not write into a ``Variable`` in place; use ``B.index_update``.
- Integer inputs (``Embedding``) are not differentiated.
- Reported losses of recurrent models with ``categorical_crossentropy`` now sum over time and
  classes and average over the batch, which is what its gradient already assumed. Other
  objectives with 3D inputs still have a forward value that disagrees with their derivative.
- ``auto`` mode is slower than ``manual``; no speed is promised. ``ztlearn.ml`` estimators use
  their hand-written gradients in both modes.
- Higher-order derivatives and forward mode are not provided.
- ``predict``, ``test_on_batch`` and ``evaluate`` record nothing in either mode.
