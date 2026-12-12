Backend
=======

All array maths in ``ztlearn`` goes through one module, ``ztlearn.backend``. Library code
imports it as ``from ztlearn import backend as B`` and calls ``B.<function>`` at call time;
it never binds a backend function at import and never imports numpy. This is the reference
page for the functions the backend offers and the rules the rest of the library follows.

Selection
---------

.. code-block:: python

    from ztlearn import backend as B

    B.get_backend()      # 'numpy'
    B.set_backend('numpy')
    B.zeros((2, 3))      # float64 zeros

At import the name is read from the environment variable ``ZTLEARN_BACKEND``; unset or empty
means ``'numpy'``. The name is case-sensitive. ``set_backend(name)`` and an unknown value of
the environment variable raise ``ValueError`` listing the available names; the environment
error is raised when ``ztlearn.backend`` is imported. After ``set_backend`` the attributes of
the package (``B.zeros``) resolve to the newly active backend. Call ``set_backend`` before any
model is built. A name that is not part of the backend raises ``AttributeError``.

``ztlearn.backend.numpy_backend`` is the reference implementation: plain functions over numpy
arrays, with no array wrapper class and no automatic differentiation. Its ``__all__`` lists
every function below. The backend has no function that calls numpy by a name given by the caller.

Function groups
---------------


Creation
~~~~~~~~

``zeros``, ``ones``, ``empty``, ``full`` and ``eye`` return ``floatx()`` when ``dtype`` is ``None``. ``zeros_like``, ``ones_like`` and ``asarray`` keep the dtype of their argument. ``arange`` with integer arguments returns an integer array.


.. code-block:: text

    zeros(shape, dtype=None)
    ones(shape, dtype=None)
    zeros_like(x, dtype=None)
    ones_like(x, dtype=None)
    empty(shape, dtype=None)
    full(shape, fill_value, dtype=None)
    eye(n_rows, n_cols=None, dtype=None)
    arange(start, stop=None, step=1, dtype=None)
    asarray(obj, dtype=None)
    tile(x, reps)
    meshgrid(*arrays, indexing='xy')
    diag(x, k=0)


Elementwise
~~~~~~~~~~~


.. code-block:: text

    add(x1, x2)
    subtract(x1, x2)
    multiply(x1, x2)
    divide(x1, x2)
    exp(x)
    log(x)
    sqrt(x)
    square(x)
    abs(x)
    maximum(x1, x2)
    minimum(x1, x2)
    clip(x, min=None, max=None)
    where(condition, x1, x2)
    tanh(x)
    sign(x)
    power(x1, x2)
    reciprocal(x)
    expm1(x)
    logaddexp(x1, x2)
    round(x, decimals=0)


Reductions
~~~~~~~~~~


.. code-block:: text

    sum(x, axis=None, keepdims=False)
    mean(x, axis=None, keepdims=False)
    var(x, axis=None, keepdims=False)
    std(x, axis=None, keepdims=False)
    max(x, axis=None, keepdims=False)
    min(x, axis=None, keepdims=False)
    prod(x, axis=None, keepdims=False)
    ptp(x, axis=None, keepdims=False)
    argmax(x, axis=None, keepdims=False)
    argmin(x, axis=None, keepdims=False)
    any(x, axis=None, keepdims=False)
    all(x, axis=None, keepdims=False)
    count_nonzero(x, axis=None, keepdims=False)


Linear algebra
~~~~~~~~~~~~~~

``linalg_norm``, ``linalg_svd``, ``linalg_inv`` and ``linalg_pinv`` are the numpy.linalg functions of the same name.


.. code-block:: text

    matmul(x1, x2)
    transpose(x, axes=None)
    tensordot(x1, x2, axes=2)
    linalg_norm(x, ord=None, axis=None, keepdims=False)
    linalg_svd(x, full_matrices=True)
    linalg_inv(x)
    linalg_pinv(x)


Shape and indexing
~~~~~~~~~~~~~~~~~~

``index_update(x, indices, values)`` returns a copy of ``x`` with ``x[indices] = values``; it replaces writes of the form ``x[indices] = values``.


.. code-block:: text

    reshape(x, shape)
    concatenate(arrays, axis=0)
    stack(arrays, axis=0)
    column_stack(arrays)
    repeat(x, repeats, axis=None)
    pad(x, pad_width, mode='constant', constant_values=0)
    expand_dims(x, axis)
    squeeze(x, axis=None)
    roll(x, shift, axis=None)
    delete(x, indices, axis=None)
    take(x, indices, axis=None)
    nonzero(x)
    index_update(x, indices, values)


Random
~~~~~~

In this phase every draw is made from numpy's global generator, so ``np.random.seed`` still makes runs repeatable. ``random_state(seed)`` returns an object with ``choice(n, size)`` and ``permutation(n)``; with a seed it uses its own generator and leaves the global one alone. There is no ``seed`` function yet.


.. code-block:: text

    normal(loc=0.0, scale=1.0, size=None, dtype=None)
    uniform(low=0.0, high=1.0, size=None, dtype=None)
    dropout_mask(shape, keep_prob, dtype=None)
    permutation(n)
    randint(low, high=None, size=None)
    random_state(seed=None)


In-place-or-return
~~~~~~~~~~~~~~~~~~

On the numpy backend these write into ``x`` and return it. Callers rebind the result (``p.value = B.isub(p.value, delta)``) and never rely on ``x`` having changed.


.. code-block:: text

    iadd(x, y)
    isub(x, y)
    imul(x, y)


Network primitives
~~~~~~~~~~~~~~~~~~

Image layout is ``(N, C, H, W)``; ``strides`` and ``pool_size`` are ``(height, width)`` pairs; ``padding`` is ``'valid'`` or ``'same'``. A forward function returns ``(output, cache)``; the cache is opaque and is passed to the matching backward function, which does not modify it. Max pooling sends the gradient of a window to its first maximum in row then column order. Results are C-contiguous.


.. code-block:: text

    conv2d_forward(x, weights, bias, strides, padding)
    conv2d_backward(grad, cache)
    max_pool2d_forward(x, pool_size, strides, padding)
    max_pool2d_backward(grad, cache)
    avg_pool2d_forward(x, pool_size, strides, padding)
    avg_pool2d_backward(grad, cache)
    embedding_lookup(weights, indices)
    embedding_backward(grad, indices, num_embeddings)
    im2col(x, field_height, field_width, padding=((0, 0), (0, 0)), strides=(1, 1))
    col2im(cols, x_shape, field_height, field_width, padding=((0, 0), (0, 0)), strides=(1, 1))
    get_pad(padding, input_height, input_width, stride_height, stride_width, kernel_height, kernel_width)
    get_window_dims(input_height, input_width, field_height, field_width, padding, strides)


Conversion and information
~~~~~~~~~~~~~~~~~~~~~~~~~~

``floatx()`` is ``'float64'`` unless ``set_floatx`` changes it; ``set_floatx`` accepts ``'float32'`` and ``'float64'`` and raises ``ValueError`` otherwise. ``shape`` returns a tuple of Python ints and ``dtype`` the dtype name. ``array_str`` formats an array with a float format string.


.. code-block:: text

    to_numpy(x)
    tolist(x)
    array_str(x, float_format='{0:.4f}')
    astype(x, dtype)
    copy(x)
    floatx()
    set_floatx(name)
    shape(x)
    dtype(x)
    ndim(x)
    size(x)


Dtype preservation
------------------

A function whose array inputs are all float32 returns float32; a Python ``float`` or ``int``
argument never upcasts a float32 array.

Rules for code outside the backend
----------------------------------

1. No ``import numpy`` and no ``from numpy ...``, except in ``ztlearn/datasets`` and
   ``ztlearn/utils/plot_utils.py``.
2. No in-place write to an array: no ``x[idx] = ...``, no ``x[idx] += ...``, no ``+=``, ``-=``,
   ``*=``, ``/=`` on an array, no ``out =`` argument.
3. Where an in-place update matters for speed, call ``iadd``, ``isub`` or ``imul`` and rebind
   the result. Use ``index_update`` for item assignment and ``stack`` to build an array from
   per-step pieces.
4. Allowed on arrays without ``B``: the Python operators ``+ - * / ** @``, unary minus,
   comparisons, basic indexing and slicing for reading, and the attribute ``.shape``. Array
   methods and other attributes (``.sum()``, ``.reshape()``, ``.T``, ``.astype()``, ``.copy()``,
   ``.dtype``) are not used; the ``B`` function is.
5. Hyperparameters are Python floats, never numpy scalars.
