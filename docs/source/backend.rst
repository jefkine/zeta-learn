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
    B.zeros((2, 3))      # zeros of floatx(), float32 unless set_floatx changed it

At import the name is read from the environment variable ``ZTLEARN_BACKEND``; unset or empty
means ``'numpy'``. The name is case-sensitive. ``set_backend(name)`` and an unknown value of
the environment variable raise ``ValueError`` listing the available names; the environment
error is raised when ``ztlearn.backend`` is imported. After ``set_backend`` the attributes of
the package (``B.zeros``) resolve to the newly active backend. Call ``set_backend`` before any
model is built. A name that is not part of the backend raises ``AttributeError``.

``ztlearn.backend.numpy_backend`` is the reference implementation: plain functions over numpy
arrays, with no array wrapper class and no automatic differentiation. Its ``__all__`` lists
every function below. The backend has no function that calls numpy by a name given by the caller.

The torch backend
-----------------

``torch`` is an optional backend: ``pip install ztlearn[torch]`` (or any installation of
PyTorch) adds it, and ``ztlearn`` itself needs only numpy. It runs on the CPU only. Select it
before anything else is built, with the environment variable or in code:

.. code-block:: python

    # ZTLEARN_BACKEND=torch python digits_cnn.py
    from ztlearn import backend as B
    B.set_backend('torch')

``ztlearn.backend.torch_backend`` offers the same function names as the numpy backend. Only
files under ``ztlearn/backend/`` import ``torch``. Arrays are torch tensors: ``Sequential.predict``
and the other array-returning calls return tensors, while loss and accuracy are Python floats.
``B.to_numpy(x)`` converts a tensor (or a numpy array) to a numpy array; use it before calling
numpy, scikit-learn or matplotlib on a model result. Numpy arrays given as input data are
accepted. String arrays (for example the optimizer name in a weight file) stay numpy arrays.

With ``ZTLEARN_DIFF=auto`` the gradients of a training batch come from ``torch.autograd``,
through the backend's ``auto_engine`` (``TorchEngine``): the trainable parameters become leaf
tensors, the forward pass and the loss run, ``torch.autograd.grad`` returns the gradients and
the parameter values are restored. With ``manual`` (the default) the layers' own backward
passes are used, as on numpy. ``predict``, ``test_on_batch`` and ``evaluate`` build no graph.
Max pooling uses the same first-maximum routing of the gradient in both modes. The numpy
reverse-mode tape (``ztlearn.autodiff.record`` and ``gradient``) is not used on this backend and
raises ``RuntimeError``.

``benchmarks/cnn_batch.py --backend torch`` times a training batch on this backend and writes
``backend`` in its JSON.

Threads and speed
-----------------

Both array libraries run large matrix products and elementwise operations on several threads,
and the number of threads changes the speed of a training batch. More threads are not always
faster: on a 16-thread machine, 4 to 6 threads were faster and steadier than the default for
the benchmarks below. Set the count before Python starts, with ``OMP_NUM_THREADS`` (and
``OPENBLAS_NUM_THREADS`` for numpy's BLAS):

.. code-block:: text

    OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 python benchmarks/cnn_batch.py
    OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 python benchmarks/rnn_batch.py --layer lstm

``benchmarks/cnn_batch.py`` times a training batch of the digits CNN. ``benchmarks/rnn_batch.py``
times one training batch of ``RNN``, ``GRU`` or ``LSTM`` followed by ``Flatten`` and a
``Dense(10)`` softmax layer (options ``--layer``, ``--truncate``, ``--steps``, ``--inputs``,
``--units``, ``--batch-size``, ``--repeats``, ``--warmup``, ``--floatx``, ``--diff``,
``--backend`` and ``--json``). Compare timings only when the thread count is the same.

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

``sin``, ``cos`` and ``erf`` (the error function, ``2 / sqrt(pi)`` times the integral of ``exp(-t^2)`` from 0 to ``x``) keep a float dtype; an integer or bool array gives float64 and a Python number gives a Python ``float``.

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
    sin(x)
    cos(x)
    erf(x)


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

``tril(x, k=0)`` sets the elements above the ``k``-th diagonal of the last two axes to zero; ``x`` needs at least 2 dimensions (``ValueError`` otherwise). ``cumsum(x, axis=None)`` is the running sum along ``axis`` (over the flattened array when ``axis`` is ``None``); bool and narrow integers give int64. ``take_along_axis(x, indices, axis)`` picks values of ``x`` along ``axis`` with an integer array ``indices`` of the same number of dimensions (other axes broadcast, negative indices count from the end); an index out of range raises ``IndexError``, ``indices`` of another number of dimensions ``ValueError``. ``argsort(x, axis=-1, descending=False)`` returns int64 indices that sort ``x``; the sort is stable in both directions, so among equal elements the lower index comes first. On the numpy tape ``sin``, ``cos``, ``erf``, ``tril``, ``cumsum`` and ``take_along_axis`` are differentiable with respect to ``x``, and ``argsort`` is an information function.

``index_update(x, indices, values)`` returns a copy of ``x`` with ``x[indices] = values``; it replaces writes of the form ``x[indices] = values``. ``index_add(x, indices, values)`` returns a copy of ``x`` in which ``values`` are added at ``x[indices]``; an index that is repeated accumulates, which ``x[indices] += values`` does not do.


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
    index_add(x, indices, values)
    tril(x, k=0)
    cumsum(x, axis=None)
    take_along_axis(x, indices, axis)
    argsort(x, axis=-1, descending=False)


Random
~~~~~~

The backend owns one random generator, seeded from the operating system in a fresh process. ``seed(n)`` reseeds it with an int ``n >= 0`` (``None`` reseeds from the operating system); it is the only way to seed the library. ``bool``, ``float``, ``str`` and other non-int arguments raise ``TypeError``, a negative int raises ``ValueError``, and a rejected seed changes nothing. After ``seed(n)`` the same calls in the same order give the same values, in the same process and in another. ``normal``, ``uniform``, ``dropout_mask``, ``permutation`` and ``randint`` draw from this generator, and no library code uses numpy's global generator, so ``np.random.seed`` has no effect on the library. ``normal``, ``uniform`` and ``dropout_mask`` return ``floatx()`` when ``dtype`` is ``None``; the float32 dropout mask is drawn in float32. ``random_state(seed)`` returns an object with ``choice(n, size)`` and ``permutation(n)``; with a seed it uses its own legacy numpy generator (``numpy.random.RandomState(seed)``), with ``None`` it draws from the backend generator.


.. code-block:: text

    normal(loc=0.0, scale=1.0, size=None, dtype=None)
    uniform(low=0.0, high=1.0, size=None, dtype=None)
    dropout_mask(shape, keep_prob, dtype=None)
    seed(n=None)
    permutation(n)
    randint(low, high=None, size=None)
    random_state(seed=None)


In-place-or-return
~~~~~~~~~~~~~~~~~~

On the numpy backend these write into their first argument and return it. Callers rebind the result (``p.value = B.isub(p.value, delta)``) and never rely on the argument having changed. ``iadd``, ``isub``, ``imul`` and ``idiv`` combine ``x`` with ``y`` into ``x``. ``iaddscaled(x, y, alpha, scratch)`` writes ``x + alpha * y`` into ``x`` and forms ``alpha * y`` in ``scratch``, an array shaped like ``y``. The ``*_into`` functions take the destination ``out`` first and write the result of the operation on the following arguments into it: ``add_into``, ``subtract_into``, ``multiply_into``, ``divide_into``, ``square_into``, ``sqrt_into``, ``abs_into`` and ``maximum_into``. Together they let an optimizer step run without allocating an array the size of a parameter.


.. code-block:: text

    iadd(x, y)
    isub(x, y)
    imul(x, y)
    idiv(x, y)
    iaddscaled(x, y, alpha, scratch)
    add_into(out, x, y)
    subtract_into(out, x, y)
    multiply_into(out, x, y)
    divide_into(out, x, y)
    square_into(out, x)
    sqrt_into(out, x)
    abs_into(out, x)
    maximum_into(out, x, y)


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

``floatx()`` is ``'float32'`` in a fresh process; ``set_floatx`` accepts ``'float32'`` and ``'float64'`` and raises ``ValueError`` otherwise. Call ``set_floatx`` before building a model: parameters and initializers are created in ``floatx()``, and the trainer converts every batch to it. Mixing float types is not supported. ``sqrt``, ``exp``, ``log``, ``square``, ``abs``, ``tanh`` and ``sign`` return a Python ``float`` when given a Python ``int`` or ``float``, and keep the dtype of an array. ``shape`` returns a tuple of Python ints and ``dtype`` the dtype name. ``array_str`` formats an array with a float format string. ``detach(x)`` returns ``x`` as a plain backend array; given a traced value in ``auto`` mode it returns the plain value, so state that must not carry history (the running statistics of batch normalisation) is kept through it.


.. code-block:: text

    to_numpy(x)
    detach(x)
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


Files
~~~~~

``save_arrays`` writes a dict of numeric and string arrays to one uncompressed ``.npz`` archive at exactly
the given path. ``load_arrays`` reads such an archive back; it never unpickles, and raises ``ValueError``
for an object array or a file that is not an archive, and ``FileNotFoundError`` for a missing file.

.. code-block:: text

    save_arrays(path, arrays)
    load_arrays(path)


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


Saving and loading
------------------

``Sequential.save_weights(path, optimizer=False)`` writes every parameter value and every layer buffer
(state that ``forward`` needs outside its parameters, such as the running statistics of
``BatchNormalization``, read with ``layer.buffers()`` and set with ``layer.load_buffers``) to one ``.npz``
file and returns the path written (``.npz`` is appended when missing). ``load_weights(path, optimizer=False)``
reads it into a model of the same architecture; names and shapes are checked first and ``ValueError`` is
raised, leaving the model unchanged, on any mismatch. Values are converted to the dtype of the model's
parameters. With ``optimizer=True`` the optimizer's state is saved and restored too (``Optimizer.state_dict()``
and ``Optimizer.load_state_dict(state)``), so that training continues exactly where it stopped. The model
must be compiled for that. The architecture, loss and hyperparameters are not saved. Files hold plain
arrays and are read with ``allow_pickle=False``.

.. code-block:: python

    path = model.save_weights('run1', optimizer = True)    # 'run1.npz'
    other.load_weights(path, optimizer = True)
