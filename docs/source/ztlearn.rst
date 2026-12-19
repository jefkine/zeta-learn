ztlearn package
===============

Subpackages
-----------

.. toctree::

    ztlearn.datasets
    ztlearn.dl
    ztlearn.ml
    ztlearn.toolkit
    ztlearn.utils

Submodules
----------

ztlearn.activations module
--------------------------

.. automodule:: ztlearn.activations
    :noindex:
    :members:
    :undoc-members:
    :show-inheritance:

ztlearn.decayers module
-----------------------

.. automodule:: ztlearn.decayers
    :noindex:
    :members:
    :undoc-members:
    :show-inheritance:

ztlearn.initializers module
---------------------------

.. automodule:: ztlearn.initializers
    :noindex:
    :members:
    :undoc-members:
    :show-inheritance:

ztlearn.objectives module
-------------------------

The objective ``sparse_categorical_crossentropy`` (short name ``scce``, class
``SparseCategoricalCrossEntropy``) takes logits and integer labels: logits of shape ``(N, C)`` or
``(N, T, C)`` and labels of shape ``(N,)`` or ``(N, T)``. The model must not end in a softmax. The
loss is the mean over the batch of the sum over the other axes. ``Trainer`` passes the labels as
int64 arrays; every other objective still gets float labels.

The objective ``masked_sparse_categorical_crossentropy`` (short name ``masked_scce``, class
``MaskedSparseCategoricalCrossEntropy``) is the same, except that a label of ``-1`` (``ignore_label``) marks a
padded position: it gives no loss, exactly zero gradient and is not counted in the accuracy. The loss is
``-1/N`` times the sum of ``log p[y]`` over the positions whose label is not ``-1``; with no ``-1`` it equals
``scce``, and when every label is ``-1`` the loss is 0.0. A label below ``-1`` or at or above ``C`` raises ``IndexError``.

.. automodule:: ztlearn.objectives
    :noindex:
    :members:
    :undoc-members:
    :show-inheritance:

ztlearn.optimizers module
-------------------------

.. automodule:: ztlearn.optimizers
    :noindex:
    :members:
    :undoc-members:
    :show-inheritance:

ztlearn.parameter module
------------------------

.. automodule:: ztlearn.parameter
    :noindex:
    :members:
    :undoc-members:
    :show-inheritance:

ztlearn.regularizers module
---------------------------

.. automodule:: ztlearn.regularizers
    :noindex:
    :members:
    :undoc-members:
    :show-inheritance:


Module contents
---------------

.. automodule:: ztlearn
    :members:
    :undoc-members:
    :show-inheritance:
