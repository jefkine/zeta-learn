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
