Optimization Functions
======================

.. automodule:: ztlearn.optimizers
  :noindex:

The optimization functions helps us to minimize (or maximize) an Objective function
by improving the quality of the weights and bias.

Featured Optimizers
-------------------

.. autosummary::
    SGD
    SGDMomentum
    NesterovAcceleratedGradient
    RMSprop
    Adam
    Adamax
    AdaGrad
    Adadelta


Optimization Descriptions
-------------------------

.. automodule:: ztlearn.optimizers
  :members:
  :undoc-members:
  :show-inheritance:


The Optimizer.step contract
---------------------------

An optimizer is applied with ``optimizer.step(parameters, epoch_num)``. ``parameters`` is a list of
``Parameter`` objects (``model.parameters()`` for a ``Sequential`` model). Every parameter that is
trainable and has a ``grad`` is updated; the others are skipped and keep their state. The optimizer
keeps its state (moments, velocities, caches) and a step count for each ``Parameter.name``, so parameter
names must be unique within one call. The ``backward`` method of a layer only sets ``p.grad``; the
objective's ``backward`` is the gradient of the mean loss, so no optimizer divides by a batch size.
``OptimizationFunction.resolve(spec)`` turns an optimizer instance, a registry name or a
``register_opt`` dictionary into an ``Optimizer``.
