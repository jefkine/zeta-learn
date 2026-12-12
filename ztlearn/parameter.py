# -*- coding: utf-8 -*-


class Parameter:

    """
    **Parameter**

    A named array that a layer or an estimator trains. The optimizer reads ``grad``
    and writes ``value``; the layer's backward pass writes ``grad`` and never ``value``.

    Args:
        value     (numpy.array): the current value of the parameter
        name      (str)        : the unique name of the parameter, e.g. 'dense_2/weights'
        trainable (bool)       : whether the optimizer updates this parameter
    """

    def __init__(self, value, name, trainable = True):
        self.value     = value
        self.grad      = None
        self.name      = name
        self.trainable = trainable

    def __repr__(self):
        return 'Parameter(name = {!r}, shape = {}, trainable = {})'.format(
                          self.name, getattr(self.value, 'shape', None), self.trainable)
