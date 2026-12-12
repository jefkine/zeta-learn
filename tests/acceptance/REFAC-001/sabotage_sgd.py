"""Sabotage plugin for AC-12: SGD.update applies twice the learning rate."""
from ztlearn.optimizers import SGD

_original = SGD.update


def _patched(self, weights, grads, *args, **kwargs):
    return _original(self, weights, grads * 2.0, *args, **kwargs)


SGD.update = _patched
