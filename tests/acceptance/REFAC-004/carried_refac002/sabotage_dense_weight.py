"""Sabotage plugin (AC-27): Dense weights.grad is 1% too large."""
from ztlearn.dl.layers.core import Dense

_original = Dense.backward


def _patched(self, *args, **kwargs):
    result = _original(self, *args, **kwargs)
    if self.weights.grad is not None:
        self.weights.grad = self.weights.grad * 1.01
    return result


Dense.backward = _patched
