"""Sabotage plugin (AC-27): SGD.step uses twice the learning rate."""
from ztlearn.optimizers import SGD

_original = SGD.step


def _patched(self, *args, **kwargs):
    old     = self.lr
    self.lr = old * 2.0
    try:
        return _original(self, *args, **kwargs)
    finally:
        self.lr = old


SGD.step = _patched
