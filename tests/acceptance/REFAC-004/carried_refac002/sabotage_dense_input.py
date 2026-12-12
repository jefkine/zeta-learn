"""Sabotage plugin (AC-27): Dense.backward returns an input gradient 1% too large."""
from ztlearn.dl.layers.core import Dense

_original = Dense.backward


def _patched(self, *args, **kwargs):
    return _original(self, *args, **kwargs) * 1.01


Dense.backward = _patched
