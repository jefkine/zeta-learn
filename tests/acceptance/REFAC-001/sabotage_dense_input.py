"""Sabotage plugin for AC-09: Dense.pass_backward returns an input gradient 1% too large."""
from ztlearn.dl.layers.core import Dense

_original = Dense.pass_backward


def _patched(self, *args, **kwargs):
    return _original(self, *args, **kwargs) * 1.01


Dense.pass_backward = _patched
