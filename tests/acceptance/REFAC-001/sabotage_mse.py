"""Sabotage plugin for AC-11: MeanSquaredError.derivative is 1% too large."""
from ztlearn.objectives import MeanSquaredError

_original = MeanSquaredError.derivative


def _patched(self, *args, **kwargs):
    return _original(self, *args, **kwargs) * 1.01


MeanSquaredError.derivative = _patched
