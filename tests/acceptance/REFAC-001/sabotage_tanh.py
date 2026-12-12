"""Sabotage plugin for AC-10: TanH.derivative is 1% too large."""
from ztlearn.activations import TanH

_original = TanH.derivative


def _patched(self, input_signal):
    return _original(self, input_signal) * 1.01


TanH.derivative = _patched
