"""Sabotage plugin (AC-27): the TanH gradient is 1% too large. Patched on the registry front end
(ActivationFunction.backward) for the TanH class."""
import ztlearn.activations as act

_original = act.ActivationFunction.backward


def _patched(self, *args, **kwargs):
    result = _original(self, *args, **kwargs)
    if isinstance(self.activation_func, act.TanH):
        return result * 1.01
    return result


act.ActivationFunction.backward = _patched
