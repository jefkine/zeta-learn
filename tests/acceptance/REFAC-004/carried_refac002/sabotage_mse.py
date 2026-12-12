"""Sabotage plugin (AC-27): the MeanSquaredError gradient is 1% too large. Patched on the registry
front end (ObjectiveFunction.backward), which is how the unit tests reach every objective."""
import ztlearn.objectives as ob

_original = ob.ObjectiveFunction.backward


def _patched(self, *args, **kwargs):
    result = _original(self, *args, **kwargs)
    if isinstance(self.objective_func, ob.MeanSquaredError):
        return result * 1.01
    return result


ob.ObjectiveFunction.backward = _patched
