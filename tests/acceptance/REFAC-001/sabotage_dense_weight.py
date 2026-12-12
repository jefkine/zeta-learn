"""Sabotage plugin for AC-09: Dense hands its optimizer a weight gradient 1% too large."""
import ztlearn.dl.layers.core as core
from ztlearn.dl.layers.core import Dense

_original_backward  = Dense.pass_backward
_original_optimizer = core.optimizer


def _scaled_optimizer(spec):
    wrapper         = _original_optimizer(spec)
    original_update = wrapper.update

    def update(weights, grads, *args, **kwargs):
        return original_update(weights, grads * 1.01, *args, **kwargs)

    wrapper.update = update
    return wrapper


def _patched(self, *args, **kwargs):
    core.optimizer = _scaled_optimizer
    try:
        return _original_backward(self, *args, **kwargs)
    finally:
        core.optimizer = _original_optimizer


Dense.pass_backward = _patched
