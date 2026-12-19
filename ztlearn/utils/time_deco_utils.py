# -*- coding: utf-8 -*-

import time
import types
import inspect
from functools import wraps
from datetime import timedelta


class LogIfBusy:

    def __init__(self, func):
        wraps(func)(self)
        self.signature = inspect.signature(func)

    def log_requested(self, args, kwargs):
        # the wrapped call's `log` argument (by keyword or position), True when it has none
        if 'log' not in self.signature.parameters:
            return True

        try:
            bound = self.signature.bind(*args, **kwargs)
        except TypeError:
            return True # the wrapped function reports the bad call itself

        log = bound.arguments.get('log', self.signature.parameters['log'].default)
        if log is inspect.Parameter.empty:
            return True
        if not isinstance(log, bool):
            raise ValueError('log must be True or False, got {!r}'.format(log))

        return log

    def __call__(self, *args, **kwargs):
        if not self.log_requested(args, kwargs):
            return self.__wrapped__(*args, **kwargs)

        print('\nSTART: {}\n'.format(time.strftime("%a, %d %b %Y %H:%M:%S")))
        start  = time.time()
        result = self.__wrapped__(*args, **kwargs)
        stop   = time.time()
        print('\nFINISH: {}\n'.format(time.strftime("%a, %d %b %Y %H:%M:%S")))
        print('TIMER: {} operation took: {} (h:mm:ss) to complete.\n'.format(self.__wrapped__.__name__,
                                                                             timedelta(seconds = timedelta(seconds = (stop-start)).seconds)))

        return result

    def __get__(self, instance, cls):
        if instance is None:
            return self
        else:
            return types.MethodType(self, instance)
