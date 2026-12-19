# -*- coding: utf-8 -*-
"""Scenarios run in a subprocess by the FEAT-017 tests and by gen_stored.py (against a git archive of ca25cee). The backend and the differentiation
mode come from the environment (ZTLEARN_BACKEND, ZTLEARN_DIFF). Usage:

    scenario.py logged <case> [true]     one call of fit / evaluate, written as it prints, then MARKER and the JSON of the returned statistics
                                         (with `true`: log = True is passed; without: log is omitted)
    scenario.py decorator <case>         one decorated call (plain function, method, LinearRegression.fit_OLS), then MARKER and the JSON of the result
    scenario.py signatures               MARKER and the JSON of the signatures of the Trainer methods
    scenario.py quiet                    log = False against log = True for several calls (the output of each is captured at the file-descriptor level)
    scenario.py errors                   the calls that must raise ValueError before any batch
    scenario.py uncompiled               fit and evaluate with log = False on a model that is not compiled

The data and the model are fixed here: weights from B.seed, data from a closed formula (no random draw)."""

import json
import os
import sys
import tempfile

import numpy as np

MARKER = '@@RESULT@@'

LOGGED_CASES = {
    'fit'                : ('fit', False, False),
    'fit_validation'     : ('fit', True,  False),
    'fit_verbose'        : ('fit', False, True),
    'fit_validation_verbose': ('fit', True, True),
    'evaluate'           : ('evaluate', False, False),
    'evaluate_verbose'   : ('evaluate', False, True),
}


def data(count):
    x = np.array([[np.sin(0.5 * (i + 1) * (j + 1)) for j in range(4)] for i in range(count)])
    y = np.eye(3)[[i % 3 for i in range(count)]]
    return x, y


def build(compile_it = True):
    from ztlearn import backend as B
    from ztlearn.dl.layers import Dense
    from ztlearn.dl.models import Sequential
    from ztlearn.optimizers import register_opt
    B.set_floatx('float64')
    B.seed(3)
    model = Sequential(init_method = 'he_normal')
    model.add(Dense(6, activation = 'relu', input_shape = (4,)))
    model.add(Dense(3, activation = 'softmax'))
    if compile_it:
        model.compile(loss = 'categorical_crossentropy', optimizer = register_opt(optimizer_name = 'adam', lr = 0.01))
    return model


def plain(stats):
    out = {}
    for key, value in stats.items():
        out[key] = [float(v) for v in value] if isinstance(value, (list, tuple)) else float(value)
    return out


def capture(func):
    """ (result, exception, stdout bytes, stderr bytes) of func(), captured at the file-descriptor level """
    sys.stdout.flush()
    sys.stderr.flush()
    saved = os.dup(1), os.dup(2)
    result, error = None, None
    with tempfile.TemporaryFile() as out, tempfile.TemporaryFile() as err:
        os.dup2(out.fileno(), 1)
        os.dup2(err.fileno(), 2)
        try:
            try:
                result = func()
            except BaseException as exc:
                error = exc
            sys.stdout.flush()
            sys.stderr.flush()
        finally:
            os.dup2(saved[0], 1)
            os.dup2(saved[1], 2)
            os.close(saved[0])
            os.close(saved[1])
        out.seek(0)
        err.seek(0)
        return result, error, out.read(), err.read()


def call(model, kind, with_validation, verbose, extra):
    from ztlearn import backend as B
    x, y   = data(12)
    vx, vy = data(6)
    B.seed(4)
    if kind == 'fit':
        return model.fit(x, y, batch_size = 5, epochs = 3, validation_data = (vx, vy) if with_validation else (), verbose = verbose, **extra)
    return model.evaluate(x, y, batch_size = 5, verbose = verbose, **extra)


def logged(case, with_true):
    kind, with_validation, verbose = LOGGED_CASES[case]
    model = build()
    stats = call(model, kind, with_validation, verbose, {'log': True} if with_true else {})
    sys.stdout.flush()
    sys.stdout.write(MARKER + json.dumps(plain(stats)))


def decorator(case):
    from ztlearn.utils import LogIfBusy

    if case == 'plain':
        @LogIfBusy
        def add(a, b = 2):
            return a + b
        result = add(3)
    elif case == 'method':
        class Holder:
            @LogIfBusy
            def twice(self, value):
                return 2 * value
        result = Holder().twice(4)
    elif case == 'fit_ols':
        from ztlearn.ml.regression import LinearRegression
        x, y = data(10)
        result = float(np.sum(LinearRegression().fit_OLS(x, y[:, 0], verbose = False).get('train_loss', [])))
    else:
        raise SystemExit('unknown case ' + case)
    sys.stdout.flush()
    sys.stdout.write(MARKER + json.dumps(result))


def signatures():
    import inspect
    from ztlearn.dl.models.trainer import Trainer
    out = {}
    for name in ('fit', 'evaluate', 'train_on_batch', 'test_on_batch', 'predict'):
        params = inspect.signature(getattr(Trainer, name)).parameters.values()
        out[name] = [[p.name, p.kind.name, None if p.default is p.empty else repr(p.default)] for p in params]
    sys.stdout.write(MARKER + json.dumps(out))


def quiet():
    """ each call twice from the same weights and seed: with log = False (captured) and with log = True (captured) """
    x, y   = data(12)
    vx, vy = data(6)
    cases = {
        'fit'                   : lambda m, log: m.fit(x, y, batch_size = 5, epochs = 2, log = log) if log is not None else None,
        'fit_validation'        : lambda m, log: m.fit(x, y, batch_size = 5, epochs = 3, validation_data = (vx, vy), log = log),
        'fit_no_shuffle'        : lambda m, log: m.fit(x, y, batch_size = 4, epochs = 2, validation_data = (vx, vy), shuffle_data = False, log = log),
        'fit_positional_log'    : lambda m, log: m.fit(x, y, 5, 2, (vx, vy), True, False, log),
        'evaluate'              : lambda m, log: m.evaluate(x, y, batch_size = 5, log = log),
        'evaluate_no_shuffle'   : lambda m, log: m.evaluate(x, y, 4, False, log = log),
        'evaluate_positional_log': lambda m, log: m.evaluate(x, y, 5, True, False, log),
    }
    from ztlearn import backend as B
    report = {}
    for name, func in cases.items():
        result = {}
        for log in (False, True):
            model = build()

            def go(model = model, log = log, func = func):
                B.seed(4)
                return plain(func(model, log))

            stats, error, out, err = capture(go)
            result['error_{}'.format(log)] = None if error is None else '{}: {}'.format(type(error).__name__, error)
            result['stdout_{}'.format(log)] = out.decode('utf-8', errors = 'replace')
            result['stderr_{}'.format(log)] = err.decode('utf-8', errors = 'replace')
            result['stats_{}'.format(log)] = stats
        report[name] = result
    sys.stdout.write(MARKER + json.dumps(report))


def errors():
    from ztlearn import backend as B
    x, y   = data(12)
    vx, vy = data(6)
    bad    = {'None': None, 'zero': 0, 'one': 1, 'no': 'no', 'float': 0.0, 'list': []}
    calls  = {
        'fit'             : lambda m, **kw: m.fit(x, y, batch_size = 5, epochs = 2, validation_data = (vx, vy), **kw),
        'fit_positional'  : lambda m, **kw: m.fit(x, y, 5, 2, (vx, vy), True, kw.pop('verbose', False), kw['log']),
        'evaluate'        : lambda m, **kw: m.evaluate(x, y, batch_size = 5, **kw),
        'evaluate_positional': lambda m, **kw: m.evaluate(x, y, 5, True, kw.pop('verbose', False), kw['log']),
    }
    cases = {}
    for call_name, func in calls.items():
        for label, value in bad.items():
            cases['{}/{}'.format(call_name, label)] = (func, {'log': value})
        cases['{}/verbose-with-log-false'.format(call_name)] = (func, {'log': False, 'verbose': True})
    report = {}
    for name, (func, kwargs) in cases.items():
        model  = build()
        before = [B.to_numpy(p.value).tobytes() for p in model.parameters()]
        B.seed(9)
        _, error, out, err = capture(lambda: func(model, **dict(kwargs)))
        after_draw = B.to_numpy(B.uniform(0.0, 1.0, (4,))).tolist()
        B.seed(9)
        fresh_draw = B.to_numpy(B.uniform(0.0, 1.0, (4,))).tolist()
        report[name] = {'error_type'  : None if error is None else type(error).__name__,
                        'message'     : '' if error is None else str(error),
                        'unchanged'   : before == [B.to_numpy(p.value).tobytes() for p in model.parameters()],
                        'draw_fresh'  : after_draw == fresh_draw,
                        'stdout'      : out.decode('utf-8', errors = 'replace'),
                        'stderr'      : err.decode('utf-8', errors = 'replace')}
    sys.stdout.write(MARKER + json.dumps(report))


def uncompiled():
    x, y = data(12)
    report = {}
    for name, func in {'fit': lambda m: m.fit(x, y, batch_size = 5, epochs = 1, log = False),
                       'evaluate': lambda m: m.evaluate(x, y, batch_size = 5, log = False)}.items():
        model = build(compile_it = False)
        _, error, out, err = capture(lambda: func(model))
        report[name] = {'error_type': None if error is None else type(error).__name__, 'message': '' if error is None else str(error),
                        'stdout': out.decode('utf-8', errors = 'replace'), 'stderr': err.decode('utf-8', errors = 'replace')}
    sys.stdout.write(MARKER + json.dumps(report))


if __name__ == '__main__':
    what = sys.argv[1]
    if what == 'logged':
        logged(sys.argv[2], len(sys.argv) > 3 and sys.argv[3] == 'true')
    elif what == 'decorator':
        decorator(sys.argv[2])
    elif what == 'signatures':
        signatures()
    elif what == 'quiet':
        quiet()
    elif what == 'errors':
        errors()
    elif what == 'uncompiled':
        uncompiled()
    else:
        raise SystemExit('unknown scenario ' + what)
