# -*- coding: utf-8 -*-
"""FEAT-017 AC-05 (section 4, section 8): LogIfBusy on a plain function without a `log` argument prints the three lines as today (exactly the
output stored from ca25cee, after the placeholders of f17common.normalize); on a function with a `log` argument, passed by keyword or by position
(also on a method, and when `log` is not the last argument), it prints nothing for False and logs for True and when `log` is left at its default
True; the result and the name of the decorated function are kept; an exception propagates (with log False nothing is printed). Output is captured
at the file-descriptor level (capfd)."""

import pytest

import f17common as common

STORED = common.stored('logged_ca25cee.json')


def decorated():
    from ztlearn.utils import LogIfBusy

    @LogIfBusy
    def plain(a, b = 2):
        return a + b

    @LogIfBusy
    def with_log(x, log = True):
        return x * 2

    @LogIfBusy
    def log_first(log, x):
        return x + 1

    @LogIfBusy
    def with_log_and_default_before(x, flag = False, log = True):
        return (x, flag)

    @LogIfBusy
    def failing(log = True):
        raise KeyError('boom')

    class Holder:
        @LogIfBusy
        def method(self, x, verbose = False, log = True):
            return x + 10

    return dict(plain = plain, with_log = with_log, log_first = log_first, middle = with_log_and_default_before, failing = failing, holder = Holder())


def printed(capfd):
    out, err = capfd.readouterr()
    return out, err


def has_logging(out):
    return all(word in out for word in ('START:', 'FINISH:', 'TIMER:'))


def test_ac05_a_function_without_a_log_argument_prints_the_three_lines_as_today(capfd):
    """AC-05: the plain function prints exactly the stored output of ca25cee (blank lines, START, FINISH, TIMER with the function name), returns its value and keeps its name."""
    f = decorated()['plain']
    assert f(3) == 5 and f(3, b = 4) == 7 and f.__name__ == 'plain'
    capfd.readouterr()
    f(3)
    out, err = printed(capfd)
    assert common.normalize(out) == STORED['decorator_plain']['output'].replace('add', 'plain')
    assert err == ''


def test_ac05_a_method_without_a_log_argument_prints_the_three_lines_as_today(capfd):
    """AC-05: a decorated method without `log` prints the stored output of ca25cee (the TIMER line names the method)."""
    h = decorated()['holder']
    out_of_method = None

    from ztlearn.utils import LogIfBusy

    class Plain:
        @LogIfBusy
        def twice(self, value):
            return 2 * value

    capfd.readouterr()
    assert Plain().twice(4) == 8
    out_of_method, _ = printed(capfd)
    assert common.normalize(out_of_method) == STORED['decorator_method']['output']
    assert h.method.__name__ == 'method'


@pytest.mark.parametrize('how', ['keyword', 'position'])
def test_ac05_log_false_prints_nothing_whether_given_by_keyword_or_by_position(capfd, how):
    """AC-05: with_log(1, log = False) and with_log(1, False) return the value and print nothing (stdout and stderr empty)."""
    f = decorated()['with_log']
    capfd.readouterr()
    result = f(1, log = False) if how == 'keyword' else f(1, False)
    out, err = printed(capfd)
    assert result == 2 and out == '' and err == ''


@pytest.mark.parametrize('how', ['keyword', 'position', 'default'])
def test_ac05_log_true_and_the_default_print_the_three_lines(capfd, how):
    """AC-05: with log = True (keyword or position) and with `log` left out, with_log prints the START, FINISH and TIMER lines (TIMER names the function)."""
    f = decorated()['with_log']
    capfd.readouterr()
    result = {'keyword': lambda: f(1, log = True), 'position': lambda: f(1, True), 'default': lambda: f(1)}[how]()
    out, err = printed(capfd)
    assert result == 2 and has_logging(out) and 'TIMER: with_log operation took' in out and err == ''


@pytest.mark.parametrize('call', ['keyword', 'position-all', 'position-and-keyword'])
def test_ac05_log_is_found_when_other_arguments_come_before_and_after_it(capfd, call):
    """AC-05: for a function whose `log` is the third argument (x, flag, log) and for one whose `log` is the first (log, x): False by keyword, by position and mixed prints nothing; True prints."""
    fs = decorated()
    capfd.readouterr()
    if call == 'keyword':
        assert fs['middle'](5, log = False) == (5, False) and fs['log_first'](log = False, x = 1) == 2
    elif call == 'position-all':
        assert fs['middle'](5, True, False) == (5, True) and fs['log_first'](False, 1) == 2
    else:
        assert fs['middle'](5, True, log = False) == (5, True) and fs['log_first'](False, x = 1) == 2
    out, err = printed(capfd)
    assert out == '' and err == ''
    fs['middle'](5, True, True)
    out, _ = printed(capfd)
    assert has_logging(out)
    fs['log_first'](True, 1)
    out, _ = printed(capfd)
    assert has_logging(out)


@pytest.mark.parametrize('how', ['keyword', 'position'])
def test_ac05_a_method_with_a_log_argument_prints_nothing_for_false(capfd, how):
    """AC-05: a decorated method (self first, verbose before log) is quiet for log = False given by keyword or by position (third argument after self) and logs for log = True and by default."""
    holder = decorated()['holder']
    capfd.readouterr()
    result = holder.method(1, log = False) if how == 'keyword' else holder.method(1, False, False)
    out, err = printed(capfd)
    assert result == 11 and out == '' and err == ''
    assert holder.method(1) == 11
    out, _ = printed(capfd)
    assert has_logging(out)
    assert holder.method(1, False, True) == 11
    out, _ = printed(capfd)
    assert has_logging(out)


def test_ac05_an_error_propagates_and_log_false_prints_nothing(capfd):
    """AC-05 / section 8: a decorated function that raises with log = False raises the same error and nothing is printed; with log = True the error propagates too."""
    f = decorated()['failing']
    capfd.readouterr()
    with pytest.raises(KeyError):
        f(log = False)
    out, err = printed(capfd)
    assert out == '' and err == ''
    with pytest.raises(KeyError):
        f(log = True)


def test_ac05_the_other_decorated_functions_of_the_library_still_log(capfd):
    """AC-05 / section 7: LinearRegression.fit_OLS (decorated, no `log` argument) still prints the START, FINISH and TIMER lines."""
    import numpy as np
    from ztlearn.ml.regression import LinearRegression
    x = np.column_stack([np.arange(10.0), (np.arange(10.0) ** 2) % 7])
    capfd.readouterr()
    LinearRegression().fit_OLS(x, x[:, 0] + 1.0, verbose = False)
    out, _ = printed(capfd)
    assert has_logging(out) and 'TIMER: fit_OLS operation took' in out
