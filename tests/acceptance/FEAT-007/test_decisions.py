# -*- coding: utf-8 -*-
"""FEAT-007 AC-10: wiring. generate calls context_start and top_k_count of ztlearn/dl/models/decisions.py (replacing either function changes
what generate reads or keeps), the values of section 5, and decisions.py has no import statement. The proofs of the two functions are in
test_proofs.py (AC-08, AC-09); this file tests that the rest of the code uses them."""

import ast
import importlib
import inspect
import os

import numpy as np
import pytest

import f7common as common

V, ML = common.GEN['vocab_size'], common.GEN['max_length']
LOGITS = [2.0, 1.0, 1.0, 0.0, -1.0, 0.5, -2.0]
DECISIONS_PATH = os.path.join(common.ROOT, 'ztlearn', 'dl', 'models', 'decisions.py')


def decisions():
    return importlib.import_module('ztlearn.dl.models.decisions')


def patch(monkeypatch, name, fake):
    """ replace the function in the decisions module and, whatever the way gpt.py imports it, under every name gpt.py holds it """
    module   = decisions()
    original = getattr(module, name)
    monkeypatch.setattr(module, name, fake)
    gpt = importlib.import_module('ztlearn.dl.models.gpt')
    for key, value in list(vars(gpt).items()):
        if value is original:
            monkeypatch.setattr(gpt, key, fake)
    return original


# ------------------------------------------------------------------ the values of section 5 and the shape of the module

@pytest.mark.parametrize('args, want', [((5, 8), 0), ((8, 8), 0), ((11, 8), 3), ((1, 1), 0), ((2, 1), 1), ((100, 7), 93)])
def test_ac10_context_start_values(args, want):
    """AC-10 / section 5: context_start(5, 8), (8, 8), (11, 8) are 0, 0, 3 (and (1, 1), (2, 1), (100, 7) are 0, 1, 93); the results are ints."""
    got = decisions().context_start(*args)
    assert got == want and type(got) is int


@pytest.mark.parametrize('args, want', [((False, 0, 10), 10), ((True, 3, 10), 3), ((True, 50, 10), 10), ((True, 10, 10), 10), ((True, 1, 1), 1),
                                        ((False, 7, 10), 10), ((True, 1, 10), 1)])
def test_ac10_top_k_count_values(args, want):
    """AC-10 / section 5: top_k_count(False, 0, 10), (True, 3, 10), (True, 50, 10) are 10, 3, 10 (and (True, 10, 10), (True, 1, 1), (False, 7, 10), (True, 1, 10) are 10, 1, 10, 1); the results are ints."""
    got = decisions().top_k_count(*args)
    assert got == want and type(got) is int


def test_ac10_the_signatures_are_those_of_section_4_with_full_type_hints():
    """AC-10 / section 4: context_start(length: int, max_length: int) -> int and top_k_count(has_top_k: bool, top_k: int, vocab_size: int) -> int, every parameter and the result annotated."""
    module = decisions()
    want = {'context_start': ([('length', int), ('max_length', int)], int),
            'top_k_count': ([('has_top_k', bool), ('top_k', int), ('vocab_size', int)], int)}
    for name, (params, result) in want.items():
        sig = inspect.signature(getattr(module, name))
        assert [(p.name, p.annotation) for p in sig.parameters.values()] == params, name
        assert sig.return_annotation is result, name
        assert all(p.default is inspect.Parameter.empty for p in sig.parameters.values())


def test_ac10_decisions_py_has_no_import_statement_of_any_kind():
    """AC-10 / section 3: ztlearn/dl/models/decisions.py contains no import statement (no import, no from ... import, no __import__ or import_module call), so it is pure."""
    assert os.path.isfile(DECISIONS_PATH), 'ztlearn/dl/models/decisions.py does not exist'
    with open(DECISIONS_PATH, encoding = 'utf-8') as f:
        text = f.read()
    tree = ast.parse(text)
    assert not [n for n in ast.walk(tree) if isinstance(n, (ast.Import, ast.ImportFrom))]
    assert '__import__' not in text and 'import_module' not in text
    functions = [n.name for n in tree.body if isinstance(n, ast.FunctionDef)]
    assert 'context_start' in functions and 'top_k_count' in functions


def test_ac10_generate_calls_the_decision_functions_and_does_not_define_them_itself():
    """AC-10 / section 6: ztlearn/dl/models/gpt.py calls context_start and top_k_count (a call whose function is that name, bare or as an attribute) and defines no function of those names."""
    path = os.path.join(common.ROOT, 'ztlearn', 'dl', 'models', 'gpt.py')
    assert os.path.isfile(path), 'ztlearn/dl/models/gpt.py does not exist'
    with open(path, encoding = 'utf-8') as f:
        tree = ast.parse(f.read())
    called  = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Call):
            called.add(n.func.id if isinstance(n.func, ast.Name) else n.func.attr if isinstance(n.func, ast.Attribute) else None)
    assert {'context_start', 'top_k_count'} <= called, called
    assert not [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name in ('context_start', 'top_k_count')]


# ------------------------------------------------------------------ wiring: replacing a function changes what generate does

def test_ac10_replacing_context_start_changes_what_generate_reads(monkeypatch):
    """AC-10: with context_start replaced by a function that starts the window one token later once the length reaches max_length (the real one is recorded), generate (a) calls it once per step with (current length, max_length), (b) feeds the model windows of the widths the replacement gives (the forward's inputs are the tokens from the replacement's start), and (c) gives the tokens of the reference loop run with the replacement."""
    common.setup('numpy', 'manual', 'float64')
    model = common.gen_model()
    rows = common.tokens_np(2, 3, V, seed = 5).tolist()
    real = model.generate(rows, 6, temperature = 0)

    calls = []

    def shifted(length, max_length):
        calls.append((length, max_length))
        return length - max_length + 1 if length >= max_length else 0

    patch(monkeypatch, 'context_start', shifted)
    widths = []
    original = model.forward

    def spy(inputs, training = False):
        widths.append(tuple(common.to_np(inputs).shape))
        return original(inputs, training)

    model.forward = spy
    out = model.generate(rows, 6, temperature = 0)
    assert calls == [(3 + i, ML) for i in range(6)]
    assert widths == [(2, 3), (2, 4), (2, 5), (2, ML - 1), (2, ML - 1), (2, ML - 1)]
    model.forward = original
    assert np.array_equal(out, common.ref_generate_greedy(model, rows, 6, ML, start_fn = shifted))
    assert real.shape == out.shape


def test_ac10_the_real_context_start_is_called_with_the_current_length_and_max_length(monkeypatch):
    """AC-10: with the real function recorded, generate calls context_start(T0 + i, max_length) at step i for i in 0 .. max_new_tokens - 1, for a 1-D and a 2-D prompt and a prompt longer than max_length, and the result equals the reference loop."""
    common.setup('numpy', 'manual', 'float64')
    model = common.gen_model()
    module = decisions()
    for prompt, t0 in (([1, 2, 3], 3), ([[1, 2, 3, 4, 5, 6, 0, 1]], 8)):
        calls = []
        real = module.context_start

        def recorder(length, max_length, real = real, calls = calls):
            calls.append((length, max_length))
            return real(length, max_length)

        with monkeypatch.context() as m:
            gpt = importlib.import_module('ztlearn.dl.models.gpt')
            m.setattr(module, 'context_start', recorder)
            for key, value in list(vars(gpt).items()):
                if value is real:
                    m.setattr(gpt, key, recorder)
            out = model.generate(prompt, 5, temperature = 0)
        assert calls == [(t0 + i, ML) for i in range(5)]
        assert np.array_equal(out, common.ref_generate_greedy(model, prompt, 5, ML))


def test_ac10_replacing_top_k_count_changes_what_generate_keeps(monkeypatch):
    """AC-10: on a model with fixed logits [2, 1, 1, 0, -1, 0.5, -2], (a) with top_k_count replaced by a function that always returns 1 and top_k = None, every sampled token is the largest logit's index 0 (without the replacement other tokens are drawn); (b) with a replacement that returns vocab_size and top_k = 1, tokens other than 0 are drawn (without it only 0 is)."""
    B = common.setup('numpy', 'manual', 'float64')
    model = common.fixed_logit_model(LOGITS)
    prompts = common.tokens_np(200, 2, V, seed = 3)

    def draw(**kwargs):
        B.seed(8)
        return model.generate(prompts, 5, temperature = 1.0, **kwargs)[:, 2:]

    assert set(np.unique(draw()).tolist()) > {0}
    assert set(np.unique(draw(top_k = 1)).tolist()) == {0}
    patch(monkeypatch, 'top_k_count', lambda has_top_k, top_k, vocab_size: 1)
    assert set(np.unique(draw()).tolist()) == {0}
    patch(monkeypatch, 'top_k_count', lambda has_top_k, top_k, vocab_size: vocab_size)
    assert set(np.unique(draw(top_k = 1)).tolist()) > {0}


def test_ac10_top_k_count_is_called_with_the_flag_the_value_and_the_vocabulary_size(monkeypatch):
    """AC-10: when sampling, generate calls top_k_count at least once with (True, 3, vocab_size) for top_k = 3, and with first argument False and last argument vocab_size for top_k = None (the middle argument is not constrained by the spec for None); every call has an int vocab_size and a bool flag."""
    B = common.setup('numpy', 'manual', 'float64')
    model = common.gen_model()
    module = decisions()
    real = module.top_k_count
    calls = []

    def recorder(has_top_k, top_k, vocab_size):
        calls.append((has_top_k, top_k, vocab_size))
        return real(has_top_k, top_k, vocab_size)

    patch(monkeypatch, 'top_k_count', recorder)
    B.seed(1)
    model.generate([[1, 2]], 3, temperature = 1.0, top_k = 3)
    assert calls and all(c == (True, 3, V) for c in calls), calls
    calls.clear()
    B.seed(1)
    model.generate([[1, 2]], 3, temperature = 1.0)
    assert calls and all(c[0] is False and c[2] == V for c in calls), calls
