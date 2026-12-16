# -*- coding: utf-8 -*-
"""FEAT-007 AC-12 (CharTokenizer) and AC-13 (next_token_pairs, and that its output trains a GPT through fit). Expected values come from the
spec's examples and from plain Python (sorted(set(text)), list slicing)."""

import numpy as np
import pytest

import f7common as common


def tokenizer(text):
    from ztlearn.utils import CharTokenizer
    return CharTokenizer(text)


def pairs(*args, **kwargs):
    from ztlearn.utils import next_token_pairs
    return next_token_pairs(*args, **kwargs)


def backend_array(values, dtype = 'int64'):
    from ztlearn import backend as B
    return B.asarray(np.array(values), dtype = dtype)


# ------------------------------------------------------------------ AC-12

def test_ac12_section_5_row_hello():
    """AC-12 / section 5: CharTokenizer('hello') has chars == ['e', 'h', 'l', 'o'], vocab_size == 4, encode('hello') == [1, 0, 2, 2, 3] and decode([1, 0, 2, 2, 3]) == 'hello'."""
    t = tokenizer('hello')
    assert t.chars == ['e', 'h', 'l', 'o'] and type(t.chars) is list
    assert t.vocab_size == 4
    assert t.encode('hello') == [1, 0, 2, 2, 3]
    assert t.decode([1, 0, 2, 2, 3]) == 'hello'


def test_ac12_encode_gives_a_list_of_python_ints_and_chars_are_one_character_strings():
    """AC-12 / section 4: encode returns a list of int (not numpy integers), chars is a list of 1-character strings, decode returns a str."""
    t = tokenizer('banana split')
    codes = t.encode('banana')
    assert type(codes) is list and all(type(c) is int for c in codes)
    assert all(type(c) is str and len(c) == 1 for c in t.chars)
    assert type(t.decode(codes)) is str


@pytest.mark.parametrize('text', ['a', 'aaaa', 'abcabc', 'the quick brown fox\njumps over the lazy dog\n', 'héllo wörld é\n', 'tab\tand  two  spaces',
                                  '你好世界', 'emoji \U0001f600 here'])
def test_ac12_chars_are_the_sorted_distinct_characters_and_a_round_trip_works(text):
    """AC-12 / section 8: chars equals sorted(set(text)) (one distinct character, repeated characters, spaces, newlines, tabs and non-ASCII characters included), vocab_size is its length, encode gives the index of each character in chars, and decode(encode(text)) == text."""
    t = tokenizer(text)
    want_chars = sorted(set(text))
    assert t.chars == want_chars and t.vocab_size == len(want_chars)
    codes = t.encode(text)
    assert codes == [want_chars.index(c) for c in text]
    assert t.decode(codes) == text


def test_ac12_one_distinct_character():
    """AC-12 / section 8: CharTokenizer('aaaa') has chars ['a'], vocab_size 1, encode('aa') == [0, 0], decode([0, 0, 0]) == 'aaa'."""
    t = tokenizer('aaaa')
    assert t.chars == ['a'] and t.vocab_size == 1 and t.encode('aa') == [0, 0] and t.decode([0, 0, 0]) == 'aaa'


def test_ac12_empty_text_encodes_to_an_empty_list_and_empty_ids_decode_to_an_empty_string():
    """AC-12 / section 8: encode('') == [] and decode([]) == '' (also for an empty numpy array)."""
    t = tokenizer('abc')
    assert t.encode('') == [] and t.decode([]) == ''
    assert t.decode(np.array([], dtype = np.int64)) == ''


@pytest.mark.parametrize('backend_name', common.BACKENDS)
@pytest.mark.parametrize('kind', ['list', 'numpy', 'numpy32', 'backend'])
def test_ac12_decode_accepts_a_list_a_numpy_array_and_a_backend_array(backend_name, kind):
    """AC-12 / section 4: decode accepts a 1-D list, numpy array (int64 and int32) or backend array of integers, on each backend, and gives the same text."""
    common.setup(backend_name, 'manual', 'float32')
    t = tokenizer('hello world')
    codes = t.encode('world hello')
    arg = {'list': codes, 'numpy': np.array(codes, dtype = np.int64), 'numpy32': np.array(codes, dtype = np.int32),
           'backend': backend_array(codes)}[kind]
    assert t.decode(arg) == 'world hello'


def test_ac12_the_vocabulary_can_be_rebuilt_from_the_characters():
    """AC-12 / section 15: CharTokenizer(''.join(chars)) has the same chars and gives the same codes."""
    t = tokenizer('to be, or not to be\n')
    again = tokenizer(''.join(t.chars))
    assert again.chars == t.chars and again.encode('to be') == t.encode('to be')


def test_ac12_a_larger_text_round_trips_and_its_ids_are_in_range():
    """AC-12: for a 2,000 character text, every id is in [0, vocab_size) and the round trip is exact."""
    text = ''.join(chr(97 + (i * 7 + i // 3) % 26) if i % 11 else ' \n.,'[i % 4] for i in range(2000))
    t = tokenizer(text)
    codes = t.encode(text)
    assert len(codes) == 2000 and min(codes) >= 0 and max(codes) < t.vocab_size and t.decode(codes) == text


@pytest.mark.parametrize('bad', [None, 5, ['a', 'b'], b'abc', 1.5])
def test_ac12_a_text_that_is_not_a_str_raises_value_error(bad):
    """AC-12 / section 9: CharTokenizer of None, an int, a list, bytes or a float raises ValueError."""
    with pytest.raises(ValueError):
        tokenizer(bad)


def test_ac12_an_empty_text_raises_value_error():
    """AC-12 / section 9: CharTokenizer('') raises ValueError."""
    with pytest.raises(ValueError):
        tokenizer('')


@pytest.mark.parametrize('text', ['xyz', 'a z', 'abcé', 'abc?'])
def test_ac12_encode_of_a_character_outside_the_vocabulary_raises_value_error_that_shows_it(text):
    """AC-12 / section 9: encode of a text with a character that is not in the vocabulary raises ValueError whose message contains that character."""
    t = tokenizer('abc')
    bad = [c for c in text if c not in 'abc'][0]
    with pytest.raises(ValueError) as info:
        t.encode(text)
    assert bad in str(info.value) or repr(bad) in str(info.value)


@pytest.mark.parametrize('ids', [[-1], [4], [0, 1, 99], [10 ** 6], [2, -3, 1]])
@pytest.mark.parametrize('kind', ['list', 'numpy', 'backend'])
def test_ac12_decode_of_an_id_outside_the_vocabulary_raises_value_error(kind, ids):
    """AC-12 / section 9: decode of a list, numpy array or backend array with an id outside [0, vocab_size) (here vocab_size is 4) raises ValueError."""
    common.setup('numpy', 'manual', 'float32')
    t = tokenizer('hello')
    arg = ids if kind == 'list' else np.array(ids, dtype = np.int64) if kind == 'numpy' else backend_array(ids)
    with pytest.raises(ValueError):
        t.decode(arg)


# ------------------------------------------------------------------ AC-13

def test_ac13_section_5_rows():
    """AC-13 / section 5: next_token_pairs([0..5], 3) gives x == [[0,1,2],[1,2,3],[2,3,4]], y == [[1,2,3],[2,3,4],[3,4,5]]; with step = 2 x == [[0,1,2],[2,3,4]], y == [[1,2,3],[3,4,5]]."""
    x, y = pairs([0, 1, 2, 3, 4, 5], 3)
    assert x.tolist() == [[0, 1, 2], [1, 2, 3], [2, 3, 4]] and y.tolist() == [[1, 2, 3], [2, 3, 4], [3, 4, 5]]
    x, y = pairs([0, 1, 2, 3, 4, 5], 3, step = 2)
    assert x.tolist() == [[0, 1, 2], [2, 3, 4]] and y.tolist() == [[1, 2, 3], [3, 4, 5]]
    x, y = pairs([0, 1, 2, 3, 4, 5], 3, 2)
    assert x.tolist() == [[0, 1, 2], [2, 3, 4]]


def reference_pairs(tokens, length, step):
    n = (len(tokens) - length - 1) // step + 1
    x = [tokens[i * step: i * step + length] for i in range(n)]
    y = [tokens[i * step + 1: i * step + length + 1] for i in range(n)]
    return n, x, y


GRID = [(c, n, s) for c in (2, 3, 7, 10, 25) for n in (1, 2, 3, 6) for s in (1, 2, 3, 5, 9) if c >= n + 1]


@pytest.mark.parametrize('count, length, step', GRID)
def test_ac13_count_formula_shape_dtype_and_values(count, length, step):
    """AC-13 / section 4: for 2 to 25 tokens, length 1, 2, 3, 6 and step 1, 2, 3, 5, 9 (step larger than length included) the number of windows is (len - length - 1) // step + 1, x and y have shape (n, length) and dtype int64 (numpy arrays), x[i] = tokens[i*step : i*step + length], y[i] = tokens[i*step + 1 : i*step + length + 1]."""
    tokens = [(7 * i + 3) % 11 for i in range(count)]
    n, x_ref, y_ref = reference_pairs(tokens, length, step)
    x, y = pairs(tokens, length, step)
    assert type(x) is np.ndarray and type(y) is np.ndarray and x.dtype == np.int64 and y.dtype == np.int64
    assert x.shape == (n, length) and y.shape == (n, length)
    assert x.tolist() == x_ref and y.tolist() == y_ref


@pytest.mark.parametrize('step', [1, 4])
def test_ac13_exactly_length_plus_one_tokens_give_one_pair(step):
    """AC-13 / section 8: with exactly length + 1 tokens there is one pair: x = tokens[:length], y = tokens[1:], for any step."""
    x, y = pairs([4, 5, 6, 7], 3, step = step)
    assert x.tolist() == [[4, 5, 6]] and y.tolist() == [[5, 6, 7]]


@pytest.mark.parametrize('backend_name', common.BACKENDS)
@pytest.mark.parametrize('kind', ['list', 'numpy', 'numpy32', 'backend'])
def test_ac13_a_list_a_numpy_array_or_a_backend_array_gives_the_same_pairs(backend_name, kind):
    """AC-13 / section 8: the input may be a list, a numpy array (int64, int32) or a backend array, on each backend; the result is the same numpy int64 arrays."""
    common.setup(backend_name, 'manual', 'float32')
    tokens = [3, 1, 4, 1, 5, 9, 2, 6, 5, 3]
    arg = {'list': tokens, 'numpy': np.array(tokens, dtype = np.int64), 'numpy32': np.array(tokens, dtype = np.int32),
           'backend': backend_array(tokens)}[kind]
    x, y = pairs(arg, 4, step = 2)
    n, x_ref, y_ref = reference_pairs(tokens, 4, 2)
    assert type(x) is np.ndarray and x.dtype == np.int64 and y.dtype == np.int64
    assert x.tolist() == x_ref and y.tolist() == y_ref and x.shape == (n, 4)


def test_ac13_the_signature_has_step_defaulting_to_1():
    """AC-13 / section 4: next_token_pairs(tokens, length, step = 1)."""
    import inspect
    from ztlearn.utils import next_token_pairs
    sig = inspect.signature(next_token_pairs)
    assert list(sig.parameters) == ['tokens', 'length', 'step'] and sig.parameters['step'].default == 1


@pytest.mark.parametrize('tokens, length', [([], 1), ([5], 1), ([0, 1, 2], 3), ([0, 1, 2, 3], 4), ([0, 1], 5)])
def test_ac13_fewer_than_length_plus_one_tokens_raise_value_error(tokens, length):
    """AC-13 / section 9: next_token_pairs with fewer than length + 1 tokens (empty, exactly length, fewer) raises ValueError."""
    with pytest.raises(ValueError):
        pairs(tokens, length)


@pytest.mark.parametrize('bad', [0, -1, True, 2.5, '3', None])
def test_ac13_length_must_be_an_integer_of_at_least_1(bad):
    """AC-13 / section 9: length of 0, -1, True, 2.5, '3' or None raises ValueError naming length."""
    with pytest.raises(ValueError) as info:
        pairs([0, 1, 2, 3, 4, 5], bad)
    assert 'length' in str(info.value)


@pytest.mark.parametrize('bad', [0, -1, True, 2.5, '2', None])
def test_ac13_step_must_be_an_integer_of_at_least_1(bad):
    """AC-13 / section 9: step of 0, -1, True, 2.5, '2' or None raises ValueError naming step."""
    with pytest.raises(ValueError) as info:
        pairs([0, 1, 2, 3, 4, 5], 3, step = bad)
    assert 'step' in str(info.value)


def test_ac13_numpy_integers_are_integers():
    """AC-13 (control): np.int64 length and step are accepted."""
    x, _ = pairs([0, 1, 2, 3, 4, 5], np.int64(3), step = np.int64(2))
    assert x.tolist() == [[0, 1, 2], [2, 3, 4]]


@pytest.mark.parametrize('backend_name', common.BACKENDS)
def test_ac13_the_output_trains_a_gpt_through_fit_and_the_tokenizer_feeds_it(backend_name):
    """AC-13: text -> CharTokenizer.encode -> next_token_pairs -> GPT.fit works on each backend (the pairs are numpy int64 arrays): the statistics are finite and have one entry per epoch, the training loss falls, and the parameters change; the model's vocab is the tokenizer's vocab_size."""
    common.setup(backend_name, 'manual', 'float64')
    text = 'abcd' * 40
    t = tokenizer(text)
    x, y = pairs(t.encode(text), 8, step = 2)
    assert x.dtype == np.int64 and x.shape[1] == 8
    model = common.gpt_class()(t.vocab_size, 8, 16, 2, 2)
    model.compile(optimizer = common.optimizer())
    common.seed_task(model)
    before = common.param_values(model)
    stats = model.fit(x, y, batch_size = 16, epochs = 5, shuffle_data = False)
    assert len(stats['train_loss']) == 5 and np.all(np.isfinite([float(v) for v in stats['train_loss']]))
    assert float(stats['train_loss'][-1]) < float(stats['train_loss'][0])
    after = common.param_values(model)
    assert any(not np.array_equal(before[n], after[n]) for n in before)
    out = model.generate(x[0, :3], 3, temperature = 0)
    assert out.shape == (6,) and len(t.decode(out)) == 6
