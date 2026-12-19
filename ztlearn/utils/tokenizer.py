# -*- coding: utf-8 -*-

import math
import numbers

from ztlearn import backend as B

#-----------------------------------------------------------------------------#
#                       TOKENIZER UTILITY FUNCTIONS                           #
#-----------------------------------------------------------------------------#

class CharTokenizer:

    """
    **Character Tokenizer**

    Maps each distinct character of a text to an integer id, and back. The vocabulary is the sorted set of
    characters of the text given to the constructor: ``chars`` is that list and ``vocab_size`` its length.
    ``encode(text)`` gives the list of ids of the characters of ``text`` and ``decode(tokens)`` the text of a list,
    numpy array or backend array of ids. There is no unknown-character token: a character that is not in the
    vocabulary raises ``ValueError``.
    """

    def __init__(self, text):
        if not isinstance(text, str):
            raise ValueError('text must be a str, got {}'.format(type(text).__name__))

        if len(text) == 0:
            raise ValueError('text must not be empty: the vocabulary would have no character')

        self.chars      = sorted(set(text))
        self.vocab_size = len(self.chars)
        self._ids       = {char: index for index, char in enumerate(self.chars)}

    def encode(self, text):
        """ list of the vocabulary index of each character of text """

        unknown = [char for char in text if char not in self._ids]
        if unknown:
            raise ValueError('character {!r} is not in the vocabulary'.format(unknown[0]))

        return [self._ids[char] for char in text]

    def decode(self, tokens):
        """ the text of a 1-D list, numpy array or backend array of ids """

        ids = [int(token) for token in B.tolist(tokens)]
        bad = [token for token in ids if token < 0 or token >= self.vocab_size]
        if bad:
            raise ValueError('token id {} is outside [0, {})'.format(bad[0], self.vocab_size))

        return ''.join(self.chars[token] for token in ids)


def next_token_pairs(tokens, length, step = 1):
    """
    Cut a token sequence into windows and their next-token targets. With ``n = (len(tokens) - length - 1) // step + 1``,
    returns ``(x, y)``, two numpy int64 arrays of shape ``(n, length)`` with ``x[i] = tokens[i * step : i * step + length]``
    and ``y[i] = tokens[i * step + 1 : i * step + length + 1]``: ``y`` is ``x`` shifted by one token. ``tokens`` is a list,
    a numpy array or a backend array.
    """

    for name, value in (('length', length), ('step', step)):
        if isinstance(value, bool) or not isinstance(value, numbers.Integral) or value < 1:
            raise ValueError('{} must be an integer of at least 1, got {!r}'.format(name, value))

    length, step = int(length), int(step)

    values = B.tolist(tokens)
    if len(values) < length + 1:
        raise ValueError('tokens must hold at least length + 1 = {} tokens, got {}'.format(length + 1, len(values)))

    count = (len(values) - length - 1) // step + 1
    x     = [values[i * step : i * step + length] for i in range(count)]
    y     = [values[i * step + 1 : i * step + length + 1] for i in range(count)]

    return B.to_numpy(B.asarray(x, dtype = 'int64')), B.to_numpy(B.asarray(y, dtype = 'int64'))


def check_token_matrix(name, tokens):
    """ the tokens as a 2-D integer numpy array, or a ValueError naming the argument """

    try:
        array = B.to_numpy(tokens)
    except (TypeError, ValueError) as error:
        raise ValueError('{} is not an array of integers: {}'.format(name, error))

    if not B.dtype(array).startswith(('int', 'uint')):
        raise ValueError('{} must hold integers, got dtype {}'.format(name, B.dtype(array)))

    if B.ndim(array) != 2:
        raise ValueError('{} must be 2-D (rows, tokens), got rank {}'.format(name, B.ndim(array)))

    return array


def seq2seq_pairs(source, target, start_token, pad_token = None):
    """
    Build the input and the labels of a sequence-to-sequence model such as ``Transformer`` from source and target tokens.
    ``source`` of shape ``(N, S)`` and ``target`` of shape ``(N, T)`` are 2-D integer arrays (lists, numpy arrays or backend
    arrays); ``start_token`` is an integer of at least 0. Returns ``(inputs, labels)``, two numpy int64 arrays that do not share
    memory with the arguments: ``inputs`` of shape ``(N, S + T)`` with ``inputs[i] = source[i] ++ [start_token] ++ target[i, :T - 1]``,
    and ``labels`` equal to ``target``. The decoder input is the target shifted right by one token (teacher forcing), so the
    output of the model at position ``t`` is trained to be ``target[:, t]``.

    ``pad_token``: ``None`` (the default) or an integer of at least 0 that pads the sequences on the right. Then ``labels`` is ``target``
    with ``-1`` at every position where the target is the pad token, the label that ``masked_sparse_categorical_crossentropy`` ignores;
    ``inputs`` is as without it (the pad tokens stay in the decoder input). Padding is on the right only: a target row with a real token
    after a pad token raises ``ValueError``, and so does ``start_token`` equal to ``pad_token``.
    """

    if isinstance(start_token, bool) or not isinstance(start_token, numbers.Integral) or start_token < 0:
        raise ValueError('start_token must be an integer of at least 0, got {!r}'.format(start_token))

    if pad_token is not None:
        if isinstance(pad_token, bool) or not isinstance(pad_token, numbers.Integral) or pad_token < 0:
            raise ValueError('pad_token must be None or an integer of at least 0, got {!r}'.format(pad_token))

        if int(pad_token) == int(start_token):
            raise ValueError('start_token must differ from pad_token, got {} for both'.format(int(start_token)))

    source_rows = check_token_matrix('source', source)
    target_rows = check_token_matrix('target', target)

    if B.shape(source_rows)[0] != B.shape(target_rows)[0]:
        raise ValueError('source and target must have the same number of rows, got {} for source and {} for target'.format(
                          B.shape(source_rows)[0], B.shape(target_rows)[0]))

    if B.shape(target_rows)[1] < 1:
        raise ValueError('target must have at least one column, got shape {}'.format(B.shape(target_rows)))

    rows   = B.shape(source_rows)[0]
    labels = B.asarray(target_rows, dtype = 'int64')
    start  = B.full((rows, 1), int(start_token), dtype = 'int64')
    inputs = B.concatenate([B.asarray(source_rows, dtype = 'int64'), start, labels[:, :-1]], axis = 1)

    if pad_token is not None:
        is_pad = labels == int(pad_token)

        # a real token after a pad token: the running count of pad tokens up to a position is non-zero while the position is not a pad token
        seen = B.cumsum(B.astype(is_pad, 'int64'), axis = 1)
        if bool(B.any((seen > 0) & (labels != int(pad_token)))):
            raise ValueError('target must be padded on the right: a row has a real token after a pad token ({})'.format(int(pad_token)))

        labels = B.where(is_pad, B.full(B.shape(labels), -1, dtype = 'int64'), labels)

    return B.to_numpy(inputs), B.to_numpy(B.copy(labels))


def real_loss(name, value):
    """ the value as a Python float, or a ValueError naming the argument (a 0-d backend array counts as a number) """

    if hasattr(value, 'shape') and len(value.shape) == 0:
        value = B.tolist(value)

    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise ValueError('{} must be a real number, got {!r}'.format(name, value))

    if value != value: # nan (math.isnan overflows on a huge integer)
        raise ValueError('{} must not be nan'.format(name))

    return value


def perplexity(loss, length = 1):
    """
    Perplexity of a loss that was summed over ``length`` tokens: ``exp(loss / length)``, the exponential of the loss per
    token. ``loss`` is a real number, or a list or tuple of them (a list is returned); ``length`` is an integer of at
    least 1. A perplexity of k is the uncertainty of a fair choice among k characters. A result too large for a float is ``inf``.
    """

    if isinstance(length, bool) or not isinstance(length, numbers.Integral) or length < 1:
        raise ValueError('length must be an integer of at least 1, got {!r}'.format(length))

    length = int(length)

    if isinstance(loss, (list, tuple)):
        values = [real_loss('loss', value) for value in loss]
    else:
        values = [real_loss('loss', loss)]

    results = []
    for value in values:
        try:
            results.append(math.exp(value / length))
        except OverflowError: # value / length or the exponential is too large for a float
            results.append(math.inf if value > 0 else 0.0)

    return results if isinstance(loss, (list, tuple)) else results[0]
