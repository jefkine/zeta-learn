# -*- coding: utf-8 -*-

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
