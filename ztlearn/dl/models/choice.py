# -*- coding: utf-8 -*-

from ztlearn import backend as B
from .decisions import top_k_count

# the choice of one token from the logits of a step, as made by GPT.generate (same arithmetic, written for a model that is not a GPT)


def greedy_token(logits):
    """ per row, the index of the largest logit, the first one on a tie """

    return B.argsort(logits, axis = 1, descending = True)[:, 0]


def sample_token(logits, temperature, top_k, vocab_size):
    """ per row, one index drawn with the softmax of (logits / temperature) over the logits that are at least the k-th largest """

    return sample_kept(logits, temperature, top_k_count(top_k is not None, top_k if top_k is not None else 0, vocab_size))


def sample_kept(logits, temperature, count):
    """ as sample_token, given the number of kept logits (an int in [1, vocab size], as top_k_count returns it) """

    order     = B.argsort(logits, axis = 1, descending = True)
    threshold = B.take_along_axis(logits, order[:, count - 1:count], axis = 1)
    scaled    = (logits - B.max(logits, axis = 1, keepdims = True)) / temperature
    weights   = B.where(logits >= threshold, B.exp(scaled), 0.0)
    probs     = weights / B.sum(weights, axis = 1, keepdims = True)
    cdf       = B.cumsum(probs, axis = 1)
    draw      = B.uniform(0.0, 1.0, (B.shape(logits)[0], 1), dtype = B.dtype(logits)) * cdf[:, -1:]
    above     = B.astype(cdf > draw, 'int64')
    first     = B.argmax(above, axis = 1)

    # a draw that rounds up to the total finds no cdf above it: take the most probable token then
    return B.where(B.max(above, axis = 1) > 0, first, B.argmax(probs, axis = 1))
