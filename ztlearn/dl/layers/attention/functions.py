# -*- coding: utf-8 -*-

from ztlearn import backend as B


def swap_last_axes(x):
    """ x with its last two axes exchanged """

    num_axes = len(x.shape)
    return B.transpose(x, tuple(range(num_axes - 2)) + (num_axes - 1, num_axes - 2))


def causal_mask(length, dtype):
    """ a (length, length) array of ones on and below the diagonal and zeros above it: entry (i, j) is 1 when j <= i """

    return B.detach(B.tril(B.ones((length, length), dtype = dtype)))


def masked_softmax(scores, mask = None):
    """
    Softmax over the last axis of scores taken over the positions where mask is not zero (every position when
    mask is None). A masked position gets the weight 0 exactly. The row maximum that is taken out for stability
    is a constant (no gradient flows through it) and is found over the allowed positions only; the masked scores
    are replaced by 0 before the exponential, so no infinite value is formed.
    """

    if mask is None:
        shift   = B.detach(B.max(B.detach(scores), axis = -1, keepdims = True))
        weights = B.exp(scores - shift)
        return weights / B.sum(weights, axis = -1, keepdims = True)

    plain   = B.detach(scores)
    lowest  = B.min(plain)
    shift   = B.detach(B.max(B.where(mask, plain, lowest), axis = -1, keepdims = True))
    shifted = B.where(mask, scores - shift, B.zeros_like(shift))
    weights = B.exp(shifted) * mask

    return weights / B.sum(weights, axis = -1, keepdims = True)


def attend(query, key, value, mask = None):
    """ scaled dot-product attention on arrays (..., T, d): returns the output A V and the weights A = masked softmax(Q K^T / sqrt(d)) """

    scores  = B.matmul(query, swap_last_axes(key)) * scale_of(query)
    weights = masked_softmax(scores, mask)

    return B.matmul(weights, value), weights


def attend_backward(grad, query, key, value, weights):
    """ gradients (dQ, dK, dV) of the attention product for the upstream gradient grad of A V, given the weights A of the forward pass """

    scale         = scale_of(query)
    grad_value    = B.matmul(swap_last_axes(weights), grad)
    grad_weights  = B.matmul(grad, swap_last_axes(value))
    grad_scores   = weights * (grad_weights - B.sum(grad_weights * weights, axis = -1, keepdims = True))
    grad_query    = B.matmul(grad_scores, key) * scale
    grad_key      = B.matmul(swap_last_axes(grad_scores), query) * scale

    return grad_query, grad_key, grad_value


def scale_of(query):
    """ 1 / sqrt(d) for the head size d, the last axis of query, as a Python float """

    return float(query.shape[-1]) ** -0.5


def rotary_tables(length, size, dtype):
    """ the (length, size / 2) cosine and sine tables of the angles t * 10000^(-2i / size), computed in float64, detached and cast to dtype """

    half   = size // 2
    rates  = B.asarray([10000.0 ** (-2.0 * i / size) for i in range(half)], dtype = 'float64')
    angles = B.reshape(B.arange(length, dtype = 'float64'), (length, 1)) * B.reshape(rates, (1, half))

    return B.astype(B.detach(B.cos(angles)), dtype), B.astype(B.detach(B.sin(angles)), dtype)


def rotate_pairs(x, cos, sin):
    """ x (..., T, d) with each feature pair (2i, 2i + 1) turned by the angle whose cosine and sine are cos[t, i] and sin[t, i] """

    shape = tuple(x.shape)
    pairs = B.reshape(x, shape[:-1] + (shape[-1] // 2, 2))
    first, second = pairs[..., 0], pairs[..., 1]

    turned = B.stack([first * cos - second * sin, first * sin + second * cos], axis = -1)

    return B.reshape(turned, shape)


def rotate_pairs_back(x, cos, sin):
    """ the inverse of rotate_pairs: the pairs of x turned by the opposite angle """

    shape = tuple(x.shape)
    pairs = B.reshape(x, shape[:-1] + (shape[-1] // 2, 2))
    first, second = pairs[..., 0], pairs[..., 1]

    turned = B.stack([first * cos + second * sin, second * cos - first * sin], axis = -1)

    return B.reshape(turned, shape)
