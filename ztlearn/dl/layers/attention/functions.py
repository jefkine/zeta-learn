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
