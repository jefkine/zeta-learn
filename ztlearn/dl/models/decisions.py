# -*- coding: utf-8 -*-

# the two integer decisions of GPT.generate, as pure functions (no imports, no loops)

def context_start(length: int, max_length: int) -> int:
    """ index of the first token of the context window: 0 while the sequence fits, else length - max_length """

    if length <= max_length:
        return 0

    return length - max_length


def top_k_count(has_top_k: bool, top_k: int, vocab_size: int) -> int:
    """ number of candidates kept: vocab_size without top-k, else the smaller of top_k and vocab_size """

    if not has_top_k:
        return vocab_size

    if top_k > vocab_size:
        return vocab_size

    return top_k
