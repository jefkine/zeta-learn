# witness: (True, 50, 10)
def top_k_count(has_top_k: bool, top_k: int, vocab_size: int) -> int:
    if not has_top_k:
        return vocab_size
    if top_k <= vocab_size:
        return top_k
    return vocab_size - 1
