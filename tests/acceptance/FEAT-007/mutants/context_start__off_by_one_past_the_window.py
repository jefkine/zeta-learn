# witness: (11, 8)
def context_start(length: int, max_length: int) -> int:
    if length <= max_length:
        return 0
    return length - max_length + 1
