# -*- coding: utf-8 -*-

from ztlearn import backend as B

from .data_utils import one_hot

#-----------------------------------------------------------------------------#
#                     GENERATE SYNTHETIC SEQUENCES DATA                       #
#-----------------------------------------------------------------------------#

def gen_mult_sequence_xtyt(nums, cols = 10, factor = 10, tensor_dtype = int):
    assert factor >= cols, 'factor should be more than or equal to cols'
    lookup = cols * factor

    x_rows, y_rows = [], []
    for i in range(nums):
        start = B.randint(1, cols)
        seq   = B.arange(start, (start*cols)+1, start)
        x_row = B.astype(one_hot(seq, lookup), tensor_dtype)
        x_rows.append(x_row)
        y_rows.append(B.roll(x_row, -1, axis = 0))

    x = B.stack(x_rows) if nums > 0 else B.astype(B.zeros([nums, cols, lookup]), tensor_dtype)
    y = B.stack(y_rows) if nums > 0 else B.astype(B.zeros([nums, cols, lookup]), tensor_dtype)

    y = B.index_update(y, (slice(None), -1, 1), 1)

    return x, y, lookup

def gen_mult_sequence_xtym(nums, cols = 10, factor = 10, tensor_dtype = int):
    assert factor >= cols, 'factor should be more than or equal to cols'
    lookup = cols * factor
    cols_p = cols - 1

    x_rows = []
    for i in range(nums):
        start = B.randint(1, cols)
        seq   = B.arange(start, (start*cols)+1, start)
        x_rows.append(B.astype(one_hot(seq, lookup), tensor_dtype))

    x = B.stack(x_rows) if nums > 0 else B.astype(B.zeros([nums, cols, lookup]), tensor_dtype)

    x_p = x[:, :-1, :]
    y   = B.astype(x[:, cols_p, :], int)

    return x_p, y, lookup
