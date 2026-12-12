# -*- coding: utf-8 -*-

from ztlearn import backend as B


def _value_of(x):
    """ the backend array of a Variable, any other argument unchanged """
    return x.value if isinstance(x, Variable) else x


class Variable(object):

    """
    **Variable**

    A backend array that the tape can differentiate. Arithmetic with ``+ - * / @ **``
    (also with plain arrays and numbers on either side), unary minus and read indexing
    give a Variable. Comparisons give plain boolean arrays.

    Args:
        value (array): the backend array that the Variable holds

    Attributes:
        value: the backend array
        grad : None until ``backward`` sets it to a plain array shaped like ``value``
    """

    # a numpy array defers to the reflected operator of a Variable instead of building an object array
    __array_ufunc__ = None
    __hash__        = object.__hash__
    __slots__       = ('value', 'grad', '_node', '_record')

    def __init__(self, value):
        self.value   = B.asarray(_value_of(value))
        self.grad    = None
        self._node   = None  # (traced arguments, vector-Jacobian product, argument names), set while a record is open
        self._record = None  # the record that holds this Variable on its tape

    @property
    def shape(self):
        return B.shape(self.value)

    @property
    def ndim(self):
        return B.ndim(self.value)

    @property
    def T(self):
        return B.transpose(self)

    def __repr__(self):
        return 'Variable(shape = {}, dtype = {})'.format(self.shape, B.dtype(self.value))

    def __len__(self):
        return self.shape[0]

    # arithmetic
    def __add__(self, other):
        return B.add(self, other)

    def __radd__(self, other):
        return B.add(other, self)

    def __sub__(self, other):
        return B.subtract(self, other)

    def __rsub__(self, other):
        return B.subtract(other, self)

    def __mul__(self, other):
        return B.multiply(self, other)

    def __rmul__(self, other):
        return B.multiply(other, self)

    def __truediv__(self, other):
        return B.divide(self, other)

    def __rtruediv__(self, other):
        return B.divide(other, self)

    def __pow__(self, other):
        return B.power(self, other)

    def __rpow__(self, other):
        return B.power(other, self)

    def __matmul__(self, other):
        return B.matmul(self, other)

    def __rmatmul__(self, other):
        return B.matmul(other, self)

    def __neg__(self):
        return B.multiply(self, -1.0)

    # comparisons give plain boolean arrays
    def __lt__(self, other):
        return self.value < _value_of(other)

    def __le__(self, other):
        return self.value <= _value_of(other)

    def __gt__(self, other):
        return self.value > _value_of(other)

    def __ge__(self, other):
        return self.value >= _value_of(other)

    def __eq__(self, other):
        return self.value == _value_of(other)

    def __ne__(self, other):
        return self.value != _value_of(other)

    # a traced value is not a Python number
    def __float__(self):
        raise TypeError('a Variable cannot be converted with float(); read .value')

    def __int__(self):
        raise TypeError('a Variable cannot be converted with int(); read .value')

    def __bool__(self):
        raise TypeError('the truth value of a Variable is not defined; read .value')

    def __getitem__(self, index):
        from .dispatch import getitem
        return getitem(self, index)
