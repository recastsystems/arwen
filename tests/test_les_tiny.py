import numpy as np
import pytest

from les_tiny import fill_tiny, tiny_words


def test_signed_tiny_words():
    a = np.empty((9, 23, 39), "f4")
    fill_tiny(a, 7)
    v = a.view("u4")
    np.testing.assert_array_equal(v, tiny_words(a.shape, 7))
    assert not np.array_equal(v, tiny_words(a.shape, 8))
    for value in (0, 1, 0x3fffff, 0x400000, 0x400001, 0x7fffff,
                  0x800000, 0x800001, 0x1000001):
        assert (v == value).any()
        assert (v == (0x80000000 | value)).any()
    with pytest.raises(TypeError):
        fill_tiny(np.empty((3, 2), "f8"))
