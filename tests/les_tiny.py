"""Deterministic binary32 fixtures for LES kernel comparisons.

Use tiny_words(shape, salt) for host words. fill_tiny(array, salt)
overwrites a host or device float32 array and preserves both zero signs.
"""
import numpy as np


def tiny_words(shape, salt=0):
    rng = np.random.default_rng(31097 + salt)
    size = int(np.prod(shape))
    words = rng.integers(1, 0x800000, size=size, dtype="u4")
    # Zeros, both sides of half-min-normal (where doubling could make
    # a normal), and the two lowest normal binades.
    edge = np.array([0, 1, 2, 0x3fffff, 0x400000, 0x400001, 0x7ffffe,
                     0x7fffff, 0x800000, 0x800001, 0xffffff, 0x1000000,
                     0x1000001, 0x17fffff], dtype="u4")
    words[::3] = np.resize(edge, words[::3].shape)
    # Pair every threshold with its opposite sign at the adjacent index.
    words[1::3] = np.resize(edge, words[1::3].shape)
    words[1::2] |= np.uint32(0x80000000)
    rng.shuffle(words)
    return words.reshape(shape)


def fill_tiny(a, salt=0):
    if a.dtype != np.float32:
        raise TypeError("the LES fixture needs a binary32 destination")
    words = tiny_words(a.shape, salt)
    if isinstance(a, np.ndarray):
        a.view(np.uint32)[...] = words
    else:
        import cupy as cp
        a.view(cp.uint32)[...] = cp.asarray(words)
