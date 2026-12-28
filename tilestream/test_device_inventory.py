"""The ordinary-sweep transfer mask must not reinterpret any float as +0."""

import pytest


@pytest.mark.gpu
@pytest.mark.parametrize("word,eligible", [(0, True), (0x80000000, False), (1, False)])
def test_device_held_zero_prefixes_are_checked_as_bits(word, eligible):
    import cupy as cp
    from tilestream.physics_inventory import _all_zero_words

    with cp.cuda.Stream(non_blocking=True):
        long = cp.zeros((3, 6, 9), cp.float32)
        short = long.reshape(-1)[:144].reshape(3, 6, 8)
        long.view("u4")[-1, -1, -1] = word
        fields = dict(short=short, long=long)
        assert _all_zero_words(fields, ("short", "long")) is eligible
        assert _all_zero_words(fields, ("short",))
        assert not _all_zero_words(fields, ("short", "absent"))
        assert not _all_zero_words(dict(v=long[..., 1:]), ("v",))
