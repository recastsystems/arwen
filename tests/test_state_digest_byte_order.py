"""The canonical digest refuses foreign byte order, not an explicitly native one.

WOOF 1.1.0's dry bake (2026-10-19): every hex global forecast stopped at its final digest because
'atmosphere/saved/vertical_velocity' arrived as dtype '<f4' (a NetCDF read), which is this machine's order
on x86 but was refused because its byteorder character is '<' rather than '='.
"""
import sys

import numpy as np
import pytest

from gpuwm import state_digest


def test_an_explicit_native_order_is_accepted():
    native = "<" if sys.byteorder == "little" else ">"
    value = np.arange(6, dtype=f"{native}f4")
    assert state_digest._canonical_host("atmosphere/saved/vertical_velocity", value).dtype == np.float32


def test_a_foreign_order_is_still_refused():
    foreign = ">" if sys.byteorder == "little" else "<"
    with pytest.raises(ValueError, match="byte order"):
        state_digest._canonical_host("x", np.arange(6, dtype=f"{foreign}f4"))


def test_a_field_with_padded_rows_hashes_as_the_same_numbers_side_by_side(monkeypatch):
    """The host store of a run in tiles pads its rows; NumPy copied each field into one piece before it was hashed."""
    import hashlib
    import json

    rng, dense, padded, expected = np.random.default_rng(5), {}, {}, None
    for name, shape, dtype in (("state/thp", (3, 70, 130), "f4"), ("state/mup", (70, 130), "f8"), ("fields/kind", (9, 11), "i4"),
                               ("fields/flag", (5, 9, 33), "?"), ("z/one", (1, 8), "f4"), ("z/none", (0, 4), "f4")):
        value = (rng.random(shape) * 9).astype(dtype)
        whole = np.zeros((*shape[:-1], shape[-1] + 6), dtype)
        whole[..., :shape[-1]] = value
        dense[name], padded[name] = value, whole[..., :shape[-1]]
    dense["z/turned"] = padded["z/turned"] = rng.random((40, 30, 20)).transpose(2, 0, 1)
    dense["z/number"] = padded["z/number"] = np.float32(2.5)
    scalars = {"elapsed": 1.5}
    expected = hashlib.sha256(b"gpuwm-canonical-state-v2:full\0" + state_digest._canonical_scalar_bytes(scalars))
    for name in sorted(dense):
        value = np.ascontiguousarray(dense[name])
        head = json.dumps([name, str(value.dtype), list(value.shape)], separators=(",", ":")).encode()
        expected.update(len(head).to_bytes(8, "little") + head + value.tobytes())
    monkeypatch.setattr(np, "ascontiguousarray", lambda a, *k, **m: pytest.fail("a padded field was copied")
                        if getattr(a, "ndim", 0) and a.strides[-1] == a.itemsize and not a.flags.c_contiguous else np.require(a, requirements="C"))
    first, second = (state_digest._canonical_digest_document(given, scalars, "full") for given in (dense, padded))
    assert first == second and first["sha256"] == expected.hexdigest() and first["array_count"] == len(dense)
