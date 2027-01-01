"""The optional ocean ice hint must not hash the same mapping twice."""
import os
from types import SimpleNamespace

import numpy as np
import pytest

from gpuwm.ingest import prepared_cache as cache, prepared_store as store, prepared_writer


def _case(path, monkeypatch):
    key = "met/XICE"
    ice = np.array([[.4, .2], [0., 0.]], dtype=np.float32)
    np.save(path / "ice.npy", ice)
    spec = {"file": "ice.npy", "nbytes": ice.nbytes, "dtype": str(ice.dtype),
            "shape": list(ice.shape), "sha256": cache._array_sha256(ice)}
    reads = []

    def read_array(name):
        reads.append(name)
        return cache.read_manifest_array(path, name, spec)

    reader = SimpleNamespace(path=path, arrays={key: spec}, read_array=read_array)
    # Exercise the ordinary checked-read fallback even without a native hasher.
    monkeypatch.setattr(prepared_writer, "native_hasher", lambda: None)
    payload = store._CachePayload(reader, verify=False)
    options = dict(reader=reader, cache_payload=payload,
                   cfg=SimpleNamespace(seaice_prognostic=True, sf_surface_physics=3),
                   static={"LU_INDEX": np.array([[21, 17], [17, 17]])},
                   landuse_attrs={"ISLAKE": 21})
    return payload, reads, options


def test_ice_hint_uses_only_previously_verified_plane(tmp_path, monkeypatch):
    payload, reads, options = _case(tmp_path, monkeypatch)
    ice = payload.verified_array("met/XICE")
    assert reads == ["met/XICE"]
    assert store._domain_ocean_ice_likely(tmp_path, options)
    options["static"]["LU_INDEX"][0, 1] = 21
    assert not store._domain_ocean_ice_likely(tmp_path, options)
    assert reads == ["met/XICE"]
    assert not ice.flags.writeable


def test_ice_hint_falls_back_for_another_reader(tmp_path, monkeypatch):
    payload, reads, options = _case(tmp_path, monkeypatch)
    payload.verified_array("met/XICE")
    options["reader"] = SimpleNamespace(read_array=lambda key: np.zeros((2, 2)))
    assert not store._domain_ocean_ice_likely(tmp_path, options)
    assert reads == ["met/XICE"]


def test_replacement_ice_hint_leaves_checked_load_to_refuse(tmp_path, monkeypatch):
    payload, _, options = _case(tmp_path, monkeypatch)
    payload.verified_array("met/XICE")
    np.save(tmp_path / "new.npy", np.ones((2, 2), dtype=np.float32))
    if os.name == "nt":
        pytest.skip("Windows does not replace a file that is mapped")
    (tmp_path / "new.npy").replace(tmp_path / "ice.npy")
    # An unavailable hint is False. The real load must still fail closed.
    assert not store._domain_ocean_ice_likely(tmp_path, options)
    with pytest.raises(cache.PreparedCacheCorruptError, match="changed"):
        payload.verified_array("met/XICE")
