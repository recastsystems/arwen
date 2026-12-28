"""One private cache hash from staging to head, independent reader checks."""
import hashlib
from types import SimpleNamespace

import numpy as np
import pytest


def test_direct_static_digest_and_reader_check(tmp_path, monkeypatch):
    from gpuwm import era5_direct as direct, native_wrf_contract as contract
    from gpuwm.static.lambert import LambertGrid

    grid = LambertGrid(ref_lat=35., ref_lon=-97., truelat1=30., truelat2=60.,
                       stand_lon=-97., dx=12000., dy=12000., e_we=5, e_sn=4)
    cfg = SimpleNamespace(nx=4, ny=3, nz=2, dx=12000., dy=12000.)
    path = tmp_path / "native-static.npz"
    doc = tmp_path / "geometry.json"
    calls = []
    digest = contract._sha256

    def counted(file):
        calls.append(file)
        return digest(file)

    monkeypatch.setattr(contract, "_sha256", counted)
    monkeypatch.setattr(direct, "_sha256", counted)
    direct._write_static_cache(path, {"HGT_M": np.arange(12.).reshape(3, 4)})
    receipt = direct._write_geometry_receipt(doc, grid, cfg, path)
    identity = direct._staged_static_sha256(path, receipt)
    data = path.read_bytes()
    assert identity == hashlib.sha256(data).hexdigest()
    assert calls == [path]
    assert contract.verify_native_static_receipt(doc, path, grid, cfg) == receipt
    path.write_bytes(bytes([data[0] ^ 1]) + data[1:])
    with pytest.raises(ValueError, match="does not bind"):
        contract.verify_native_static_receipt(doc, path, grid, cfg)


def test_private_archive_matches_serial_and_is_removed_on_real_failure(tmp_path):
    from gpuwm import era5_direct as direct
    from gpuwm.ingest.static_archive import archive_scope, start_archive, place_archive

    grid_args = dict(ref_lat=35., ref_lon=-97., truelat1=30., truelat2=60.,
                     stand_lon=-97., dx=12000., dy=12000., e_we=5, e_sn=4)
    from gpuwm.static.lambert import LambertGrid
    grid = LambertGrid(**grid_args)
    cfg = SimpleNamespace(nx=4, ny=3, nz=2, dx=12000., dy=12000.)
    fields = {"HGT_M": np.arange(12.).reshape(3, 4),
              "LANDMASK": np.ones((3, 4))}
    base = tmp_path / "reference"
    target = tmp_path / "staged"
    target.mkdir()
    cache = target / "native-static.npz"
    geometry = target / "geometry-receipt.json"
    direct._write_static_cache(base / cache.name, fields)
    direct._write_geometry_receipt(base / geometry.name, grid, cfg, base / cache.name)
    one = SimpleNamespace(host_step_workers=1)
    two = SimpleNamespace(host_step_workers=2)
    with archive_scope():
        assert start_archive(target, fields, grid, cfg, one) is None
        pending = start_archive(target, fields, grid, cfg, two)
        assert pending is not None and list(target.iterdir()) == []
        receipt = place_archive(pending, cache, geometry)
    assert cache.read_bytes() == (base / cache.name).read_bytes()
    assert geometry.read_bytes() == (base / geometry.name).read_bytes()
    assert receipt["cache"]["sha256"] == hashlib.sha256(cache.read_bytes()).hexdigest()
    with pytest.raises(RuntimeError, match="initialization failed"):
        with archive_scope():
            pending = start_archive(target, fields, grid, cfg, two)
            raise RuntimeError("initialization failed")
    assert pending[0].done()
    assert not list(tmp_path.glob(".s-*"))


def test_failed_archive_never_places_partial_results(tmp_path):
    from gpuwm.ingest.static_archive import archive_scope, start_archive, place_archive

    with pytest.raises(ValueError, match="not finite"):
        with archive_scope():
            pending = start_archive(tmp_path / "out", {"HGT_M": np.array([np.nan])},
                                    None, None, SimpleNamespace(host_step_workers=2))
            place_archive(pending, tmp_path / "cache", tmp_path / "geometry")
    assert not list(tmp_path.iterdir())
