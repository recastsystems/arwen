"""The owning window must retire both Noah carrier checks before publication."""
from types import SimpleNamespace

import numpy as np
import pytest

from gpuwm.core import radiation_carriers as carriers
from tilestream.surface_flags import TileSurfaceFlags


def _contract():
    obj = carriers.CarrierContract()
    for name in ("glw", "swdown"):
        obj.declare(name, source=carriers.CARRIER_SOURCE_RADIATION_SCHEME, model_time=0)
    return obj


def _check(contract, fields, now=12):
    contract.check_before_consumption(
        sf_surface_physics=2, fields=fields, model_time=now,
        radiation_interval_seconds=60, timestep_seconds=1.2)


def _fields(xp):
    return {key: xp.full((7, 13), value, xp.float32) for key, value in (
        ("glw", 300), ("swdown", 800), ("xland", 1), ("xice", 0))}


def _fake(count):
    words = np.full(count, 0xdeadbeef, np.uint32)
    event = SimpleNamespace(record=lambda: None, synchronize=lambda: None)
    return TileSurfaceFlags(np, words, words, event)


def _plant(xp, flags, tmp_path, count, bad_tile, name):
    contract = _contract()
    fields = _fields(xp)
    fields[name][3, 7] = xp.nan
    with pytest.raises(carriers.CarrierContractError) as eager:
        _check(contract, fields)
    ran = []
    with pytest.raises(carriers.CarrierContractError) as observed:
        for step in (10, 11):
            for tile in range(count):
                fields = _fields(xp)
                if tile == bad_tile:
                    fields[name][3, 7] = xp.nan
                with flags.checking(tile, step):
                    _check(contract, fields)
                    assert flags.pending
                    ran.append(tile)
                    # Later writes may not erase an earlier failure.
                    fields[name].fill(xp.float32(0))
            (tmp_path / f"history-{step}").touch()
            (tmp_path / f"checkpoint-{step}").touch()
    assert str(observed.value) == str(eager.value)
    assert (observed.value.failed_tile, observed.value.failed_step) == (bad_tile, 10)
    assert ran == list(range(bad_tile + 1))
    assert not list(tmp_path.iterdir())
    assert not flags.pending and carriers._surface_ticket.get() is None


@pytest.mark.parametrize("count", [4, 6])
@pytest.mark.parametrize("name", ["glw", "swdown"])
@pytest.mark.parametrize("where", [0, 2, -1])
def test_host_refusal(tmp_path, count, name, where):
    _plant(np, _fake(count), tmp_path, count, where % count, name)


@pytest.mark.gpu
@pytest.mark.parametrize("count", [4, 6])
def test_mapped_refusal(tmp_path, count):
    import cupy as cp
    with cp.cuda.Stream(non_blocking=True):
        flags = TileSurfaceFlags.create(count)
        assert flags is not None
        for tile in (0, count // 2, count - 1):
            for name in ("glw", "swdown"):
                _plant(cp, flags, tmp_path, count, tile, name)


def test_water_ice_and_first_failure():
    flags = _fake(3)
    fields = _fields(np)
    fields["glw"][0, 0] = np.nan
    fields["swdown"][0, 1] = np.inf
    fields["xland"].fill(2)
    contract = _contract()
    with flags.checking(0, 1):
        _check(contract, fields)
        assert flags.pending
    fields["xice"][1, 1] = np.float32(1.e-10)
    with pytest.raises(carriers.CarrierContractError) as eager:
        _check(contract, fields)
    with pytest.raises(carriers.CarrierContractError) as actual:
        with flags.checking(1, 2):
            _check(contract, fields)
            raise ValueError("later failure")
    assert str(actual.value) == str(eager.value)
    with flags.checking(2, 3):
        with pytest.raises(carriers.CarrierContractError) as fallback:
            _check(contract, fields, 300)
        assert not flags.pending
        assert str(fallback.value) == str(eager.value).replace("second 12.", "second 300.")


def test_unsourced_water_keeps_original_policy():
    flags = _fake(1)
    fields = _fields(np)
    fields["xland"].fill(2)
    with flags.checking(0, 1):
        _check(carriers.CarrierContract(), fields)
        assert not flags.pending
