"""A met_em, GFS or ERA5 start on a card that has no room for the whole build.

THE BREAKAGE: their preparation left the processors for the card, and only the
mapped route had batches there.  A domain in tiles larger than the card was
refused; one beside another program waited, without an end; and a start that
had waited could not carry on its own checkpoint.
"""
import time
from types import SimpleNamespace

import pytest

from gpuwm.config import RunConfig
from gpuwm.core import device_probe
from gpuwm.ingest import preparation_price as pp
from gpuwm.ingest import preprocess_backend as backend
from gpuwm.ingest.bounded_cuda import BoundedCudaPreprocessBackend

GIB = 1024 ** 3
ROUTES = ("met_em", "gfs", "era5", "experiment-host-store")


def _price(route, nx, ny):
    cfg = RunConfig(nx=nx, ny=ny, nz=50, dx=3000.0, dy=3000.0, ztop=20000.0, dt=15.0, run_seconds=3600.0,
                    mp_physics=8, moist=True, terrain_opt=1)
    source = dict(source_points=1440 * 721, fp64_humidity_transform=True) if route in ("era5", "experiment-host-store") else {}
    return pp.price_preparation(route, [cfg], pp.SourceInventory(levels=37, level_fields=5, surface_planes=23, **source),
                                boundary_intervals=6)


@pytest.fixture
def on_card(monkeypatch):
    """The door's decision on a stand-in card; a sleep that nobody ends is a failure."""
    monkeypatch.setattr("gpuwm.ingest.preparation_workers.host_available_bytes", lambda: 512 * GIB)
    slept = []

    def sleep(seconds):
        slept.append(seconds)
        if len(slept) > 5000:
            pytest.fail("the preparation waits without an end")

    monkeypatch.setattr(time, "sleep", sleep)
    monkeypatch.setattr(time, "monotonic", lambda: float(len(slept)))

    def admit(price, free, total):
        monkeypatch.setattr(device_probe, "_card_in_use", lambda device: None)   # a stand-in card: no word from the real one
        monkeypatch.setattr(device_probe, "device_memory_probe_subprocess",
                            lambda **_: dict(free_bytes=int(free * GIB), total_bytes=int(total * GIB)))
        whole = object.__new__(backend.CudaPreprocessBackend)
        whole.selection, whole._vertical_routes, whole.host_workers = {"requested": "auto", "backend": "cuda"}, [], 1
        return backend.admit_preparation(whole, price)

    return SimpleNamespace(admit=admit, slept=slept)


@pytest.mark.parametrize("route", ROUTES)
def test_a_domain_larger_than_the_card_is_prepared_in_batches(route, on_card):
    price, card = _price(route, 1500, 1100), 6 if route == "experiment-host-store" else 16
    assert price.need_bytes > card * GIB
    chosen = on_card.admit(price, card - 1, card)
    assert isinstance(chosen, BoundedCudaPreprocessBackend)
    assert chosen.selection["device_fit"]["need_bytes"] < 2 * GIB
    assert on_card.slept == []


@pytest.mark.parametrize("route", ROUTES)
def test_a_card_another_program_fills_is_not_waited_for(route, on_card):
    price = _price(route, 500, 500)
    assert 2 * GIB < price.need_bytes < 15 * GIB
    chosen = on_card.admit(price, 2, 16)
    assert isinstance(chosen, BoundedCudaPreprocessBackend) and on_card.slept == []
    # With the room there, the whole build stays on the card.
    assert not isinstance(on_card.admit(price, 15, 16), BoundedCudaPreprocessBackend)


@pytest.mark.parametrize("route", ROUTES)
def test_the_wait_ends_with_one_line_that_says_what_to_do(route, on_card, monkeypatch):
    monkeypatch.setattr(backend, "_card_holders", lambda: "other (process 77) 14.9 GiB")
    with pytest.raises(backend.PreparationDeviceRefused) as ended:
        on_card.admit(_price(route, 500, 500), 0.5, 16)
    line = str(ended.value)
    assert len(on_card.slept) == backend.PREPARATION_WAIT_SECONDS
    assert "0.5 GiB free of 16.0 GiB and the preparation needs 1." in line and "(waited 600 s)" in line
    assert "other (process 77) 14.9 GiB" in line and "GPUWM_PREP_WAIT_SECONDS" in line
    assert "\n" not in line
    # gpuwm run --met-em does not take --preprocess-backend.
    assert ("--preprocess-backend cpu" in line) == (route != "met_em")
    # gpuwm run shows the start of a refusal only, and that cut the advice off.
    from gpuwm import supervisor
    shown = f"PreparationDeviceRefused: {line}"[:supervisor._CAPSULE_HEADLINE_CAP - 3]
    assert "End the program that holds it" in shown and "try again later" in shown
    assert ("--preprocess-backend cpu" in shown) == (route != "met_em")


def test_the_longest_wait_can_be_set(on_card, monkeypatch):
    monkeypatch.setattr(backend, "_card_holders", lambda: "")
    monkeypatch.setenv("GPUWM_PREP_WAIT_SECONDS", "3")
    with pytest.raises(backend.PreparationDeviceRefused, match="End the program that holds it"):
        on_card.admit(_price("met_em", 500, 500), 0.5, 16)
    assert len(on_card.slept) == 3
    for wrong in ("soon", "-1", "inf", "nan"):
        monkeypatch.setenv("GPUWM_PREP_WAIT_SECONDS", wrong)
        with pytest.raises(ValueError, match="number of seconds"):
            backend.preparation_wait_seconds()


def test_the_programs_on_the_card_are_named_largest_first(monkeypatch):
    listed = "11, 512, /usr/bin/small\n12, 9216, C:\\games\\big.exe\n13, [N/A], /usr/bin/unread\n"
    monkeypatch.setattr(backend.subprocess, "run", lambda *_, **__: SimpleNamespace(stdout=listed))
    assert backend._card_holders() == "big.exe (process 12) 9.0 GiB, small (process 11) 0.5 GiB"

    def absent(*_, **__):
        raise FileNotFoundError("nvidia-smi")

    monkeypatch.setattr(backend.subprocess, "run", absent)
    assert backend._card_holders() == ""


def test_a_start_that_waited_is_the_same_preparation():
    """A checkpoint binds the selection: how long the card was full is not part of the forecast."""
    chosen = {"requested": "auto", "backend": "cuda", "reason": "certified"}
    waited = dict(chosen, device_wait_seconds=12.5, initial_device_load={"free_bytes": 0},
                  chunking={"chunk_cells": 7}, host_fit={"fits": True})
    assert backend.preprocess_selection_identity(waited) == backend.preprocess_selection_identity(chosen)
    # A start sealed before this was known holds the wait in its identity and is still read.
    receipt = {"schema": "s", "backend": "cuda", "selection": waited}
    sealed = {"schema": "s", "backend": "cuda", "selection": {
        "requested": "auto", "backend": "cuda", "device_wait_seconds": 12.5, "initial_device_load": {"free_bytes": 0}}}
    assert backend.preprocess_identity_matches(sealed, receipt)
    assert not backend.preprocess_identity_matches(dict(sealed, backend="cpu"), receipt)
