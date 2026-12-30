"""One admission question, priced the same way at every run door.

Sharing a GPU is a VRAM question, and the answer is the run's priced
reservation measured against the memory the device reports free
(:func:`gpuwm.supervisor.shared_gpu_admission`).  A door that asks that
function WITHOUT a reservation can no longer refuse anything: it returns
``admitted-unpriced-run``.  So for one card, one co-tenant and one
configuration, an unpriced door says yes exactly where the supervisor says
no, which is the same configuration answered two ways.

These are the doors that must agree, checked one by one and then as a
class, because six of them were left unpriced when the first two were
fixed:

* the multi-run worker and its check worker (plan review itself),
* the ``--met-em`` and ``--wrfinput`` run doors,
* the dedicated 500 m runner's allocation gate,
* the dual-run queue's politeness gate, whose exit-1 branch this made
  unreachable so that it always printed CLEAR and started an arm onto a
  card it should have waited out.
"""

from __future__ import annotations

import ast
import importlib.util
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
GATE_PATH = (REPOSITORY_ROOT / "tools" / "gf_real74_dual" / "gpu_free_gate.py")


class _NullLock:
    """Stand in for the UUID file lock without touching the filesystem."""

    def __init__(self, *_args, **_kwargs):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        return False


def _price_recorder(seen: dict, value):
    """Record what a door priced, and hand it back one fixed number.

    ``source`` is the forcing source a door that knows it prices with
    (:func:`gpuwm.supervisor.priced_reservation_bytes`).
    """

    def price(configuration, *, source=None, **flags):
        seen["priced"] = configuration
        seen["source"] = source
        seen["flags"] = flags
        return value

    return price


def _stub_multi_run(monkeypatch, multi_run, seen, uuid, price):
    # Worker admission scenarios stay independent of the local card.
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", uuid)
    monkeypatch.setattr(multi_run, "GPUFileLock", _NullLock)
    monkeypatch.setattr(multi_run, "priced_reservation_bytes",
                        _price_recorder(seen, price))
    monkeypatch.setattr(multi_run, "preflight_exclusive_gpu",
                        lambda uuid, **kwargs: seen.update(preflight=kwargs))
    monkeypatch.setattr(multi_run.importlib, "import_module",
                        lambda name: SimpleNamespace(main=lambda arguments: 0))


def _stub_supervisor(monkeypatch, supervisor, seen, price):
    # Both resolved-input doors use the same card and subprocess stand-ins.
    # A CPU-only suite hides real cards. This scenario supplies a fake
    # visible card so it exercises pricing rather than hidden-device relaunch.
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-alpha")
    monkeypatch.setattr(supervisor, "select_gpu",
                        lambda uuid: SimpleNamespace(uuid="GPU-alpha"))
    monkeypatch.setattr(supervisor, "GPUFileLock", _NullLock)
    monkeypatch.setattr(supervisor, "priced_reservation_bytes",
                        _price_recorder(seen, price))
    monkeypatch.setattr(supervisor, "preflight_exclusive_gpu",
                        lambda uuid, **kwargs: seen.update(preflight=kwargs))
    monkeypatch.setattr(subprocess, "run",
                        lambda *_args, **_kwargs: SimpleNamespace(returncode=0))


def _gate_module():
    if not GATE_PATH.is_file():
        pytest.skip("this copy of the sources leaves tools/gf_real74_dual out, and with it the gate read here")
    spec = importlib.util.spec_from_file_location(
        "gf_real74_dual_gpu_free_gate", GATE_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_every_run_door_prices_the_card_it_asks_about():
    """No call site may ask the admission question without a reservation.

    An unpriced call cannot raise, so it is not a door at all; it is a
    door that was removed while still looking like one.  This is the
    guard for the class rather than for the six sites that had it.
    """

    unpriced = []
    for area in ("gpuwm", "tools"):
        for path in sorted((REPOSITORY_ROOT / area).rglob("*.py")):
            # Vendored crate sources carry their own helper scripts, which
            # are not this tree's doors and need not parse under this
            # interpreter.
            if any("vendor" in part
                   for part in path.relative_to(REPOSITORY_ROOT).parts):
                continue
            tree = ast.parse(path.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if not isinstance(node, ast.Call):
                    continue
                name = (getattr(node.func, "id", None)
                        or getattr(node.func, "attr", None))
                if name != "preflight_exclusive_gpu":
                    continue
                if not any(keyword.arg == "reservation_bytes"
                           for keyword in node.keywords):
                    unpriced.append(
                        f"{path.relative_to(REPOSITORY_ROOT)}:{node.lineno}")
    assert unpriced == [], (
        "these doors ask the shared-card question with no reservation, so "
        "they can never refuse what gpuwm run refuses: "
        + ", ".join(unpriced))


def test_multi_run_worker_prices_its_admission_from_its_experiment_config(
        tmp_path, monkeypatch):
    from gpuwm import multi_run

    outdir = tmp_path / "out"
    prepared = tmp_path / "prepared"
    prepared.mkdir()
    config = tmp_path / "experiment.toml"
    config.write_text("[experiment]\nname='fixture'\n", encoding="utf-8")

    seen: dict[str, object] = {}
    _stub_multi_run(monkeypatch, multi_run, seen, 'GPU-alpha', 9 * 2 ** 30)

    assert multi_run._locked_module_main(
        gpu_uuid="GPU-alpha",
        module_name="gpuwm.prepared_domain_tree_forecast",
        outdir=outdir,
        inputs=(prepared, config),
        arguments=(
            "--prepared-root", str(prepared),
            "--experiment-config", str(config),
            "--outdir", str(outdir))) == 0
    assert Path(str(seen["priced"])) == config
    assert seen["preflight"]["reservation_bytes"] == 9 * 2 ** 30


def test_multi_run_worker_prices_the_boundary_its_forecast_carries(
        tmp_path, monkeypatch):
    """The reservation carries the source the runner forecasts from.

    The source's analysed hydrometeors ride the root's boundary tables
    (gpuwm.boundary_fields), so a multi-run of HRRR-forced forecasts
    priced with no source reserved a shared card short by those tables.
    The single-domain runner names its source (``--source``); a tree
    runner's prepared root names it in its own document; a root prepared
    from a user's own mapping answers with the mapping document it
    copied into its evidence, since the name ``mapped`` publishes none.
    Red with the source left out of the reservation: every case below
    priced with ``None``.
    """
    import json

    from gpuwm import multi_run
    from gpuwm.boundary_fields import source_boundary_species
    from gpuwm.prepared_domain_tree_forecast import HIERARCHY_SCHEMA

    seen: dict[str, object] = {}
    monkeypatch.setattr(multi_run, "priced_reservation_bytes",
                        _price_recorder(seen, 5 * 2 ** 30))
    config = tmp_path / "experiment.toml"
    single = "gpuwm.prepared_single_domain_forecast"

    def priced(module, root, *extra):
        seen.clear()
        arguments = ["--prepared-root", str(root),
                     "--experiment-config", str(config), *extra]
        if module == single:
            arguments += ["--wps-namelist", str(tmp_path / "namelist.wps")]
        assert multi_run._worker_reservation_bytes(
            module, arguments) == 5 * 2 ** 30
        assert Path(str(seen["priced"])) == config
        return seen["source"]

    named = tmp_path / "named"
    named.mkdir()
    assert priced(single, named, "--source", "hrrr") == "hrrr"

    tree_root = tmp_path / "tree"
    tree_root.mkdir()
    (tree_root / "receipt.json").write_text(
        json.dumps({"schema": HIERARCHY_SCHEMA}), encoding="utf-8")
    source = priced("gpuwm.prepared_domain_tree_forecast", tree_root)
    assert source == "hrrr" and source_boundary_species(source)

    mapping = {"format": "grib2", "fields": {
        "cloud_water_mixing_ratio": {}, "snow_mixing_ratio": {}}}
    mapped = tmp_path / "mapped"
    (mapped / "source-evidence").mkdir(parents=True)
    (mapped / "source-evidence" / "mapping.json").write_text(
        json.dumps(mapping), encoding="utf-8")
    source = priced(single, mapped, "--source", "mapped")
    assert source == mapping
    assert source_boundary_species(source) == ("qc", "qs")

    # A root that names nothing prices water vapour only, and never
    # refuses: the runner admits its forecast again on the cache.
    unnamed = tmp_path / "unnamed"
    unnamed.mkdir()
    assert priced("gpuwm.prepared_domain_tree_forecast", unnamed) is None


def test_multi_run_check_worker_prices_the_configuration_it_reviews(
        tmp_path, monkeypatch):
    """Plan review prices what the run door prices, or it reviews nothing.

    ``gpuwm cli check --alloc`` IS the plan review.  A review that clears
    a shared card the run door refuses minutes later has reviewed a
    different question than the run.
    """

    from gpuwm import multi_run

    config = tmp_path / "experiment.toml"
    config.write_text("[experiment]\nname='fixture'\n", encoding="utf-8")

    seen: dict[str, object] = {}
    _stub_multi_run(monkeypatch, multi_run, seen, 'GPU-beta', 3 * 2 ** 30)

    assert multi_run._locked_check_main(
        gpu_uuid="GPU-beta", config=config, mode="alloc") == 0
    assert Path(str(seen["priced"])) == config
    assert seen["preflight"]["reservation_bytes"] == 3 * 2 ** 30


def test_metem_run_door_prices_the_experiment_it_already_resolved(
        tmp_path, monkeypatch):
    import gpuwm.metem_door as metem_door
    import gpuwm.supervisor as supervisor
    from gpuwm import metem_forecast
    from tests.test_metem_forecast import _launcher_stub_run

    # The door plan-reviews the resolved run (window, vertical ladder,
    # analyzed-field capability, the --outdir claim) before it prices a
    # card, so the run it resolves has to be one that review can read.
    run = _launcher_stub_run()
    experiment = run.experiment
    monkeypatch.setattr(
        metem_door, "resolve_metem_run", lambda directory, **kwargs: run)

    seen: dict[str, object] = {}
    _stub_supervisor(monkeypatch, supervisor, seen, 11 * 2 ** 30)

    source = tmp_path / "source"
    source.mkdir()
    assert metem_forecast.run_metem_forecast(
        source, tmp_path / "forecast") == 0
    assert seen["priced"] is experiment
    assert seen["preflight"]["reservation_bytes"] == 11 * 2 ** 30


def test_metem_run_door_prices_the_levels_its_flags_give(tmp_path, monkeypatch):
    """``--vertical-levels 6`` over a namelist of 3 was priced with 3, and the worker refused what the door had let in."""
    import gpuwm.experiment as experiment
    import gpuwm.metem_door as metem_door
    import gpuwm.supervisor as supervisor
    from gpuwm import metem_forecast
    from tests.test_metem_forecast import _launcher_stub_run

    run = _launcher_stub_run()
    run.namelist_input = tmp_path / "namelist.input"
    monkeypatch.setattr(metem_door, "resolve_metem_run", lambda directory, **kwargs: run)
    monkeypatch.setattr(experiment, "build_experiment", lambda table, *, source: ("built", table["shared"]["nz"], source))
    seen: dict[str, object] = {}
    _stub_supervisor(monkeypatch, supervisor, seen, 11 * 2 ** 30)
    source = tmp_path / "source"
    source.mkdir()
    assert metem_forecast.run_metem_forecast(
        source, tmp_path / "forecast", vertical_grid="native", vertical_levels=6) == 0
    assert seen["priced"] == ("built", 5, str(run.namelist_input))


def test_wrfinput_run_door_prices_the_experiment_the_directory_declares(
        tmp_path, monkeypatch):
    import gpuwm.supervisor as supervisor
    import gpuwm.wrfinput_door as wrfinput_door
    from gpuwm import wrfinput_forecast
    from tests.test_metem_forecast import _launcher_stub_run

    run = _launcher_stub_run()
    experiment = run.experiment
    monkeypatch.setattr(
        wrfinput_door, "resolve_wrfinput_run", lambda directory, **kwargs: run)

    seen: dict[str, object] = {}
    _stub_supervisor(monkeypatch, supervisor, seen, 5 * 2 ** 30)

    # The --outdir claim refuses an output inside the input tree, so the
    # two are siblings here as they are on a real command line.
    source = tmp_path / "source"
    source.mkdir()
    assert wrfinput_forecast.run_wrf_forecast(
        source, tmp_path / "forecast") == 0
    assert seen["priced"] is experiment
    assert seen["preflight"]["reservation_bytes"] == 5 * 2 ** 30


def test_real74_500m_gate_prices_the_configuration_it_launches(
        tmp_path, monkeypatch):
    from gpuwm import supervisor
    from tools import run_real74_nssl2_500m as runner

    config = tmp_path / "effective.toml"
    config.write_text("config\n", encoding="utf-8")

    seen: dict[str, object] = {}
    monkeypatch.setattr(
        supervisor, "select_gpu",
        lambda uuid: SimpleNamespace(uuid="GPU-test", driver_version="1",
                                     name="test"))
    monkeypatch.setattr(
        supervisor, "priced_reservation_bytes",
        _price_recorder(seen, 13 * 2 ** 30))
    monkeypatch.setattr(
        supervisor, "preflight_exclusive_gpu",
        lambda uuid, **kwargs: seen.update(preflight=kwargs))
    monkeypatch.setattr(
        runner.subprocess, "run",
        lambda *_args, **_kwargs: SimpleNamespace(
            returncode=3, stdout="{}", stderr="allocation failed"))

    with pytest.raises(RuntimeError, match="failed closed"):
        runner.gpu_allocation_preflight(config, tmp_path / "run", "GPU-test")
    assert Path(str(seen["priced"])) == config
    assert seen["preflight"]["reservation_bytes"] == 13 * 2 ** 30


def _stub_gate_supervisor(monkeypatch, *, reservation, outcome):
    import gpuwm.supervisor as supervisor

    seen: dict[str, object] = {}
    monkeypatch.setattr(
        supervisor, "select_gpu",
        lambda uuid: SimpleNamespace(uuid="GPU-alpha"))
    monkeypatch.setattr(
        supervisor, "priced_reservation_bytes",
        lambda configuration: reservation)

    def answer(uuid, **kwargs):
        seen.update(kwargs)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    monkeypatch.setattr(supervisor, "preflight_exclusive_gpu", answer)
    return seen










def test_supervisor_prices_the_attached_card_census(monkeypatch):
    import gpuwm.core.preflight as pf
    import gpuwm.core.streaming as streaming
    import gpuwm.supervisor as supervisor

    profile = pf.DeviceLocalMemoryProfile(
        name="5070 Ti fixture", multiprocessor_count=70,
        max_threads_per_multiprocessor=1536, default_stack_limit_bytes=1024)
    payload = {"total_bytes": 16 * 2**30}
    monkeypatch.setattr(pf, "device_memory_probe_subprocess", lambda: payload)
    monkeypatch.setattr(pf, "profile_from_device_probe", lambda p: profile if p is payload else None)
    machine = SimpleNamespace(device_profile=profile)
    seen = {}
    def machine_from_reading(**kwargs):
        seen.update(kwargs)
        return machine
    monkeypatch.setattr(streaming, "planner_machine", machine_from_reading)
    def estimate(exp, *, machine, source):
        assert source == "gfs"
        return SimpleNamespace(peak_envelope_bytes=machine.device_profile.reservation_bytes(65136))
    monkeypatch.setattr(pf, "admission_estimate", estimate)
    price = supervisor.priced_reservation_bytes(object(), source="gfs")
    assert price == profile.reservation_bytes(65136)
    assert price < pf.MEASURED_LOCAL_MEMORY_PROFILE.reservation_bytes(65136)
    assert seen == dict(vram_bytes=16 * 2**30, name=profile.name, device_profile=profile)


def test_supervisor_keeps_reference_pricing_when_card_probe_is_unread(monkeypatch):
    import gpuwm.core.preflight as pf
    import gpuwm.supervisor as supervisor
    monkeypatch.setattr(pf, "device_memory_probe_subprocess", lambda: None)
    def estimate(exp, *, source):
        return SimpleNamespace(peak_envelope_bytes=123)
    monkeypatch.setattr(pf, "admission_estimate", estimate)
    assert supervisor.priced_reservation_bytes(object()) == 123


# A run that does not fit whole beside another program, asked once more in tiles

GIB = 2 ** 30


def _shared_card(monkeypatch, *, free_gib, total_gib=16.0):
    """A card with one other program on it, and every warning the door says."""
    import gpuwm.core.preflight as preflight
    import gpuwm.supervisor as supervisor

    said = []
    monkeypatch.setattr(supervisor, "_ADMISSION_WARNED", set())
    monkeypatch.setattr(supervisor, "warn", lambda action, *, why: said.append(action))
    monkeypatch.setattr(supervisor, "select_gpu", lambda uuid: SimpleNamespace(uuid="GPU-alpha"))
    monkeypatch.setattr(supervisor, "query_compute_processes", lambda uuid: (
        supervisor.GPUProcess("GPU-alpha", 41001, "python.exe", 11000, "C"),))
    monkeypatch.setattr(preflight, "device_physical_total_bytes", lambda **_: int(total_gib * GIB))
    monkeypatch.setattr(preflight, "device_wide_used_bytes", lambda **_: int((total_gib - free_gib) * GIB))
    monkeypatch.setattr(preflight, "device_unused_bytes", lambda **_: None)
    return said


def test_a_run_too_big_for_the_free_memory_is_asked_once_more_in_tiles(monkeypatch):
    # 500 x 500 x 50 on a 16 GiB card with 4.49 GiB free was refused for the 11.83 GiB it needs whole.
    import gpuwm.supervisor as supervisor

    said, asked = _shared_card(monkeypatch, free_gib=4.5), []

    def in_tiles(free):
        asked.append(free)
        return 4 * GIB

    receipt = supervisor.preflight_exclusive_gpu("GPU-alpha", reservation_bytes=12 * GIB, in_tiles=in_tiles)
    assert (receipt["verdict"], receipt["reservation_bytes"], receipt["whole_reservation_bytes"]) == (
        "admitted-in-tiles", 4 * GIB, 12 * GIB)
    assert asked == [int(4.5 * GIB)]
    line, = said
    assert "4.50 GiB are free now and this run needs 12.00 GiB whole, so it runs in tiles, which take 4.00 GiB" in line
    assert "7,680 MiB of free card memory are missing" in line


def test_the_door_names_what_the_run_needs_whole_on_this_memory(monkeypatch):
    # The worker said 10.59 GiB for the run the door had just named at 15.22, its price on an empty card.
    import gpuwm.supervisor as supervisor

    said = _shared_card(monkeypatch, free_gib=8.0, total_gib=32.0)
    tiled = supervisor.InTiles(7 * GIB)
    tiled.whole = 11 * GIB
    receipt = supervisor.preflight_exclusive_gpu("GPU-alpha", reservation_bytes=15 * GIB, in_tiles=lambda free: tiled)
    assert receipt["whole_reservation_bytes"] == 11 * GIB
    line, = said
    assert "this run needs 11.00 GiB whole" in line and "3,072 MiB of free card memory are missing" in line


def test_a_run_no_tiling_fits_says_so(monkeypatch):
    import gpuwm.supervisor as supervisor

    run = _run_of_500_points(monkeypatch, {"mode": "auto"})
    assert supervisor.tiled_reservation_bytes(run, GIB) is supervisor.NO_TILES_FIT
    tiled = supervisor.tiled_reservation_bytes(run, 6 * GIB)
    assert tiled < 6 * GIB < tiled.whole


def test_a_run_that_fits_in_one_piece_with_narrower_pieces_is_admitted(monkeypatch):
    # 394 x 316 x 49 with 15.32 GiB free was refused for the 17.68 it takes on an empty card; it takes 14.81 there.
    import gpuwm.supervisor as supervisor

    said = _shared_card(monkeypatch, free_gib=15.25, total_gib=32.0)
    receipt = supervisor.preflight_exclusive_gpu(
        "GPU-alpha", reservation_bytes=18 * GIB, in_tiles=lambda free: supervisor.WholeHere(15 * GIB))
    assert (receipt["verdict"], receipt["reservation_bytes"], receipt["whole_reservation_bytes"]) == (
        "admitted-whole-in-narrower-pieces", 15 * GIB, 18 * GIB)
    line, = said
    assert "this run takes 18.00 GiB on an empty card and 15.00 GiB here, in one piece" in line


def test_what_the_driver_keeps_for_itself_is_not_free(monkeypatch):
    import gpuwm.core.preflight as preflight
    import gpuwm.supervisor as supervisor

    _shared_card(monkeypatch, free_gib=12.25)
    monkeypatch.setattr(preflight, "device_unused_bytes", lambda **_: int(11.75 * GIB))
    asked = []
    with pytest.raises(supervisor.GPUPreflightError, match="reports 11.75 GiB free .*0.50 GiB kept by the driver"):
        supervisor.preflight_exclusive_gpu("GPU-alpha", reservation_bytes=12 * GIB, in_tiles=asked.append)
    assert asked == [int(11.75 * GIB)]


def test_a_run_that_fits_whole_is_never_asked_about_tiles(monkeypatch):
    import gpuwm.supervisor as supervisor

    _shared_card(monkeypatch, free_gib=12.5)
    receipt = supervisor.preflight_exclusive_gpu(
        "GPU-alpha", reservation_bytes=12 * GIB, in_tiles=lambda free: pytest.fail("asked about tiles"))
    assert receipt["verdict"] == "admitted"


@pytest.mark.parametrize("tiled, words", [
    (None, "reservation is 12.00 GiB and the device reports 3.00 GiB free"),
    (4 * GIB, "reservation is 12.00 GiB whole and 4.00 GiB in tiles, and the device reports 3.00 GiB free"),
    ("no tiling fits", "reservation is 12.00 GiB whole and no tiling of it fits either, and the device reports 3.00 GiB free")])
def test_a_run_that_fits_neither_whole_nor_in_tiles_is_refused_with_its_numbers(monkeypatch, tiled, words):
    import gpuwm.supervisor as supervisor

    _shared_card(monkeypatch, free_gib=3.0)
    tiled = supervisor.NO_TILES_FIT if isinstance(tiled, str) else tiled
    with pytest.raises(supervisor.GPUPreflightError) as refused:
        supervisor.preflight_exclusive_gpu("GPU-alpha", reservation_bytes=12 * GIB, in_tiles=lambda free: tiled)
    assert words in str(refused.value)


def test_runs_that_share_a_card_by_slots_are_not_put_into_tiles():
    import gpuwm.supervisor as supervisor

    slot = object.__new__(supervisor.GPUSlotLock)
    assert supervisor.tiles_question(slot, "run.toml") is None
    assert supervisor.tiles_question(None, "run.toml") is not None


def _run_of_500_points(monkeypatch, table=None):
    """500 x 500 x 50 with the ``[tiles]`` table of a file, on a 16 GiB card read without one."""
    from dataclasses import replace
    from datetime import datetime

    import gpuwm.core.preflight as preflight
    import gpuwm.core.streaming as streaming
    from gpuwm.config import RunConfig
    from gpuwm.experiment import experiment_from_run_config

    probe = {"free_bytes": 15 * GIB, "total_bytes": 16 * GIB,
             "profile": {"name": "probe card", "multiprocessor_count": 84, "max_threads_per_multiprocessor": 1536,
                         "registers_per_multiprocessor": 65536, "warp_size": 32, "default_stack_limit_bytes": 1024,
                         "compile_platform": None, "backend": "cuda"}}
    monkeypatch.setattr(preflight, "device_memory_probe_subprocess", lambda *a, **k: probe)
    monkeypatch.setattr(preflight, "host_available_bytes", lambda *a, **k: 64 * GIB)
    monkeypatch.setattr(streaming, "_host_total_bytes", lambda: 64 * GIB)
    cfg = RunConfig(nx=500, ny=500, nz=50, dx=3000.0, dy=3000.0, ztop=20000.0, dt=15.0, run_seconds=600.0, moist=True,
                    mp_physics=8, bl_pbl_physics=1, sf_sfclay_physics=1, sf_surface_physics=2)
    run = experiment_from_run_config(cfg, datetime(2024, 5, 1, 12))
    return run if table is None else replace(
        run, tiles=streaming.StreamingOptions.from_mapping(table, source="[tiles]"))


@pytest.mark.parametrize("table, flags, free_gib", [
    ({"mode": "auto"}, {}, 6.0), (None, {}, 6.0), (None, {"tiles": "on"}, 4.5), (None, {"tiles_vram_gib": 4.2}, 4.5)],
    ids=["auto-in-the-file", "no-tiles-table", "tiles-on", "tiles-vram-gib"])
def test_the_price_in_tiles_follows_the_file_and_the_flags(monkeypatch, table, flags, free_gib):
    """``gpuwm run`` priced from the file alone, so neither flag ever reached the door."""
    import gpuwm.supervisor as supervisor

    run = _run_of_500_points(monkeypatch, table)
    whole = supervisor.priced_reservation_bytes(run)
    tiled = supervisor.tiled_reservation_bytes(run, int(free_gib * GIB), **flags)
    assert whole > free_gib * GIB
    assert tiled is not None and 0 < tiled <= flags.get("tiles_vram_gib", free_gib) * GIB


def test_a_run_the_worker_would_keep_whole_is_priced_whole_on_the_free_memory(monkeypatch):
    """The worker narrows MYNN's columns to the room there is; the door named the empty card's price alone."""
    from dataclasses import replace

    import gpuwm.core.preflight as preflight
    import gpuwm.supervisor as supervisor

    run = _run_of_500_points(monkeypatch)
    mynn = replace(run.root.run, bl_pbl_physics=5, sf_sfclay_physics=5)
    run = replace(run, domains=(replace(run.domains[0], run=mynn),))
    assert preflight.mynn_width_adjustable(run)
    whole = supervisor.priced_reservation_bytes(run)
    here = supervisor.tiled_reservation_bytes(run, whole - GIB // 4)
    assert isinstance(here, supervisor.WholeHere) and 0 < here <= whole - GIB // 4
    assert not isinstance(supervisor.tiled_reservation_bytes(run, 6 * GIB), supervisor.WholeHere)


def _nested_run(monkeypatch, nest, table):
    """160 x 146 with a nest of ``nest`` x ``nest``, three times finer, on the card of :func:`_run_of_500_points`."""
    from dataclasses import replace

    from gpuwm.experiment import DomainConfig

    run = _run_of_500_points(monkeypatch, table)
    main = replace(run.root.run, nx=160, ny=146)
    inner = replace(main, grid_id=2, nx=nest, ny=nest, dx=main.dx / 3, dy=main.dy / 3, dt=main.dt / 3, nested=True,
                    specified=False)
    return replace(run, domains=(replace(run.root, run=main), DomainConfig(
        grid_id=2, parent_id=1, i_parent_start=15, j_parent_start=15, parent_grid_ratio=3, parent_time_step_ratio=3,
        history_interval_s=run.root.history_interval_s, run=inner)))


@pytest.mark.parametrize("nest, free_gib, fits", [(360, 5.0, True), (360, 2.5, False), (600, 9.0, True)])
def test_a_nested_run_is_priced_with_its_nests(monkeypatch, nest, free_gib, fits):
    """The nest is most of it. Asked for the main domain alone, the door had no answer in tiles and refused the run."""
    from dataclasses import replace

    import gpuwm.supervisor as supervisor

    run = _nested_run(monkeypatch, nest, {"mode": "auto"})
    whole = supervisor.priced_reservation_bytes(run)
    here = supervisor.tiled_reservation_bytes(run, int(free_gib * GIB))
    assert whole > free_gib * GIB
    if fits:
        assert isinstance(here, supervisor.InTiles) and 0 < here <= free_gib * GIB
    else:
        assert here is supervisor.NO_TILES_FIT
    # What the door asked before: the main domain alone, which fits whole and so has no price in tiles.
    alone = supervisor.tiled_reservation_bytes(replace(run, domains=run.domains[:1]), 5 * GIB)
    assert alone is None or isinstance(alone, supervisor.WholeHere)


FOUR = {"mode": "on", "tile_nx": 90, "tile_ny": 90, "nbuffers": 4}


@pytest.mark.parametrize("table, flags", [({"mode": "on"}, {}), (None, {"tiles": "on"}), (FOUR, {})],
                         ids=["in-the-file", "the-flag", "windows-of-a-fixed-size"])
def test_a_nested_run_in_tiles_is_reserved_with_all_its_domains(monkeypatch, table, flags):
    """Reserved at 4,499 MiB, the price of one piece, a run in windows held 11,024. Runs that share a card divide it by this."""
    import gpuwm.supervisor as supervisor
    from gpuwm.core import preflight, streaming

    run = _nested_run(monkeypatch, 180, table)
    whole = supervisor.priced_reservation_bytes(run, tiles="off")
    reserved = supervisor.priced_reservation_bytes(run, **flags)
    asked = streaming.with_tiles_mode(run, flags.get("tiles"))
    machine = streaming.planner_machine(vram_bytes=16 * GIB, name="probe card", device_profile=preflight.profile_from_device_probe(
        preflight.device_memory_probe_subprocess()))
    plan = streaming.tree_road_plan(asked, machine=machine, resident_estimate=preflight.admission_estimate(asked, machine=machine))
    assert plan.usable and reserved == plan.peak_vram_bytes > whole


def test_windows_of_a_fixed_size_are_priced_by_what_they_are(monkeypatch):
    """The older table billed them 18,745 MiB where 11,024 were held: with that bill the door refuses runs that fit."""
    import gpuwm.supervisor as supervisor

    prices = [supervisor.priced_reservation_bytes(_nested_run(monkeypatch, 180, dict(FOUR, nbuffers=n))) for n in (1, 2, 4)]
    assert prices == sorted(set(prices)) and prices[-1] < 8 * GIB


def test_a_bill_above_the_card_for_windows_nobody_priced_keeps_the_earlier_answer(monkeypatch):
    import gpuwm.supervisor as supervisor
    from gpuwm.core import streaming

    run = _nested_run(monkeypatch, 180, FOUR)
    monkeypatch.setattr(streaming, "_held_by_fixed_windows", lambda *a, **k: None)
    monkeypatch.setattr(streaming.TreeRoadPlan, "peak_vram_bytes", property(lambda plan: 17 * GIB))
    assert supervisor.priced_reservation_bytes(run) < 16 * GIB


def test_a_run_told_to_stay_whole_has_no_price_in_tiles(monkeypatch):
    import gpuwm.supervisor as supervisor

    run = _run_of_500_points(monkeypatch, {"mode": "auto"})
    assert supervisor.tiled_reservation_bytes(run, 6 * GIB, tiles="off") is None


def _asked_by_the_door(monkeypatch, supervisor, seen):
    """What the door's own question asks, run on 4 GiB."""
    asked = []
    monkeypatch.setattr(supervisor, "tiled_reservation_bytes",
                        lambda configuration, free, **pricing: asked.append((configuration, free, pricing)))
    return asked


@pytest.mark.parametrize("door", ["met-em", "wrfinput"])
def test_the_input_directory_doors_ask_about_tiles(tmp_path, monkeypatch, door):
    import gpuwm.metem_door as metem_door
    import gpuwm.supervisor as supervisor
    import gpuwm.wrfinput_door as wrfinput_door
    from gpuwm import metem_forecast, wrfinput_forecast
    from tests.test_metem_forecast import _launcher_stub_run

    run, seen = _launcher_stub_run(), {}
    _stub_supervisor(monkeypatch, supervisor, seen, 11 * GIB)
    asked = _asked_by_the_door(monkeypatch, supervisor, seen)
    source = tmp_path / "source"
    source.mkdir()
    if door == "met-em":
        monkeypatch.setattr(metem_door, "resolve_metem_run", lambda directory, **kwargs: run)
        assert metem_forecast.run_metem_forecast(source, tmp_path / "forecast") == 0
    else:
        monkeypatch.setattr(wrfinput_door, "resolve_wrfinput_run", lambda directory, **kwargs: run)
        assert wrfinput_forecast.run_wrf_forecast(source, tmp_path / "forecast") == 0
    seen["preflight"]["in_tiles"](4 * GIB)
    (configuration, free, _pricing), = asked
    assert configuration is run.experiment and free == 4 * GIB


def test_gpuwm_run_asks_about_tiles_with_the_flags_of_its_command(tmp_path, monkeypatch):
    import gpuwm.supervisor as supervisor

    class Admitted(Exception):
        """The door has asked; nothing is started."""

    def preflight(uuid, **kwargs):
        seen["preflight"] = kwargs
        raise Admitted

    seen = {}
    _stub_supervisor(monkeypatch, supervisor, seen, 11 * GIB)
    monkeypatch.setattr(supervisor, "preflight_exclusive_gpu", preflight)
    monkeypatch.setattr(supervisor, "resolved_input_hashes", lambda path, **kwargs: {})
    asked = _asked_by_the_door(monkeypatch, supervisor, seen)
    config = tmp_path / "run.toml"
    config.write_text("[experiment]\n", encoding="utf-8")
    with pytest.raises(Admitted):
        supervisor.supervise_experiment(config, tmp_path / "out", tiles="on", tiles_vram_gib=4.0)
    seen["preflight"]["in_tiles"](4 * GIB)
    assert asked == [(config.resolve(), 4 * GIB, {"tiles": "on", "tiles_vram_gib": 4.0})]
    assert seen["flags"] == {"tiles": "on", "tiles_vram_gib": 4.0}      # the first question knows them too


@pytest.mark.parametrize("table", [dict(FOUR, tile_nx=45, tile_ny=45, nbuffers=9), {"mode": "on"}], ids=["windows-of-a-fixed-size", "on"])
def test_tiles_that_do_not_fit_are_refused_by_the_door_with_the_sentence_of_the_run(monkeypatch, table):
    """THE BREAKAGE: nine windows of a fixed size, 11.89 GiB with 11.00 free, were let in "in one piece" and refused by the
    run itself once it had started."""
    import gpuwm.supervisor as supervisor

    run = _nested_run(monkeypatch, 180, table)
    monkeypatch.setattr("gpuwm.static.corridor.moving_grid_ids", lambda exp: {2})     # a nest that moves takes one block
    said = supervisor.tiled_reservation_bytes(run, 3 * GIB // 2)
    assert isinstance(said, supervisor.NoTilingFits) and "GiB" in said
    _shared_card(monkeypatch, free_gib=1.5)
    with pytest.raises(supervisor.GPUPreflightError) as refused:
        supervisor.preflight_exclusive_gpu("GPU-alpha", reservation_bytes=12 * GIB, in_tiles=lambda free: said)
    assert said.rstrip(". ") in str(refused.value) and "in one piece, with its" not in str(refused.value)
