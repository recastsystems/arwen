"""WRF-exact mode: every route hands its domains to the kernels on WRF's theta.

Every strict kernel reads ``thp`` as WRF's ``t = theta - 300`` and never looks
at ``thb``.  A route that left that conversion out, made it twice or made it
after the first pressure ran to the end on a wrong temperature with exit 0:

* ``[case_data]`` nests and downscaled children were never converted (9 K too
  warm at the ground, 84 to 164 K too cold at the top);
* idealized cases (``gpuwm verify``) were never converted;
* a tiled downscaled child was converted again at every restart;
* a met_em nest born later, the ``[case_data]`` root and a tiled child had
  their first pressure worked out before the conversion.

The rule is one, so the test is one: on every route the theta the kernels read
and the pressure beside it are the ones the default mode has.  The states are
NumPy; the one thing faked is the strict EOS, which reads ``300 + thp``.
"""
from __future__ import annotations

import json
import sys
import types
from contextlib import contextmanager, nullcontext
from dataclasses import replace
from datetime import datetime, timezone
from types import SimpleNamespace

import numpy as np
import pytest

import gpuwm.core.diagnostics as diagnostics
import gpuwm.wrf_exact as wrf_exact
from gpuwm.core.state import DomainState, adopt_wrf_theta_carrier
from tests.test_nest_spawn_init import P_TOP, _experiment, _live_parent
from conftest import requires_cupy

START = datetime(1974, 4, 3, 12)


class _Handed(Exception):
    """Raised at the first call after a route's first pressure."""


def _stop(*_args, **_kwargs):
    raise _Handed


def _keep(states, load_base):
    def loading(state, *args, **kwargs):
        states.append(state)
        return load_base(state, *args, **kwargs)
    return loading


def _full(thb):
    return thb if thb.ndim == 3 else thb[:, None, None]


@pytest.fixture
def strict(monkeypatch):
    """Switches WRF-exact mode on for the block, with an EOS that reads theta as it does."""
    default_eos = diagnostics._update_host_diagnostics

    def strict_eos(state, *args):
        own, state.thb = state.thb, np.full_like(state.thb, 300.0)
        try:
            default_eos(state, *args)
        finally:
            state.thb = own

    @contextmanager
    def on(enabled=True):
        with monkeypatch.context() as patch:
            patch.setattr(wrf_exact, "ENABLED", enabled)
            if enabled:
                patch.setattr(diagnostics, "_update_host_diagnostics", strict_eos)
            yield patch
    return on


@pytest.fixture
def host_cupy(monkeypatch):
    """The routes that load straight onto the card, loading into host memory."""
    cupy = types.ModuleType("cupy")
    cupy.__getattr__ = lambda name: getattr(np, name)
    cupy.asnumpy = np.asarray
    cupy.get_array_module = lambda *_: np
    import gpuwm.core.resident_admission as admission
    import gpuwm.core.state as state_module
    monkeypatch.setattr(admission, "admit_construction", lambda *a, **k: None)
    monkeypatch.setattr(state_module, "_forecast_array_module", lambda *a, **k: np)
    monkeypatch.setattr(state_module, "_state_array_module", lambda *a, **k: np)
    before = set(sys.modules)
    with monkeypatch.context() as patch:
        patch.setitem(sys.modules, "cupy", cupy)
        yield
        # Nothing first imported here may keep the stand-in.
        for name in sorted(set(sys.modules) - before, reverse=True):
            if name.split(".")[0] in ("gpuwm", "tilestream"):
                module = sys.modules.pop(name)
                # A from-import also looks up the child on its parent package.
                package, _, attribute = name.rpartition(".")
                parent = sys.modules.get(package)
                if parent is not None and module is not None and vars(parent).get(attribute) is module:
                    delattr(parent, attribute)


@pytest.fixture
def check_fresh_import(monkeypatch):
    """The next test can import a real module through its parent package."""
    import gpuwm.core

    monkeypatch.delitem(sys.modules, "gpuwm.core.constants", raising=False)
    monkeypatch.delattr(gpuwm.core, "constants", raising=False)
    yield
    assert "gpuwm.core.constants" not in sys.modules
    assert "constants" not in vars(gpuwm.core)


def test_host_cupy_drops_both_bindings_of_a_new_import(check_fresh_import, host_cupy):
    from gpuwm.core import constants

    assert sys.modules["gpuwm.core.constants"] is constants


def _hill(run):
    y, x = np.mgrid[0:run.ny, 0:run.nx]
    return 320.0 + 150.0 * np.sin(x / 5.0) * np.cos(y / 4.0)


def _prepared(grid_id=1):
    """A domain as a preparation leaves it: theta beside its own base."""
    exp = _experiment()
    dc = exp.domain(grid_id)
    if grid_id == 1:
        state = _live_parent(exp, parent_terrain=_hill(dc.run))[0].state
    else:
        state = _newborn_nest(nullcontext)
    assert not (state.thb == 300.0).any()
    return exp, dc, state


# ---- the routes: each returns the state it hands to the forecast --------------

def _case_data_root(on, **_):
    import gpuwm.core.landuse as landuse
    import gpuwm.core.radiation_composition as radiation
    import gpuwm.ingest.vegetation as vegetation
    from gpuwm import runtime
    _, dc, state = _prepared()
    grid = SimpleNamespace(latlon_mass=lambda: (np.zeros(1), np.zeros(1)))
    prepared = SimpleNamespace(initial_result=SimpleNamespace(state=state))

    def build(*_args, **_kwargs):
        with pytest.raises(_Handed):
            runtime._initialize_real_case_physics(
                prepared.initial_result, dc.run, None, None, None, {"LAI12M": None}, None, grid, START,
                vertical=SimpleNamespace(p_top=P_TOP), reconciled_soil_type=None)
        return prepared
    with on() as patch:
        patch.setattr(vegetation, "initial_vegetation_fraction", lambda *a, **k: None)
        patch.setattr(landuse, "surface_leaf_area", lambda *a, **k: None)
        patch.setattr(radiation, "make_radiation", _stop)
        patch.setattr(runtime, "_runtime_preparation_source", lambda: None)
        patch.setattr(runtime, "_prepare_root_experiment_case", build)
        runtime.prepare_root_experiment_case(SimpleNamespace(), SimpleNamespace())
    return state


def _case_data_nest(on, **_):
    import gpuwm.core.landuse as landuse
    import gpuwm.ingest.vegetation as vegetation
    from gpuwm import runtime
    exp, dc, state = _prepared(2)
    initialized = SimpleNamespace(
        state=state, static_fields={"LAI12M": None}, soil=object(), horizontal=object(), real=object(),
        grid=SimpleNamespace(latlon_mass=lambda: (np.zeros(1), np.zeros(1))))
    with on() as patch:
        patch.setattr(runtime, "surface_fields_to_device", lambda *a, **k: None)
        patch.setattr(vegetation, "initial_vegetation_fraction", lambda *a, **k: None)
        patch.setattr(landuse, "surface_leaf_area", lambda *a, **k: None)
        patch.setattr(runtime, "_child_radiation_adapter", _stop)
        with pytest.raises(_Handed):
            runtime.prepare_child_case(initialized, dc, exp=exp, data=SimpleNamespace(), forcing_times=())
    return state


def _prepared_cache(tmp_path):
    from gpuwm.ingest.lateral_bc import attach_lateral_boundaries, build_state_lateral_boundaries
    from gpuwm.ingest.prepared_cache import write_prepared_cache
    from gpuwm.ingest.real import _make_real_base
    from gpuwm.core.grid import make_vertical_coord
    _, dc, state = _prepared()
    _, _, later = _prepared()
    boundaries = build_state_lateral_boundaries([state, later], [0.0, 3600.0])
    attach_lateral_boundaries(state, boundaries)
    run = dc.run
    coord = make_vertical_coord(run.nz)
    base = _make_real_base(coord, _hill(run), P_TOP, run.base_temp, run.hypsometric_opt)
    plane = np.ones((run.ny, run.nx), dtype=np.float32)
    layers = np.ones((9, run.ny, run.nx), dtype=np.float32)
    met = SimpleNamespace(fields={
        "LANDSEA": plane, "SKINTEMP": 280.0 * plane, "SOILT": 281.0 * layers, "SOILW": 0.2 * layers,
        "T2": 279.0 * plane, "U10": plane, "V10": plane})
    path = tmp_path / f"prepared-cache-{len(list(tmp_path.iterdir()))}"
    write_prepared_cache(path, identity={"source": "routes"}, met=met, boundaries=boundaries,
                         initial_result=SimpleNamespace(
                             state=state, coord=coord, base=base, surface_pressure=99_000.0 * plane,
                             surface_qv=0.01 * plane))
    grid = _live_parent(_experiment())[1][0]
    f, e = grid.coriolis_m()
    sina, cosa = grid.rotation_m()
    static = {"MAPFAC_M": grid.mapfac_m(), "MAPFAC_U": grid.mapfac_u(), "MAPFAC_V": grid.mapfac_v(),
              "F": f, "E": e, "SINALPHA": sina, "COSALPHA": cosa}
    return path, run, coord, base, static, state


def _prepared_tree(on, *, tmp_path):
    """HRRR and GFS trees and --met-em domains: sealed to disk, restored by the forecast."""
    import gpuwm.core.landuse as landuse
    import gpuwm.ingest.hrrr_physics as physics
    from gpuwm.ingest.prepared_cache import restore_prepared_cache
    path, run, _, _, static, _ = _prepared_cache(tmp_path)
    with on() as patch:
        result = restore_prepared_cache(path, expected_identity={"source": "routes"}, cfg=run, static=static,
                                        array_module=np).initial_result
        patch.setattr(physics, "_validate_prepared_surface", lambda *a: {})
        patch.setattr(physics, "_validate_prepared_near_surface", lambda *a: {})
        patch.setattr(landuse, "initialize_landuse", _stop)
        with pytest.raises((_Handed, KeyError)):
            physics.initialize_prepared_physics(
                result, run, surface=None, met=None, static=static, grid=SimpleNamespace(ref_lat=35.0),
                landuse_attrs=dict.fromkeys(("MMINLU", "ISWATER", "ISLAKE", "ISICE"), 1), valid_time=START)
    return result.state


def _prepared_tiled_tree(on, *, tmp_path, host_cupy):
    """The same cache read in row slabs for a tile store."""
    from gpuwm.ingest.prepared_store import _slab_state
    from gpuwm.state_serialization_contract import (
        STATE_DERIVED_SETUP_ARRAYS, STATE_SERIALIZED_ATTRS, STATE_SETUP_ARRAYS)
    _, run, coord, base, static, sealed = _prepared_cache(tmp_path)
    setup = {*STATE_SETUP_ARRAYS, *STATE_DERIVED_SETUP_ARRAYS}
    names = [name for name in STATE_SERIALIZED_ATTRS
             if name not in setup and getattr(sealed, name, None) is not None]
    with on():
        state = _slab_state(run, coord, base, static, lambda name: getattr(sealed, name), names)
        diagnostics.update_diagnostics(state, run.hypsometric_opt)
    return state


def _met_em_late_nest(on, **_):
    from gpuwm.ingest.nest_init import _coord_from_parent
    from gpuwm.ingest.real import _make_real_base
    from gpuwm.metem_forecast import born_from_parent_state
    exp = _experiment()
    parent, grids = _live_parent(exp)
    nest, grid = exp.domains[1], grids[1]
    coord = _coord_from_parent(parent.state, exp.root.run)
    base = _make_real_base(coord, _hill(nest.run), P_TOP, nest.run.base_temp, nest.run.hypsometric_opt)
    f, e = grid.coriolis_m()
    sina, cosa = grid.rotation_m()
    with on():
        adopt_wrf_theta_carrier(parent.state)
        return born_from_parent_state(nest, parent, coord=coord, base=base, array_module=np, static={
            "MAPFAC_M": grid.mapfac_m(), "MAPFAC_U": grid.mapfac_u(), "MAPFAC_V": grid.mapfac_v(),
            "F": f, "E": e, "SINALPHA": sina, "COSALPHA": cosa})[0]


def _wrfinput(on, *, host_cupy):
    from gpuwm.config import RunConfig
    from gpuwm.ingest import wrfinput, wrfinput_startup
    from tests.test_wrfinput_cold_start import _terrain_input
    cfg = RunConfig(nx=7, ny=6, nz=5, ztop=6000.0, dx=3000.0, dy=3000.0, dt=12.0, run_seconds=12.0, moist=False,
                    mp_physics=0, terrain_opt=1, specified=True, spec_bdy_width=2)
    restored = _terrain_input(cfg, file_w=0.0)
    restored.raw["T"][...] = np.linspace(-9.0, 88.0, cfg.nz, dtype=np.float32)[:, None, None]
    with on() as patch:
        patch.setattr(wrfinput_startup, "initialize_wrfinput_vertical_velocity", _stop)
        states = []
        patch.setattr(DomainState, "load_base", _keep(states, DomainState.load_base))
        with pytest.raises(_Handed):
            wrfinput.restore_domain_state(restored, cfg)
        return states[0]


def _downscaled(on, tmp_path):
    from gpuwm.offline_child import build_offline_child_domain_state, interpolate_parent_initial_state
    from tests import test_offline_child_vertical as offline
    path = tmp_path / "parent.nc"
    if not path.exists():
        offline._deep_history(path, START, nz=8)
    initial = interpolate_parent_initial_state(
        path, offline._placement(), physics_binding=offline._physics_binding(tmp_path), backend="cpu")
    with on():
        return build_offline_child_domain_state(initial, offline._cfg(8), array_module=np)


def _downscale(on, *, tmp_path):
    return _downscaled(on, tmp_path)


def _born(on, *, move=False):
    import gpuwm.ingest.nest_init as nest_init
    import gpuwm.ingest.nest_spawn_init as spawn_init
    exp = _experiment()
    parent, _ = _live_parent(exp)
    with on() as patch:
        if move:
            patch.setattr(spawn_init, "_adjust_and_rederive", lambda *a, **k: nest_init._adjust_and_rederive(
                *a, column_mass_correction=False, **k))
        adopt_wrf_theta_carrier(parent.state)
        return spawn_init.spawn_child_from_parent(
            exp.domains[1], parent, array_module=np,
            static_fields={"HGT_M": _hill(exp.domains[1].run)})["child_result"].state


def _newborn_nest(on, **_):
    return _born(on)


def _moved_nest(on, **_):
    return _born(on, move=True)


def _restarted_tiled_child(on, *, tmp_path):
    """Built again, restored from its checkpoint, then put into a tile store."""
    from gpuwm.core import streaming
    from gpuwm.io import restart
    from tests import test_offline_child_vertical as offline
    cfg = offline._cfg(8, specified=False)   # no boundary tables to attach
    running = _downscaled(on, tmp_path)
    fresh = _downscaled(on, tmp_path)
    with on() as patch:
        patch.setattr(streaming, "prime_lazy_carriers", lambda *a, **k: None)
        patch.setattr(restart, "_thompson_table_identity", lambda root: "not read here")
        # A tile store holds the converted form whatever its route did.
        adopt_wrf_theta_carrier(running)
        diagnostics.update_diagnostics(running, cfg.hypsometric_opt)
        path = restart.write_restart(tmp_path / "checkpoint.npz", running, cfg)
        fresh.thp[...] = 0.0
        restart.restore_restart(path, fresh, cfg)
        streaming.prepare_resident_store(fresh, cfg)
        diagnostics.update_diagnostics(fresh, cfg.hypsometric_opt)
    return fresh


def _idealized_case(on, **_):
    """``gpuwm verify CASE`` and the other idealized starts: no pressure before the first step."""
    from gpuwm.core import dycore
    _, dc, state = _prepared()
    with on() as patch:
        patch.setattr(dycore, "validate_km_opt", _stop)   # the next thing a step does
        with pytest.raises(_Handed):
            dycore.step(state, dc.run)
        diagnostics.update_diagnostics(state, dc.run.hypsometric_opt)
    return state


ROUTES = {
    "case_data d01": _case_data_root,
    "case_data nest": _case_data_nest,
    "prepared tree: HRRR, GFS, --met-em": _prepared_tree,
    "prepared tree with tiles": _prepared_tiled_tree,
    "--met-em nest that starts later": _met_em_late_nest,
    "--wrfinput": _wrfinput,
    "downscale": _downscale,
    "newborn nest": _newborn_nest,
    "moved nest": _moved_nest,
    "restarted tiled child": _restarted_tiled_child,
    "idealized case": _idealized_case,
}


@requires_cupy
@pytest.mark.parametrize("route", ROUTES)
def test_the_kernels_read_the_prepared_theta_and_its_pressure(route, strict, request, tmp_path):
    run = ROUTES[route]
    wanted = run.__code__.co_varnames[:run.__code__.co_argcount + run.__code__.co_kwonlyargcount]
    given = {name: request.getfixturevalue(name) for name in wanted if name in ("tmp_path", "host_cupy")}
    prepared = run(lambda: strict(False), **given)
    theta = _full(prepared.thb) + prepared.thp
    assert not (prepared.thb == 300.0).all()   # else the route could not show the fault
    state = run(strict, **given)
    read = np.float32(300.0) + state.thp
    off = np.abs(read - theta).max(), np.abs(state.p - prepared.p).max()
    assert off[0] < 2.0e-3, f"{route}: the kernels read theta {off[0]:.4g} K off"
    np.testing.assert_allclose(state.p, prepared.p, rtol=2.0e-5, err_msg=f"{route}: {off[1]:.4g} Pa off")
    assert (state.thb == np.float32(300.0)).all()


def test_a_state_is_converted_once_and_a_new_base_starts_over(strict):
    _, dc, state = _prepared()
    _, _, fresh = _prepared()
    theta = _full(state.thb) + state.thp
    perturbation = state.theta_perturbation().copy()
    with strict():
        diagnostics.update_diagnostics(state, dc.run.hypsometric_opt)
        np.testing.assert_allclose(state.theta_perturbation(), perturbation, atol=1.0e-4)
        held = state.thp.copy()
        # What a restore into a state without the conversion looked like.
        state.thb[...] = 450.0
        adopt_wrf_theta_carrier(state)
        np.testing.assert_array_equal(state.thp, held)
        state.thb[...] = 300.0
        np.testing.assert_allclose(held + 300.0, theta, atol=1.0e-4)
        assert not fresh._holds_wrf_theta
        diagnostics.update_diagnostics(fresh, dc.run.hypsometric_opt)
        assert fresh._holds_wrf_theta


# ---- checkpoints of releases that had the fault -------------------------------

WRITTEN = datetime(2026, 12, 1, 12, tzinfo=timezone.utc)
RESIDENT = {"written_mode": {"mode": "resident"}}


def _header(*, exact=True, marked=False, **fields):
    manifest = {"scratch/wrf_exact_muts": {}} if exact else {}
    return {"array_manifest": manifest, "created": WRITTEN.isoformat(), "config": {}, "elapsed_seconds": 1800.0,
            **({"strict_theta": "wrf-t-minus-300-v1"} if marked else {}), **fields}


def _refuse_case_data(monkeypatch, nest, *, spawned=()):
    """What ``[case_data]`` asks of a d01 + d02 checkpoint whose nest has header ``nest``."""
    from gpuwm.io import restart
    root = SimpleNamespace(parent=None, cfg=SimpleNamespace(grid_id=1))
    nodes = [root] + ([] if nest is None else [
        SimpleNamespace(parent=root, cfg=SimpleNamespace(grid_id=2))])
    headers = {1: _header(**RESIDENT), 2: nest}
    monkeypatch.setattr(restart, "_tree_restart_paths", lambda path, ids: {gid: gid for gid in ids})
    monkeypatch.setattr(restart, "read_restart_header", headers.__getitem__)
    restart.refuse_wrong_strict_nests(
        SimpleNamespace(root_path=None, spawn={"spawned": dict.fromkeys(map(str, spawned))}),
        SimpleNamespace(walk_parent_first=lambda: iter(nodes)))


def test_a_case_data_nest_that_ran_wrong_is_refused(monkeypatch):
    from gpuwm.io.restart import RestartMismatchError
    from gpuwm.supervisor import _CAPSULE_HEADLINE_CAP
    with pytest.raises(RestartMismatchError, match="wrong temperature.*gpuwm run CONFIG.toml") as refusal:
        _refuse_case_data(monkeypatch, _header(**RESIDENT))
    # The run's last line is where a user reads it, command and all.
    assert len(f"RestartMismatchError: {refusal.value}") <= _CAPSULE_HEADLINE_CAP


@pytest.mark.parametrize("nest", [
    pytest.param(None, id="d01 alone"),
    pytest.param(_header(exact=False, **RESIDENT), id="default mode"),
    pytest.param(_header(marked=True, **RESIDENT), id="with the mark"),
    pytest.param(_header(), id="in a tile store"),
    pytest.param(_header(domain_lifecycle="NOT_STARTED", **RESIDENT), id="not started")])
def test_a_right_case_data_checkpoint_goes_on(monkeypatch, nest):
    _refuse_case_data(monkeypatch, nest)


def test_a_nest_born_during_the_run_goes_on(monkeypatch):
    _refuse_case_data(monkeypatch, _header(**RESIDENT), spawned=(2,))


@pytest.mark.parametrize("route", ["d01", "--met-em", "--wrfinput"])
def test_an_unmarked_strict_checkpoint_of_a_right_route_is_restored(route, strict, tmp_path):
    """These were right in every release: the restore itself asks for no mark."""
    from gpuwm.io import restart
    grid_id = 1 if route == "d01" else 2
    _, dc, state = _prepared(grid_id)
    _, _, fresh = _prepared(grid_id)
    cfg = replace(dc.run, specified=False, nested=False)   # no boundary tables to attach
    with strict() as patch:
        diagnostics.update_diagnostics(state, cfg.hypsometric_opt)
        state.scratch(state.mup.shape, "wrf_exact_muts")[...] = 9.0e4
        state._wrf_mass_carriers_ready = True
        with patch.context() as old:
            old.setattr(restart, "strict_theta_header", lambda manifest: {})
            path = restart.write_restart(tmp_path / "checkpoint.npz", state, cfg, tree_header=(
                {} if route == "d01" else {"parent_id": 1, "experiment_fingerprint_components": {"route": route}}))
        assert restart.unmarked_strict_theta(restart.read_restart_header(path))
        diagnostics.update_diagnostics(fresh, cfg.hypsometric_opt)
        fresh.scratch(fresh.mup.shape, "wrf_exact_muts")
        fresh.thp[...] = 0.0
        restart.restore_restart(path, fresh, cfg)
        np.testing.assert_array_equal(fresh.thp, state.thp)
        marked = restart.write_restart(tmp_path / "new.npz", state, cfg)
        assert not restart.unmarked_strict_theta(restart.read_restart_header(marked))


def _child_folder(folder, *, starts=(0,), tiles=None):
    """A downscaled child's folder; ``starts`` are hours before its checkpoint."""
    folder.mkdir()
    (folder / "downscale-plan.json").write_text(json.dumps(
        {"tiles": tiles, "streaming": {"mode": "streamed" if tiles else "resident"}}), encoding="utf-8")
    lines = [json.dumps({"event": "stage_started", "stage": stage,
                         "emitted_unix_ms": int((WRITTEN.timestamp() - 3600.0 * hours - 1.0) * 1000)})
             for hours in starts for stage in ("initialize", "forecast")]
    (folder / "events.jsonl").write_text("\n".join([*lines, '{"event": "stage_st']), encoding="utf-8")
    return folder / "gpuwmrst_d02_1974-04-03_12_30_00.npz"


TILES = {"mode": "on", "store": "host"}


@pytest.mark.parametrize("header,folder", [
    pytest.param(_header(**RESIDENT), {}, id="without tiles"),
    pytest.param(_header(), {"tiles": TILES, "starts": (5, 1)}, id="with tiles, continued once")])
def test_a_child_that_ran_wrong_is_refused_by_both_doors(header, folder, tmp_path, monkeypatch):
    from gpuwm import offline_child_resume, offline_child_warm
    from gpuwm.io import restart
    from gpuwm.offline_child import OfflineChildContractError
    path = _child_folder(tmp_path / "child", **folder)
    monkeypatch.setattr(restart, "read_restart_header", lambda _: header)
    monkeypatch.setattr(restart, "_require_config_match", lambda *a, **_: None)
    with pytest.raises(OfflineChildContractError, match="wrong temperature.*without --restart and with a new --out"):
        offline_child_resume.admit_child_checkpoint(path, SimpleNamespace(dt=15.0), steps=240, requested="latest")
    monkeypatch.setattr(offline_child_warm, "_load", lambda _: (header, {}))
    with pytest.raises(offline_child_warm.WarmStartRefusal, match="wrong temperature"):
        offline_child_warm.apply_warm_start(None, None, None, checkpoint=path, shift=(0, 0), strip=None)


@pytest.mark.parametrize("header,folder", [
    pytest.param(_header(), {"tiles": TILES}, id="with tiles, never continued"),
    pytest.param(_header(), {"tiles": TILES, "starts": (5, -1)}, id="written before the child was continued"),
    pytest.param(_header(**RESIDENT), {"tiles": {**TILES, "store": "device"}}, id="tile store on the card"),
    pytest.param(_header(marked=True, **RESIDENT), {"starts": (5, 1)}, id="with the mark"),
    pytest.param(_header(exact=False, **RESIDENT), {"starts": (5, 1)}, id="default mode")])
def test_a_right_child_checkpoint_goes_on(header, folder, tmp_path):
    from gpuwm.offline_child_resume import wrong_strict_child
    assert wrong_strict_child(_child_folder(tmp_path / "child", **folder), header) is None
