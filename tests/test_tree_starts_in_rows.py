"""`gpuwm run` builds the domains of a tree that step in tiles in host memory, their physics a few rows at a time.

THE BREAKAGE: every such domain was first built whole on the card and only then moved, so on 8 to 16 GB a nested run
that fits in tiles stopped before its first step.
"""
from __future__ import annotations

import sys
from contextlib import nullcontext
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest

from gpuwm.core import model, tiles_runtime

GIB = 1024 ** 3
RUN = dict(ifire=0, chem_sets="", dfi_opt=0, sst_update=0, aercu_opt=0, madwrf_opt=0, madwrf_cldinit=0, nx=5, ny=9, nz=3)


def _domain(grid_id, parent_id=0, **run):
    return SimpleNamespace(grid_id=grid_id, parent_id=parent_id, run=SimpleNamespace(**{**RUN, **run}), tiles=None, follow=None)


def _tiles(*domains, streamed=(1, 2), outdir="out", **exp):
    decisions = {dc.grid_id: SimpleNamespace(stream=dc.grid_id in streamed, store="host", detail={}) for dc in domains}
    exp = SimpleNamespace(**{"domains": domains, "tiles": None, "nudging": None, "domain_start_time": lambda _gid: None,
                             **exp})
    return tiles_runtime.runtime_tiles(exp, decisions, outdir=outdir)


def test_a_domain_in_tiles_starts_in_rows_and_one_on_the_card_does_not():
    root, nest = _domain(1), _domain(2, 1)
    tiles = _tiles(root, nest, streamed=(1,))
    assert tiles.starts_in_rows(root) and not tiles.starts_in_rows(nest)
    # The doors that restore whole domains and move them name no folder.
    assert not _tiles(root, nest, outdir=None).starts_in_rows(root)


@pytest.mark.parametrize("change", [dict(ifire=2, chem_sets="smoke"), dict(aercu_opt=1)])
def test_what_is_laid_over_the_whole_domain_builds_that_domain_whole(change):
    root, nest = _domain(1, **change), _domain(2, 1)
    tiles = _tiles(root, nest)
    assert not tiles.starts_in_rows(root) and tiles.starts_in_rows(nest)


def test_a_domain_whose_sea_is_updated_starts_in_rows():
    """gpuwm domain writes sst_update = 1 for every run over 24 h, also for a domain too large for the card."""
    outer, nest = _domain(1, sst_update=1), _domain(2, 1, sst_update=1)
    tiles = _tiles(outer, nest)
    assert tiles.starts_in_rows(outer) and tiles.starts_in_rows(nest)


@pytest.mark.parametrize("change", [dict(madwrf_opt=2), dict(madwrf_cldinit=1), dict(chem_sets="dust"),
                                    dict(dfi_opt=3)])
def test_what_is_worked_column_by_column_or_in_tiles_lets_its_domain_start_in_rows(change):
    assert _tiles(_domain(1, **change)).starts_in_rows(_domain(1, **change))


def test_nudging_builds_its_domains_whole_and_routed_water_starts_in_rows(monkeypatch):
    from gpuwm.hydro import runtime as hydro
    root = _domain(1)
    assert not _tiles(root, nudging=object()).starts_in_rows(root)
    monkeypatch.setattr(hydro, "current_settings", lambda: {"enabled": True})
    assert _tiles(root).starts_in_rows(root)


def _priced(monkeypatch, *, workspace=1):
    """Every domain takes 4 GiB of state, 2 of physics and, the outer one, 1 of boundary tables."""
    from gpuwm.core import preflight

    sizes = lambda grid_id: {"state": 4 * GIB, "physics": 2 * GIB, "lbc": GIB if grid_id == 1 else 0}
    monkeypatch.setattr(preflight, "admission_estimate", lambda exp, **_k: SimpleNamespace(
        workspace_bytes=workspace * GIB, domains=tuple(
            SimpleNamespace(grid_id=dc.grid_id, category_bytes=sizes(dc.grid_id).get) for dc in exp.domains)))


def test_a_start_that_needs_a_domain_whole_is_refused_before_it_begins(monkeypatch, capsys):
    """THE BREAKAGE: only the windows were priced, and the run stopped out of memory in its start."""
    from gpuwm.ingest.memory_refusal import ResidentMemoryRefused

    _priced(monkeypatch)
    root, nest = _domain(1), _domain(2, 1, aercu_opt=1)
    tiles = _tiles(root, nest)
    # The nest whole (6), the shared workspace (1); the outer domain is in host memory by then.
    tiles.admit_whole_starts(machine=SimpleNamespace(vram_bytes=7 * GIB))
    assert "d02 in tiles, whole on the card for the start because of the monthly aerosol of the cumulus scheme (aercu_opt): 7.00 GiB" in capsys.readouterr().out
    with pytest.raises(ResidentMemoryRefused, match=r"(?s)needs 7\.00 GiB.*a run without the monthly aerosol of the cumulus scheme") as refused:
        tiles.admit_whole_starts(machine=SimpleNamespace(vram_bytes=7 * GIB - 1))
    assert refused.value.need_bytes == 7 * GIB
    # A domain that stays on the card is there too, and a card nobody read refuses nothing.
    beside = _tiles(root, nest, streamed=(2,))
    with pytest.raises(ResidentMemoryRefused, match="14.00 GiB"):
        beside.admit_whole_starts(machine=SimpleNamespace(vram_bytes=13 * GIB))
    beside.admit_whole_starts(machine=None)


def test_a_fire_has_its_own_grid_on_the_card_for_the_start_and_not_its_domain(monkeypatch, capsys):
    """THE BREAKAGE: a fire put the whole of its domain on the card, state and physics, for a few planes of its own."""
    from gpuwm.core import fire_rows
    from gpuwm.ingest.memory_refusal import ResidentMemoryRefused

    _priced(monkeypatch)
    fire = dict(ifire=2, sr_x=4, sr_y=4, nfmc=5)
    root, nest = _domain(1), _domain(2, 1, **fire)
    tiles = _tiles(root, nest)
    assert tiles.starts_in_rows(nest) and fire_rows.fires_after_rows(tiles.exp, {1, 2}) == {2: fire_rows.fire_bytes(nest.run)}
    monkeypatch.setattr(fire_rows, "fire_bytes", lambda _cfg: 3 * GIB)
    tiles.admit_whole_starts(machine=SimpleNamespace(vram_bytes=4 * GIB))       # with the shared radiation workspace
    assert "d02 in tiles, its fire grid whole on the card for the start: 4.00 GiB" in capsys.readouterr().out
    with pytest.raises(ResidentMemoryRefused, match=r"(?s)fire grid 3\.00 GiB.*coarser fire grid \(sr_x, sr_y\)"):
        tiles.admit_whole_starts(machine=SimpleNamespace(vram_bytes=4 * GIB - 1))


def test_the_rows_of_a_domain_are_built_without_its_fire_which_follows_them():
    from gpuwm.core import fire_rows

    for run, later in ((dict(ifire=2), True), (dict(ifire=0), False), (dict(ifire=2, chem_sets="smoke"), False),
                       (dict(ifire=2, fmoist_run=True, sf_sfclay_physics=0, sf_surface_physics=0), False),
                       (dict(ifire=2, fmoist_run=True, sf_sfclay_physics=1, sf_surface_physics=2), True)):
        cfg = _domain(1, **run).run
        with fire_rows.fire_after_rows(cfg) as lay:
            assert (fire_rows.FIRE_COMES_LATER.get() == []) is later and (lay is not None) is later
            assert lay is None or lay.func is fire_rows.lay_fire and lay.args == (cfg,)
        assert fire_rows.FIRE_COMES_LATER.get() is None


def test_every_door_that_reads_a_prepared_file_lays_the_fire_over_the_finished_rows(monkeypatch):
    """THE BREAKAGE: each group of rows made a fire of its own, with its terrain cut off at the edges of the group."""
    from gpuwm.core import fire_rows
    from gpuwm.ingest import prepared_store

    built = []
    monkeypatch.setattr(prepared_store, "_store_from_prepared_cache_once", lambda path, **given: built.append(
        (fire_rows.FIRE_COMES_LATER.get(), given)) or "store")
    grid = SimpleNamespace(_rust_spec=lambda: "the grid")
    for run in (dict(ifire=2), dict(ifire=0)):
        assert prepared_store.store_from_prepared_cache("cache", cfg=_domain(1, **run).run, grid=grid) == "store"
    (later, burning), (never, plain) = built
    assert later == [] and burning["after_rows"].keywords["grid_spec"]() == "the grid"
    assert never is None and "after_rows" not in plain


def test_a_fire_reads_the_roughness_from_before_the_land_scheme_began(monkeypatch):
    """THE BREAKAGE: started after the rows, a fire over RUC land took the roughness the land scheme's start had
    written over the map's (up to 0.7 m apart), where a fire on the card had read the map's."""
    from gpuwm.core.fire_rows import FIRE_COMES_LATER, fire_after_rows
    from gpuwm.ingest.prepared_store import _StoreFill
    from tilestream import driver, hoststore, physics_inventory

    monkeypatch.setattr(driver, "geography_inventory", lambda _state: {})
    monkeypatch.setattr(physics_inventory, "carrier_scalars", lambda _state: {})
    monkeypatch.setattr(hoststore, "check_allocatable", lambda *_a, **_k: False)
    monkeypatch.setattr(hoststore, "alloc_pinned_array", np.empty)
    whole = np.arange(9 * 5, dtype=np.float32).reshape(9, 5)
    with fire_after_rows(_domain(1, ifire=2).run):
        fill = _StoreFill(9, 9, 5, inventory_fn=lambda state, _names: {"fields/tsk": state.tsk}, budget_bytes=None,
                          log=lambda _line: None)
        for index, (j0, rows) in enumerate(((0, 4), (4, 5))):
            first, stop = max(0, j0 - 2), min(9, j0 + rows + 2)
            FIRE_COMES_LATER.get().append(whole[first:stop])          # as gpuwm.core.physics hands it on
            fill.take(SimpleNamespace(tsk=-whole[first:stop]), index, j0, rows, south=j0 - first, height=stop - first)
        assert FIRE_COMES_LATER.get() == []
    assert np.array_equal(fill.fire_roughness, whole) and np.array_equal(fill.store["fields/tsk"], -whole)


def test_a_users_limit_for_tiles_holds_for_the_start(monkeypatch):
    from gpuwm.ingest.memory_refusal import ResidentMemoryRefused

    _priced(monkeypatch, workspace=0)
    tiles = _tiles(_domain(1, aercu_opt=1), tiles=SimpleNamespace(vram_budget_bytes=6 * GIB))
    with pytest.raises(ResidentMemoryRefused, match="the limit for tiles leaves 6.00 GiB"):
        tiles.admit_whole_starts(machine=SimpleNamespace(vram_bytes=20 * GIB))


def test_a_door_that_has_all_domains_whole_at_once_counts_them_together(monkeypatch):
    from gpuwm.ingest.memory_refusal import ResidentMemoryRefused

    _priced(monkeypatch)
    exp = SimpleNamespace(domains=(_domain(1), _domain(2, 1), _domain(3, 2)), tiles=None)
    said = []
    ask = lambda free: tiles_runtime.admit_whole_starts(
        exp, {1: "a fire (ifire)", 2: "a fire (ifire)"}, {3}, machine=SimpleNamespace(vram_bytes=free * GIB),
        together=True, log=lambda line, **_k: said.append(line))
    ask(20)
    assert len(said) == 1 and said[0].startswith("note: d01 and d02 in tiles") and "20.00 GiB" in said[0]
    with pytest.raises(ResidentMemoryRefused):
        ask(19)


def test_a_run_without_such_a_start_is_not_priced_again(monkeypatch):
    from gpuwm.core import preflight

    monkeypatch.setattr(preflight, "admission_estimate", lambda *_a, **_k: pytest.fail("priced"))
    _tiles(_domain(1)).admit_whole_starts(machine=SimpleNamespace(vram_bytes=1))


def test_a_nest_in_tiles_keeps_the_place_its_analysis_is_interpolated_in():
    """Only its state is built elsewhere: the interpolation and the adjustment to the blended terrain stay there."""
    silent, pinned = SimpleNamespace(preprocess_backend=None), SimpleNamespace(preprocess_backend="cuda")
    assert model._nest_start_backends(silent, split=False) == {}
    assert model._nest_start_backends(silent, split=False, in_rows=True) == {
        "state_backend": "store", "thermal_on_card": True}
    assert model._nest_start_backends(pinned, split=False, in_rows=True) == {
        "state_backend": "store", "thermal_on_card": True, "preprocess_backend": "cuda"}
    # A nest cut over cards as well: adjusted by the processors it started from another temperature and vapour than on
    # one card, and was another forecast after 20 minutes.
    assert model._nest_start_backends(silent, split=True) == {
        "state_backend": "store", "thermal_on_card": True, "preprocess_backend": "cpu"}
    assert model._nest_start_backends(pinned, split=True) == {
        "state_backend": "store", "thermal_on_card": True, "preprocess_backend": "cuda"}


@pytest.mark.parametrize("rows", [1, 4, 100])
def test_a_nest_in_host_memory_is_adjusted_by_the_cards_kernel_row_by_row(monkeypatch, rows):
    """THE BREAKAGE: the processors' form gave other words in half the cells, and the nest was another forecast."""
    from gpuwm.core import nest_interp

    cupy = ModuleType("cupy")
    cupy.asarray, cupy.asnumpy = np.array, np.asarray
    monkeypatch.setitem(sys.modules, "cupy", cupy)
    nz, ny, nx = 3, 9, 5
    whole = np.arange(nz * ny * nx, dtype=np.float32).reshape(nz, ny, nx)
    heat, vapour, pressure = whole.copy(), whole + 1000, whole + 2000
    mass = np.arange(ny * nx, dtype=np.float32).reshape(ny, nx)
    heights = []

    def kernel(mub, saved, c3, c4, p_top, th, pp, qv, *, use_theta_m):
        assert (p_top, use_theta_m, c3.shape, c4.shape) == (5e3, 1, (nz,), (nz,))
        heights.append(th.shape[1])
        th += mub + 2 * saved + c3[:, None, None]
        qv += pp

    monkeypatch.setattr(nest_interp, "adjust_tempqv", kernel)
    monkeypatch.setattr(nest_interp, "ADJUST_ROWS_BYTES", 3 * nz * nx * 4 * rows)
    c3 = np.arange(nz, dtype=np.float32)
    nest_interp.adjust_tempqv_by_rows(mass, 10 * mass, c3, c3, 5e3, heat, pressure, vapour, use_theta_m=1)
    assert np.array_equal(heat, whole + 21 * mass + c3[:, None, None]) and np.array_equal(vapour, 2 * whole + 3000)
    assert max(heights) == min(rows, ny) and sum(heights) == ny


@pytest.mark.parametrize("rows", [1, 3, 99])
def test_a_nest_in_host_memory_is_balanced_by_the_cards_exact_maths(monkeypatch, rows):
    """Red before: with the exact mode the host library's words, 0.1 Pa of column mass beside the nest on the card."""
    from gpuwm.core import diagnostics
    from gpuwm.ingest import host_arrays

    nz, ny, nx = 4, 7, 5
    whole = np.arange(nz * ny * nx, dtype=np.float32).reshape(nz, ny, nx)
    column = np.arange(nz, dtype=np.float32)
    state = SimpleNamespace(
        thp=whole.copy(), php=np.zeros((nz + 1, ny, nx), np.float32), qv=None, thb=column, phb=np.zeros(nz + 1, np.float32),
        dphb_resid=column, alb=whole + 1, pb=whole + 2, mup=whole[0] + 3, mub2d=whole[1] + 4, p_top=5e3, use_theta_m=1,
        **{name: column for name in ("rdnw", "c1h", "c2h", "c3h", "c4h", "c3f", "c4f", "dc3f", "dc4f")},
        **{name: np.full((nz, ny, nx), -1, np.float32) for name in ("p", "al", "alt", "p_perturbation")})
    monkeypatch.setitem(sys.modules, "cupy", SimpleNamespace(
        asarray=lambda value: value.view(_OnCard), asnumpy=np.asarray, empty_like=lambda value: np.empty_like(value).view(_OnCard)))
    heights, balance = [], diagnostics.update_diagnostics

    def kernel(part, hypsometric_opt, *, preparation):
        assert isinstance(part.p, _OnCard) and (hypsometric_opt, preparation, part.p_top, part.use_theta_m) == (2, True, 5e3, 1)
        heights.append(part.p.shape[1])
        part.p[...] = part.thp + part.mup + part.mub2d + part.thb[:, None, None]
        part.al[...], part.alt[...], part.p_perturbation[...] = part.alb, 2 * part.alb, part.p - part.pb

    monkeypatch.setattr(diagnostics, "update_diagnostics", kernel)
    monkeypatch.setattr(diagnostics, "DIAGNOSTICS_ENABLED", True)
    monkeypatch.setattr(diagnostics, "DIAGNOSTICS_ROWS_BYTES", 12 * (nz + 1) * nx * 4 * rows)
    balance(state, 2, preparation=True, on_card=True)
    right = whole + (whole[0] + 3) + (whole[1] + 4) + column[:, None, None]
    assert np.array_equal(state.p, right) and np.array_equal(state.p_perturbation, right - state.pb)
    assert np.array_equal(state.al, state.alb) and np.array_equal(state.alt, 2 * state.alb)
    assert max(heights) == min(rows, ny) and sum(heights) == ny
    # Without the exact mode, and for a start nobody holds on a card, the host library as before.
    asked = []
    monkeypatch.setattr(host_arrays, "equation_of_state", lambda *args: asked.append(args))
    balance(state, 2, preparation=True)
    monkeypatch.setattr(diagnostics, "DIAGNOSTICS_ENABLED", False)
    balance(state, 2, preparation=True, on_card=True)
    assert len(asked) == 2 and sum(heights) == ny


def test_a_nest_hands_its_balance_the_place_its_start_belongs_to():
    """Both balances of a nest's start: before the fit to the terrain and after it."""
    import ast
    import inspect

    from gpuwm.ingest import nest_init
    for function in (nest_init.finalize_prepared_child, nest_init._adjust_and_rederive):
        calls = [node for node in ast.walk(ast.parse(inspect.getsource(function)))
                 if isinstance(node, ast.Call) and getattr(node.func, "id", None) == "update_diagnostics"]
        assert calls and all(any(word.arg == "on_card" and word.value.id == "thermal_on_card" for word in call.keywords)
                             for call in calls)


class _OnCard(np.ndarray):
    """Stands for an array on the card."""


@dataclass(frozen=True)
class _Input:
    physics: object


@dataclass(frozen=True)
class _Case:
    cfg: object
    store_input: object
    initial_result: object
    streamed_store: object = None
    initialization_receipt: object = None


def test_the_case_is_sealed_then_stored_and_its_files_are_gone(monkeypatch, tmp_path):
    from gpuwm.core import streaming
    from gpuwm.ingest import case_store, grib

    # The real module with one answer changed, so a call it does not have stops here and not on a card.
    cupy = pytest.importorskip("cupy")
    monkeypatch.setattr(cupy.cuda.runtime, "getDevice", lambda: 3)
    order, seen = [], {}
    root = _domain(1)
    tiles = _tiles(root, outdir=tmp_path)
    monkeypatch.setattr(case_store, "initialization_resources", lambda _options, device_id: {"card": device_id})
    monkeypatch.setattr(grib, "clear_forcing_caches", lambda: order.append("decode let go"))

    monkeypatch.setattr(case_store, "case_slabs", lambda prepared, *, valid_time, decision: ("sealed file", {}))

    def build(prepared, *, valid_time, decision, options, slabs):
        order.append("stored")
        assert slabs == ("sealed file", {})
        assert Path(seen["request"].path).parent.is_dir() and decision is tiles.decisions[1]
        bundle = SimpleNamespace(scalars={"elapsed_seconds": 0.0})
        return _Case(prepared.cfg, None, prepared.initial_result, bundle, {"schema": "x"}), bundle

    monkeypatch.setattr(case_store, "build_case_store", build)
    view = SimpleNamespace(elapsed_seconds=0.0)
    monkeypatch.setattr(streaming, "host_store_view", lambda bundle, cfg, scratch_scope: view)

    def seal(request):
        order.append("sealed")
        seen["request"] = request
        assert request.resources == {"card": 3} and not request.single_domain_pbl_cadence
        return _Case(root.run, _Input(lambda *a, **k: None), SimpleNamespace(state=None, note="kept"))

    prepared = tiles.case_in_host_memory(root, seal, valid_time=datetime(2024, 5, 21))
    assert order == ["sealed", "decode let go", "stored"]
    assert prepared.initial_result.state is view and prepared.streamed_store is None
    assert prepared.initialization_receipt["forcing_clock"] == "DomainClock"
    assert list(tmp_path.iterdir()) == []
    # The run keeps the case without a second name for the state.
    assert tiles.without_state(prepared).initial_result.state is None
    assert tiles.without_state(prepared).initial_result.note == "kept"
    # A nest that starts later has its windows cut at its own clock.
    view.elapsed_seconds = 3600.0
    tiles.keep_time(SimpleNamespace(cfg=root, state=view))
    assert tiles._stores[1].scalars["elapsed_seconds"] == 3600.0


def test_the_physics_of_some_rows_has_what_the_tree_adds_to_a_whole_domain(monkeypatch):
    """The radiation work memory the run shares, and the planes a nest that follows a storm reads."""
    from gpuwm.core import radiation_composition, uh_diag

    monkeypatch.setattr(uh_diag, "declared_tracker_slots", lambda _exp: {1: ("follow_d02",)})
    attached, planes = [], []
    monkeypatch.setattr(radiation_composition, "attach_modern_workspace", lambda *pair: attached.append(pair))
    state = SimpleNamespace(physics=SimpleNamespace(radiation_callable="radiation"),
                            scratch=lambda shape, slot: planes.append((shape, slot)))
    tiles, called = _tiles(_domain(1)), []
    physics = tiles._physics_of_rows(1, lambda *a, **k: called.append((a[1].ny, k)), "shared")
    physics(SimpleNamespace(state=state), SimpleNamespace(nx=5, ny=4), row_start=2, domain_rows=9)
    assert called == [(4, {"row_start": 2, "domain_rows": 9})]
    assert attached == [("radiation", "shared")] and planes == [((4, 5), "follow_d02")]


@pytest.mark.parametrize("in_rows", [False, True])
def test_a_later_start_in_rows_is_not_charged_a_whole_nest(monkeypatch, in_rows):
    from gpuwm.core import ozone_contract, preflight, resident_admission
    from gpuwm.ingest import nest_init, preparation_price

    monkeypatch.setattr(nest_init, "_initial_snapshot", lambda *_a: object())
    monkeypatch.setattr(preflight, "eclipse_window_of", lambda *_a: None)
    monkeypatch.setattr(preflight, "physics_array_shapes", lambda *_a, **_k: {"a": (3, 4, 5)})
    monkeypatch.setattr(ozone_contract, "cam_ozone_domain_ids", lambda _exp: ())
    terms = dict(model_state=100, physics=240, forcing_analysis=30, vertical_setup=20, setup_residual=5, pool_headroom=7)
    monkeypatch.setattr(preparation_price, "price_nest_activation", lambda *_a, **_k: SimpleNamespace(
        terms=terms, stage="start"))
    charged = {}
    monkeypatch.setattr(resident_admission, "admit", lambda _what, named, **_k: charged.update(named))
    node = SimpleNamespace(cfg=SimpleNamespace(grid_id=2, run=SimpleNamespace(), start_time=datetime(2024, 5, 21)))
    model._admit_nest_activation(node, None, SimpleNamespace(domain_start_time=lambda _gid: datetime(2024, 5, 21)),
                                 in_rows=in_rows)
    assert ("model state" in charged) is not in_rows and ("physics" in charged) is not in_rows
    assert charged["forcing analysis on the nest's grid"] == 30


def test_the_view_of_a_store_carries_its_boundaries(monkeypatch):
    from gpuwm.core import streamed_relocation, streaming

    cupy = ModuleType("cupy")
    cupy.zeros = np.zeros
    monkeypatch.setitem(sys.modules, "cupy", cupy)
    made = {}
    monkeypatch.setattr(streamed_relocation.StreamedChildReconstruction, "_facade", staticmethod(
        lambda *_a, scratch_allocator: made.setdefault("view", SimpleNamespace(scratch=scratch_allocator))))
    bundle = SimpleNamespace(template=None, store={}, geography={}, scalars={}, boundaries="tables")
    entered = []

    def scope():
        entered.append(1)
        return nullcontext()

    view = streaming.host_store_view(bundle, None, scratch_scope=scope)
    assert view.lateral_boundaries == "tables" and entered == []
    assert view.scratch((2, 3), "slot").dtype == np.float32 and entered == [1]


@pytest.mark.parametrize("variant", ("rte-rrtmgp", "rrtmg_legacy"))
def test_the_rows_of_a_nest_take_the_domain_the_experiment_holds(monkeypatch, tmp_path, variant):
    """Beside legacy RRTMG's ozone the experiment makes the domains in tiles anew; the rows kept the one they had
    handed in, and the nest stopped at its start with "child_dc must be the experiment's DomainConfig"."""
    from dataclasses import replace
    from datetime import datetime

    from gpuwm import runtime
    from gpuwm.config import RunConfig
    from gpuwm.core import streaming
    from gpuwm.experiment import experiment_from_run_config
    from gpuwm.ingest import case_store

    run = RunConfig(nx=28, ny=28, nz=12, dx=3000., dy=3000., ztop=16000., dt=3., run_seconds=30.)
    exp = experiment_from_run_config(run, datetime(2000, 6, 1, 12))
    nest = replace(exp.root, grid_id=2, parent_id=1, parent_grid_ratio=3, i_parent_start=8, j_parent_start=8,
                   tiles=streaming.StreamingOptions(mode="on", tile_nx=8, tile_ny=8),
                   run=replace(run, nx=16, ny=16, dx=1000., dy=1000., dt=1., ra_lw_physics=4, ra_sw_physics=4,
                               ra_rrtmg_variant=variant, o3input=2))
    exp = replace(exp, domains=(exp.root, nest))
    seen = []

    def prepare(slab, child_dc, *, exp, **_kwargs):
        seen.append((exp.domain(child_dc.grid_id) is child_dc, child_dc.run.ny))

    monkeypatch.setattr(runtime, "prepare_child_case", prepare)
    monkeypatch.setattr(runtime, "declared_constant_glw", lambda exp: None)
    monkeypatch.setattr(runtime, "current_sampling_contract", lambda: {})
    monkeypatch.setattr(runtime.GeogSelection, "from_case_data", classmethod(
        lambda cls, data, domain_id: SimpleNamespace(landuse_global_attrs=lambda: {})))
    monkeypatch.setattr(case_store, "_write_case_cache", lambda *a, **k: ({}, {}))
    monkeypatch.setattr(case_store, "_physics_soil", lambda surface: SimpleNamespace())
    ice = np.zeros((16, 16), bool)
    prepared = case_store.seal_child_case(
        SimpleNamespace(path=tmp_path / "c", admissions=(), backend="store"),
        SimpleNamespace(real=SimpleNamespace(state=None), horizontal={}, grid=None, static_fields={},
                        soil=SimpleNamespace(sea_ice_cells=ice, snow_water=np.zeros((16, 16)))),
        exp.domain(2), exp=exp, data=None, forcing_times=(datetime(2024, 2, 3),), radiation_parent=None)
    prepared.store_input.physics(SimpleNamespace(state=None), replace(exp.domain(2).run, ny=6), {}, {}, {}, {}, None,
                                 None, row_start=0, domain_rows=16)
    assert seen == [(True, 6)]
