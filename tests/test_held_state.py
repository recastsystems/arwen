"""The names the first-step check of a tiled run lets pass, against the code that makes them harmless."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from tilestream import held_state


class _Owner:
    __module__ = "gpuwm.core.a_scheme"

    def __init__(self, **values):
        vars(self).update(values)


def _state(**values):
    """A buffer of 6 x 8 columns with a driver and one scheme."""
    state = _Owner(p=np.zeros((3, 6, 8), np.float32), scheme=_Owner(**values), _scratch={})
    return state


def _found(state, step, geography=None):
    held = held_state.HeldState(state, {"p": state.p}, geography or {})
    held.before()
    step(state)
    return {kind: sorted(rows) for kind, rows in held.after().items() if rows}


def test_a_count_a_device_word_and_a_kept_plane_are_named():
    latitude = np.linspace(30.0, 40.0, 48, dtype=np.float32).reshape(6, 8)

    def step(state):
        state.scheme.calls += 1
        state.scheme.words[0] += 1
        state.scheme.season = np.deg2rad(latitude)

    state = _state(calls=0, words=np.zeros(3, np.float32))
    assert _found(state, step, {"radiation/latitude_deg": latitude}) == {
        "place": ["_Owner.season"], "value": ["_Owner.calls"], "word": ["_Owner.words"]}


def test_what_travels_and_what_does_not_move_are_not_named():
    latitude = np.linspace(30.0, 40.0, 48, dtype=np.float32).reshape(6, 8)
    state = _state(calls=3, words=np.ones(3, np.float32), latitude_deg=latitude)
    assert _found(state, lambda state: state.p.fill(1.0), {"radiation/latitude_deg": latitude}) == {}


def test_a_slot_of_the_work_memory_goes_by_its_own_name():
    from gpuwm.core.state import DomainState

    state = DomainState.__new__(DomainState)
    state.p = np.zeros((3, 6, 8), np.float32)
    state._scratch = {"a_count": np.zeros(1, np.int32), "a_table": np.ones(4, np.float32)}

    def step(state):
        state._scratch["a_count"] += 1

    assert _found(state, step) == {"word": ["DomainState._scratch.a_count"]}


@pytest.mark.parametrize("parts", [True, False])
def test_a_call_of_the_bins_writes_its_small_words_before_it_reads_them(monkeypatch, parts):
    """mp_physics = 30 in tiles: the log said that it was not known whether a later step reads fsbm_counts, fsbm_listed,
    fsbm_pointers and fsbm_dims.  The scheme's own launch runs here with a stand-in for the card, on work memory full of
    rubbish: for another window of a buffer, and for a domain of another size."""
    import sys
    import types

    from gpuwm.core import fast_sbm_condense, fast_sbm_cuda as sbm, health_ledger    # noqa: F401
    from gpuwm.core.state import DomainState

    card = types.ModuleType("cupy")
    card.asarray, card.asnumpy, card.empty = np.asarray, np.asarray, np.empty
    card.cuda = SimpleNamespace(runtime=SimpleNamespace(getDevice=lambda: 0))
    monkeypatch.setitem(sys.modules, "cupy", card)
    seen, now = [], SimpleNamespace(kept=None, dims=None, first=0, turn=0)

    def launched(name):
        def run(grid, block, args):
            seen.append(name)
            kept = now.kept
            assert kept["fsbm_dims"].tolist() == list(now.dims)
            assert kept["fsbm_pointers"].tolist() == [now.first + at for at in range(len(sbm.STATE_FIELDS))]
            if name == "fsbm_growth_open_f32":
                assert not kept["fsbm_counts"].any()
                kept["fsbm_counts"][:] = now.turn
            if name in ("fsbm_collide_key_f32", "fsbm_collide_sure_f32"):
                assert not kept["fsbm_listed"].any()
                kept["fsbm_listed"][:] = (3, 0) if name == "fsbm_collide_key_f32" else (0, now.turn)
        return run

    monkeypatch.setattr(sbm, "by_cells", lambda: parts)
    monkeypatch.setattr(sbm, "module", lambda device: SimpleNamespace(get_function=launched))
    monkeypatch.setattr(sbm, "tables", lambda device: (None, 0, 0, 0))
    monkeypatch.setattr(sbm, "fixed_numbers", lambda device: (0, 0))
    monkeypatch.setattr(fast_sbm_condense, "bin_numbers", lambda device: (0, 0))

    def domain(nx, ny):
        state = DomainState.__new__(DomainState)
        state.p, state._scratch = np.zeros((4, ny, nx), np.float32), {}

        def scratch(shape, name, dtype):
            rubbish = state._scratch.setdefault(name, np.full(shape, 99, dtype))
            assert (rubbish.shape, rubbish.dtype) == (tuple(shape), np.dtype(dtype))
            return rubbish

        def step(state, last_x=nx - 1):
            now.turn += 1
            now.kept, now.first = state._scratch, 1000 * now.turn
            memory = (1, nx, 1, ny, 1, 4) if parts else (0, nx + 1, 0, ny + 1, 1, 5)
            now.dims = (1, nx + 1, 1, ny + 1, 1, 5, *memory, 2, last_x, 2, ny - 1, 1, 4)
            fields = {name: SimpleNamespace(dtype=np.dtype(np.float32), data=SimpleNamespace(ptr=now.first + at),
                                            flags=SimpleNamespace(c_contiguous=True, f_contiguous=True))
                      for at, name in enumerate(sbm.STATE_FIELDS)}
            sbm.launch(now.turn, 1.0, 1000.0, 1000.0, now.dims, fields, scratch, masses=False, columns=(nx - 2) * (ny - 2))
        return state, step

    for nx, ny in ((14, 12), (20, 11)):
        state, step = domain(nx, ny)
        step(state)
        assert _found(state, lambda state: step(state, last_x=nx - 3)) == {}
        small = {name for name, words in state._scratch.items() if words.size <= held_state._WORDS}
        assert small == {"fsbm_dims", "fsbm_pointers", *(("fsbm_listed", "fsbm_counts") if parts else ())}
    assert ("fsbm_collide_sure_f32" if parts else "fsbm_columns_f32") in seen


def test_a_family_of_work_arrays_goes_by_how_its_names_begin():
    import inspect

    from gpuwm import parent_strip
    from gpuwm.core import chem_state, microphysics, physics_graph
    from gpuwm.da import iau, radar_tten
    from gpuwm.ensemble import stochastic_streaming
    from gpuwm.ocean import windows as ocean_windows
    from tilestream import radar_windows
    from gpuwm.core.state import DomainState

    state = DomainState.__new__(DomainState)
    state.p = np.zeros((3, 6, 8), np.float32)
    state._scratch = {"mp_ring_save_qv_3": np.zeros((1, 8), np.float32), "mp_ring_kept": np.zeros(8, np.float32)}

    def step(state):
        for words in state._scratch.values():
            words += 1

    assert _found(state, step) == {"word": ["DomainState._scratch.mp_ring_kept"]}
    homes = {"DomainState._scratch.mp_ring_save_": (microphysics, "mp_ring_save_"),
             "DomainState.chemdiag_ledger_": (chem_state, "def ledger_attr("),
             "OceanPart.": (ocean_windows, "class OceanPart:"),
             "_Intervals.": (parent_strip, "class _Intervals:"),
             "StepGraph.": (physics_graph, "class StepGraph:"),
             "RadarWindow.": (radar_windows, "class RadarWindow("),
             "DomainState._radar_tten_slab": (radar_tten, 'SLAB_ATTRIBUTE = "_radar_tten_slab"'),
             "IauSweepLease.": (iau, "class IauSweepLease:"),
             "StochasticSweepLease.": (stochastic_streaming, "class StochasticSweepLease:")}
    assert set(homes) == set(held_state.HARMLESS_FAMILIES)
    assert all(words in inspect.getsource(module) for module, words in homes.values())


def test_the_edge_tables_of_a_parent_strip_are_one_series_for_every_window(monkeypatch):
    """A nest on a strip told its user in tiles that _Intervals.pending and _Intervals.previous change (3.1.4 trees)."""
    from gpuwm import parent_strip

    donors = SimpleNamespace(strip=SimpleNamespace(interval=60.0, count=4), options={"backend": "cpu"})
    monkeypatch.setattr(parent_strip._Intervals, "_build", lambda self, i: (i, self.bounds[i]))
    series = parent_strip._Intervals(donors, {})
    series.start_prefetch()
    try:
        assert _found(_state(edges=series), lambda state: state.scheme.edges[1]) == {}
        assert [series[i] for i in (3, 0, 2)] == [(3, (180.0, 240.0)), (0, (0.0, 60.0)), (2, (120.0, 180.0))]
    finally:
        series.close()


def test_what_a_harmless_name_holds_is_not_named_either():
    """The edge tables a window finds before its step may be one copy for the domain, an object of its own."""
    _DeviceLateralBoundaries = type("_DeviceLateralBoundaries", (_Owner,), {"__module__": "gpuwm.ingest.lateral_bc"})
    DomainEdges = type("DomainEdges", (_Owner,), {"__module__": "gpuwm.ingest.edge_copy"})
    state = _state()
    state._lateral_boundary_device = _DeviceLateralBoundaries(_forcing_cell=[DomainEdges(writer=None), 1])

    def step(state):
        state._lateral_boundary_device._forcing_cell[0].writer = 7

    assert _found(state, step) == {}


def _visits(steps, *, planes, monkeypatch, mode=""):
    """A watch over one buffer that serves one window after the other; ``planes`` are their latitudes."""
    monkeypatch.setenv(held_state.MODE_ENV, mode)
    watch, state = held_state.Watch(), _state()
    for number, latitude in enumerate(planes):
        if number in steps.get("begins", (0,)):
            watch.new_step(steps.get("kinds", ("radiation",) * 9)[number])
        if not watch.wants():
            break
        held = watch.before(state, {"p": state.p}, {"radiation/latitude_deg": latitude})
        steps["step"](state.scheme, latitude)
        watch.after(held)
    return watch


SOUTH = np.linspace(30.0, 40.0, 48, dtype=np.float32).reshape(6, 8)
NORTH = SOUTH + 5.0


def _keeps_the_first(scheme, latitude):
    if not hasattr(scheme, "season"):
        scheme.season = np.deg2rad(latitude)


def _makes_it_again(scheme, latitude):
    scheme.season = np.deg2rad(latitude)


def _counts(scheme, latitude):
    scheme.calls = getattr(scheme, "calls", 0) + 1


def test_a_place_of_another_window_stops_the_run(monkeypatch):
    from gpuwm.core.streaming import StreamingRefused

    with pytest.raises(StreamingRefused, match="keeps _Owner.season from one part of the domain to the next"):
        _visits({"step": _keeps_the_first}, planes=(SOUTH, NORTH), monkeypatch=monkeypatch)
    # Windows side by side lie on the same latitudes: the first one further north shows it.
    with pytest.raises(StreamingRefused, match="_Owner.season"):
        _visits({"step": _keeps_the_first}, planes=(SOUTH, SOUTH, SOUTH, NORTH), monkeypatch=monkeypatch)


def test_a_place_that_every_window_makes_again_or_shares_is_no_reason(monkeypatch, capsys):
    watch = _visits({"step": _makes_it_again}, planes=(SOUTH, NORTH, SOUTH), monkeypatch=monkeypatch)
    assert not watch.suspects
    # The next step ends the look at a place on which no window of the step before disagreed.
    watch = _visits({"step": _keeps_the_first, "begins": (0, 3)}, planes=(SOUTH, SOUTH, SOUTH, NORTH),
                    monkeypatch=monkeypatch)
    assert not watch.suspects and capsys.readouterr().out == ""


def test_a_place_on_the_list_stops_no_test_and_still_a_run_that_keeps_it(monkeypatch):
    from gpuwm.core.streaming import StreamingRefused

    monkeypatch.setitem(held_state.COMPARED_PLACES, "_Owner.season", "compared before every use")
    _visits({"step": _makes_it_again}, planes=(SOUTH, NORTH), monkeypatch=monkeypatch, mode="stop")
    with pytest.raises(StreamingRefused, match="_Owner.season"):
        _visits({"step": _keeps_the_first}, planes=(SOUTH, NORTH), monkeypatch=monkeypatch)


def test_a_value_nobody_knows_is_one_line_and_the_run_goes_on(monkeypatch, capsys):
    steps = {"step": _counts, "begins": range(6), "kinds": ("radiation", "ordinary", "cumulus") * 2}
    _visits(steps, planes=(SOUTH, NORTH) * 3, monkeypatch=monkeypatch)
    said = capsys.readouterr().out
    assert said.count("_Owner.calls") == 1 and "The run goes on" in said


def test_in_the_tests_every_name_stops(monkeypatch):
    from gpuwm.core.streaming import StreamingRefused

    for step, name in ((_counts, "calls"), (_keeps_the_first, "season")):
        with pytest.raises(StreamingRefused, match=f"keeps _Owner.{name} from"):
            _visits({"step": step}, planes=(SOUTH, NORTH), monkeypatch=monkeypatch, mode="stop")


def test_the_first_step_of_each_kind_is_looked_at():
    watch = held_state.Watch()
    looked = []
    for kind in ("radiation", "ordinary", "ordinary", "cumulus", "radiation", None):
        watch.new_step(kind)
        looked.append(0)
        while watch.wants():
            state = _state()
            watch.before(state, {"p": state.p}, {})
            looked[-1] += 1
    assert looked == [2, 2, 0, 2, 0, 0]


def test_every_name_on_the_first_list_is_put_back_before_a_window():
    """A name stays on the list only while the setter really sets it."""
    from gpuwm.core.radiation_carriers import CarrierRecord
    from tilestream.physics_inventory import set_carrier_scalars

    restored = []
    record = {"source": "radiation_scheme", "last_update_model_time": 60.0, "step_seconds": 15.0}
    contract = SimpleNamespace(policy="wrf", state=lambda: {"glw": dict(record)}, restore=restored.append)
    driver = SimpleNamespace(call_counts={"radiation": 9}, microphysics_updates=9, _swdd_from_scheme=True,
                             _wrf_rthraten_coupled=True, ysu_nan_guard_fires=5, carriers=contract,
                             radiation_callable=None, fire=None)
    others = {"_nwp_itimestep": 7, "_history_window": 8, "_interval_origin": 9.0, "_native_nwp_prepared": True,
              "_dfi_physics_epoch": 300.0}
    state = SimpleNamespace(elapsed_seconds=990.0, domain_start_offset=990.0, p3_itimestep=9,
                            fast_sbm_itimestep=9, physics=driver, _wrf_mass_carriers_cold=True,
                            _wrf_mass_carriers_ready=False, _wrf_start_diagnostics_carried=False,
                            _lightning_host_clock=None, **dict.fromkeys(others))
    set_carrier_scalars(state, {
        "elapsed_seconds": 60.0, "domain_start_offset": 30.0, "p3_itimestep": 2, "fast_sbm_itimestep": 3,
        "call_counts": {"radiation": 1}, "microphysics_updates": 4, "swdd_from_scheme": False,
        "ysu_nan_guard_fires": 3, "carriers": {"glw": dict(record)}, "surface_radiation_policy": "wrf",
        "wrf_rthraten_coupled": False, "wrf_mass_carriers_cold": False, "wrf_mass_carriers_ready": True,
        "wrf_start_diagnostics_carried": True, "lightning_clock": {"activation": 1.0, "calendar": [2, 3]}, **others})
    put_back = {
        "DomainState.elapsed_seconds": state.elapsed_seconds == 60.0,
        "DomainState.domain_start_offset": state.domain_start_offset == 30.0,
        "DomainState.p3_itimestep": state.p3_itimestep == 2,
        "DomainState.fast_sbm_itimestep": state.fast_sbm_itimestep == 3,
        "PhysicsDriver.call_counts": driver.call_counts == {"radiation": 1},
        "PhysicsDriver.microphysics_updates": driver.microphysics_updates == 4,
        "PhysicsDriver._swdd_from_scheme": driver._swdd_from_scheme is False,
        "PhysicsDriver._wrf_rthraten_coupled": driver._wrf_rthraten_coupled is False,
        "PhysicsDriver.ysu_nan_guard_fires": driver.ysu_nan_guard_fires == 3,
        "DomainState._wrf_mass_carriers_cold": state._wrf_mass_carriers_cold is False,
        "DomainState._wrf_mass_carriers_ready": state._wrf_mass_carriers_ready is True,
        "DomainState._wrf_start_diagnostics_carried": state._wrf_start_diagnostics_carried is True,
        "DomainState._lightning_host_clock": state._lightning_host_clock == {"activation": 1.0, "calendar": [2, 3]},
        **{f"DomainState.{name}": getattr(state, name) == value for name, value in others.items()},
        **{f"CarrierRecord.{name}": bool(restored) and restored[-1]["glw"][name] == value
           for name, value in record.items()}}
    assert put_back == {name: True for name in held_state.PUT_BACK}
    assert {name.split(".")[1] for name in held_state.PUT_BACK if name.startswith("CarrierRecord")} <= set(
        CarrierRecord.__dataclass_fields__)


def test_the_clocks_an_owner_sets_itself_are_set():
    from gpuwm.core.cam3 import Cam3Radiation
    from gpuwm.core.sfire import FireState
    from tilestream.sfire import GRID_CLOCKS, restore_clocks

    assert set(held_state.PUT_BACK_BY_THEIR_OWNER) == {"Cam3Radiation", "FireState"}
    scheme = Cam3Radiation.__new__(Cam3Radiation)
    scheme._sync_stream_clock = lambda: None
    scheme.streaming_restore_scalars({"abs_time": 60.0, "update_count": 4})
    assert {name: getattr(scheme, name) for name in held_state.PUT_BACK_BY_THEIR_OWNER["Cam3Radiation"]} == {
        "_abs_time": 60.0, "update_count": 4}
    grid = SimpleNamespace()
    restore_clocks(SimpleNamespace(grid=grid), {name: name for name in GRID_CLOCKS})
    assert set(vars(grid)) < set(held_state.PUT_BACK_BY_THEIR_OWNER["FireState"])
    assert set(vars(grid)) <= set(FireState.__dataclass_fields__)


@pytest.mark.parametrize("name", sorted({**held_state.HARMLESS_VALUES, **held_state.HARMLESS_WORDS,
                                        **held_state.COMPARED_PLACES}))
def test_a_harmless_name_has_a_reason_and_still_exists(name):
    """A renamed attribute takes its line off the list."""
    from pathlib import Path

    import gpuwm

    owner, attribute = name.replace("._scratch.", ".").split(".")
    home = {"SWBatchScratch": "core/rrtmg_sw.py", "EclipseRadiation": "eclipse_windows.py",
            "EclipseGeometry": "eclipse_windows.py", "PhysicsDriver": "core/physics.py",
            "StateClock": "ingest/lateral_bc.py", "StochasticWindowBinding": "ensemble/stochastic_streaming.py",
            "DomainState": "core/rasm.py", "KainFritsch": "core/kf.py", "KFCumulusPotential": "core/kf.py",
            "NtPipeline": "core/ntiedtke.py", "SasCumulus": "core/sas.py",
            "MskfColumnCumulus": "core/column_cumulus.py", "NtStages": "core/ntiedtke.py",
            "ChemState": "../tilestream/chem_windows.py",
            "GrellFreitasLi": "core/gfl.py", "SurfaceRecords": "core/ssib_records.py",
            "Grell3D": "core/g3.py",
            "UrbanSolar": "core/urban_state.py", "UrbanCoupler": "core/urban_driver.py", "ColumnPlan": "core/urban_bem.py",
            "RRTMGLegacyRadiation": "core/rrtmg_legacy.py",
            "RRTMLongwaveRadiation": "core/rrtm_lw.py", "RRTMGPRadiation": "core/rrtmgp.py",
            "GFDLEtaRadiation": "core/gfdleta.py", "Cam3Radiation": "core/cam3.py", "LakeModel": "core/lake.py", "TransientBlock": "core/transient_block.py",
            "_DeviceLateralBoundaries": "ingest/lateral_bc.py", "SpectralNudger": "spectral_nudging/gpu.py",
            "SurfaceForecast": "spectral_nudging/surface_forecast.py", "SurfaceOperator": "spectral_nudging/surface_gpu.py",
            "PxInputs": "spectral_nudging/px_inputs.py",
            "StochasticWindowBinding": "ensemble/stochastic_streaming.py",
            "HealthLedger": "core/health_ledger.py", "DomainEdges": "ingest/edge_copy.py", "NSSL2FusedGS": "core/nssl2_fused_gs.py",
            "NSSL2ProductionBinding": "core/nssl2_default_hooks.py",
            "WindCost": "core/wind_farm.py", "LegacyFarm": "core/wind_legacy.py", "Fitch480Farm": "core/wind_induction.py",
            "InductionFarm": "core/wind_induction.py",
            "PointWindow": "core/trajectory.py", "SeaWindow": "core/sea_windows.py", "MavFarm": "core/wind_mav.py", "DomainFarm": "core/wind_windows.py",
            "DomainHydro": "hydro/windows.py", "HydroPart": "hydro/windows.py"}[owner]
    if attribute == "solar_geometry_pair":
        home = "core/solar_diagnostics.py"
    if attribute == "lbc_weights_0":
        home, attribute = "ingest/lateral_bc.py", 'slot = f"lbc_weights_{resident.next_weight_slot}"'
    if name == "PhysicsDriver.samf_shallow_fired":
        home = "core/samf_shallow.py"
    if name == "DomainState._tslist_output":
        home = "core/tslist.py"
    if attribute.startswith("fsbm_"):
        home = "core/fast_sbm_condense.py" if attribute == "fsbm_counts" else "core/fast_sbm_cuda.py"
    text = (Path(gpuwm.__file__).parent / home).read_text(encoding="utf-8")
    assert attribute in text
    assert {**held_state.HARMLESS_VALUES, **held_state.HARMLESS_WORDS, **held_state.COMPARED_PLACES}[name]


def test_the_edge_weights_are_kept_under_the_length_they_were_made_for():
    """One slot, and the length of the step in its key: a window never reads those of another length."""
    from gpuwm.ingest import lateral_bc

    assert lateral_bc._MAX_LBC_WEIGHT_SLOTS == 1
    made = [lateral_bc._weights(5, 1, 4, dt, 0.0) for dt in (12.0, 15.0, 12.0)]
    assert all((a == b).all() for a, b in zip(made[0], made[2])) and (made[0][0] != made[1][0]).any()


def test_a_decision_the_step_tells_every_window_is_not_kept_by_one():
    """A nest calls radiation on its first step after a move: the flag falls in every window, and is raised again before each."""
    from gpuwm.core.physics_step_control import PhysicsStepControl
    domain, tile = (SimpleNamespace(force_radiation_next_step=on) for on in (True, False))
    PhysicsStepControl.from_driver(domain).apply(SimpleNamespace(physics=tile))
    assert tile.force_radiation_next_step
    assert held_state._known("PhysicsDriver.force_radiation_next_step")
    assert not held_state._known("PhysicsDriver.some_new_counter")
    assert held_state._known("DomainState._scratch.mp_ring_save_mp_rainnc_1")
    assert not held_state._known("DomainState._scratch.some_new_plane")


def test_every_width_a_radiation_call_keeps_is_a_known_name():
    """What the older RRTMG notes about its own calls differs from window to window and moves no number."""
    import re
    from pathlib import Path

    from tilestream import held_state
    text = (Path(held_state.__file__).resolve().parents[1] / "gpuwm/core/rrtmg_legacy.py").read_text(encoding="utf-8")
    start = text.index("def _with_a_width_that_fits")
    kept = set(re.findall(r"^ +self\.(\w+) = ", text[start:text.index("class RRTMGLegacyRadiation")], re.M))
    kept |= set(re.findall(r"^ +self\.(_\w*width) = ", text, re.M))
    assert {"_width", "_full_width", "_widest_call", "_first_call_made"} <= kept
    assert not {name for name in kept if f"RRTMGLegacyRadiation.{name}" not in held_state.HARMLESS_VALUES}


def test_the_station_series_of_all_cards_is_not_walked():
    """One series serves the windows of all cards: a window of one card must not touch what it holds on another."""
    from gpuwm.core.state import DomainState

    class OnAnotherCard:
        shape, dtype, strides, size, nbytes = (6, 8), np.dtype(np.float32), (32, 4), 48, 192

        def __getattr__(self, name):
            raise ValueError("The device where the array resides (1) is different from the current device (0).")

    state = DomainState.__new__(DomainState)
    state.p = np.zeros((3, 6, 8), np.float32)
    state._tslist_output = _Owner(samples=0, lanes=[_Owner(weather=OnAnotherCard())])

    def step(state):
        state._tslist_output.samples += 1

    latitude = np.linspace(30.0, 40.0, 48, dtype=np.float32).reshape(6, 8)
    assert not [path for rows in held_state.scan(state) for path in rows if "_tslist_output" in path]
    assert _found(state, step, {"radiation/latitude_deg": latitude}) == {}


#: The attributes in which a radiation scheme keeps the width that fitted, or the one the card has room for.
KEPT_WIDTHS = (
    ("gfdleta", "GFDLEtaRadiation", ("column_chunk",)),
    ("cam3", "Cam3Radiation", ("column_chunk", "most_columns")),
)


@pytest.mark.parametrize("module,owner,names", KEPT_WIDTHS)
def test_a_width_that_fitted_is_not_named(module, owner, names):
    """GFDL in tiles, one call made again in half the width: the log said that it was not known whether a later step reads it."""
    import importlib
    state = _state()
    state.scheme = object.__new__(getattr(importlib.import_module(f"gpuwm.core.{module}"), owner))
    vars(state.scheme).update(dict.fromkeys(names, 3125))
    assert _found(state, lambda state: vars(state.scheme).update(dict.fromkeys(names, 1536))) == {}


def _on_a_window(**beside):
    """A driver that knows its window's place, with that window's copy plans below it as the gather keeps them."""
    from tilestream import gather
    from tilestream.spec import TileSpec

    spec = TileSpec(ty=0, tx=0, nx=8, ny=6, tile_nx=8, tile_ny=6, halo=0, periodic_x=False, periodic_y=False,
                    i0=0, i1=8, j0=0, j1=6, ci0=0, cj0=0, cnx=8, cny=6)
    gather._plan_cache(spec)["the shapes of the fields"] = [_Owner(width=number) for number in range(500)]
    return _state(window_spec=spec, **beside)


def test_the_copy_plans_of_a_window_are_not_walked():
    """THE BREAKAGE: 12,000 numbers of them, and each of the first steps after a move took a second longer."""
    values, arrays = held_state.scan(_on_a_window())
    assert "state.scheme.window_spec.ci0" in values        # the place itself is still looked at
    assert not [path for path in (*values, *arrays) if "plan" in path]
    assert all(held_state.NOT_STATE.values())


@pytest.mark.parametrize("holder", ("beside the place", "on the place", "in a table that comes later"))
def test_a_plane_near_the_copy_plans_still_stops_the_run(monkeypatch, holder):
    """The look of a run that a move has just built: the first window's latitudes stay for the second."""
    from gpuwm.core.streaming import StreamingRefused

    monkeypatch.setenv(held_state.MODE_ENV, "")
    state, watch = _on_a_window(), held_state.Watch()
    kinds = ("ordinary", "cumulus") if holder == "in a table that comes later" else ("cumulus",)

    def visit(kind, latitude):
        assert watch.wants()
        held = watch.before(state, {"p": state.p}, {"radiation/latitude_deg": latitude})
        if kind == "cumulus" and not hasattr(state, "done"):
            state.done = True
            plane = np.deg2rad(latitude)
            if holder == "on the place":
                vars(state.scheme.window_spec)["season"] = plane
            else:
                state.scheme.tables = {"season": plane}
        watch.after(held)

    for kind in kinds:
        watch.new_step(kind)
        visit(kind, SOUTH)
        if kind == "cumulus":
            with pytest.raises(StreamingRefused, match="season"):
                visit(kind, NORTH)
        else:
            visit(kind, NORTH)
