"""What a cut domain refuses by name.

Price-Rind lightning counts the domain's storm cells: a rank would take them
over its own window.  Until now such a run went through its setup and then
stopped on a line that did not name it (an array of shape (6,)).  SASE
(bl_pbl_physics = 900) took means over the whole domain and was refused
here; its parts put them together now (tests/test_sase_in_parts.py).
The status word of SSiB, the averaging clock of the Grell schemes and the
lightning clock are small arrays of the whole domain: tiles hand them from
window to window and a split gives them to every card (tilestream.domain_words).
A gridded aerosol file (aer_opt = 2) is the domain's too: every part takes its
own columns of it (tests/test_shortwave_aerosol.py).
"""
import re
from dataclasses import replace
from math import prod
from types import SimpleNamespace

import pytest

from gpuwm.config import SASE_PBL_SCHEME, RunConfig
from gpuwm.core.devices import DevicesRefused, validate_ranked_physics, whole_domain_physics
from gpuwm.core.streaming import StreamingRefused, attach
from conftest import requires_cupy

GRID = dict(nx=150, ny=150, nz=49, dx=3000.0, dy=3000.0, ztop=16000.0, dt=12.0,
            run_seconds=60.0)


@pytest.mark.parametrize("option, says", [
    (dict(lightning_option=1), "storm cells"),
    (dict(lightning_option=2), "storm cells"),
    (dict(wind_farm_scheme="fitch"), "turbines stand at cells"),
    (dict(wind_farm_scheme="fitch_legacy"), "turbines stand at cells"),
    (dict(wind_farm_scheme="mav"), "turbines stand at cells"),
    (dict(wind_farm_scheme="auto", wind_farm_max_dx_m=3000.0, bl_pbl_physics=5, bl_mynn_tkeadvect=True, bldt=0.0),
     "turbines stand at cells"),
])
def test_whole_domain_physics_is_refused_by_name_on_a_cut(option, says):
    cfg = SimpleNamespace(**{**GRID, "ensdim": 144, "grid_id": 1, "chem_sets": "", **option})
    with pytest.raises(DevicesRefused, match=says) as said:
        validate_ranked_physics(cfg)
    from tilestream.whole_values import wanted
    if wanted(cfg):     # the windows of one card put these together over the whole domain, and so do several cards that share them
        assert whole_domain_physics(cfg, windows=True) is None
        assert '[tiles] mode = "on": they share its tiles' in str(said.value)
        return
    with pytest.raises(StreamingRefused, match=says):
        attach(None, cfg, SimpleNamespace(stream=True), tile_state_factory=None)


@pytest.mark.parametrize("option", [
    dict(lightning_option=11), dict(sf_surface_physics=8), dict(sf_sfclay_physics=89),
    dict(cu_physics=93, cu_rad_feedback=True, cu_diag=0),
    dict(cu_physics=5, cu_rad_feedback=False, cu_diag=1, specified=True), dict(umove=10.0, vmove=-3.0),
    dict(bl_pbl_physics=SASE_PBL_SCHEME, km_opt=0)])
def test_a_clock_of_the_domain_goes_with_every_part(option):
    from gpuwm.core.streaming import cannot_run_in_tiles
    cfg = SimpleNamespace(**{**GRID, "ensdim": 144, "grid_id": 1, "chem_sets": "", **option})
    assert cannot_run_in_tiles(cfg) is None
    validate_ranked_physics(cfg)


def test_what_the_windows_put_together_for_the_whole_domain():
    from tilestream.whole_values import wanted
    every = dict(cloud_shadow_3d=1, lightning_option=2, wind_farm_scheme="mav")
    assert set(wanted(SimpleNamespace(**GRID, **every))) == {"cloud_shadow", "lightning", "wind_farm"}
    assert not wanted(SimpleNamespace(**GRID, lightning_option=11, cloud_shadow_3d=0, wind_farm_scheme="off"))


def test_an_automatic_wind_farm_that_stays_off_does_not_keep_a_domain_whole():
    cfg = SimpleNamespace(**{**GRID, "dx": 12000.0, "dy": 12000.0, "ensdim": 144}, wind_farm_scheme="auto",
                          wind_farm_max_dx_m=3000.0, bl_pbl_physics=5, bl_mynn_tkeadvect=True, bldt=0.0)
    assert whole_domain_physics(cfg) is None


STORM_SCALE = ("GPUWM_STORM_SCALE_FAST", "GPUWM_IEVA_LONG_STEP", "GPUWM_MULTIRATE_PHYSICS", "GPUWM_SPARSE_RADIATION",
               "GPUWM_MULTIRATE_PBL_EXTRAP", "GPUWM_MULTIRATE_MP_STEPS", "GPUWM_IEVA_LONG_STEP_MAX_DT")


def _storm_scale(monkeypatch, **switches):
    from gpuwm.core import storm_scale_fast
    # The suite runs in strict numerics, which the switches refuse on their own.
    monkeypatch.setattr(storm_scale_fast, "_refuse_strict_or_adjoint", lambda by: None)
    for name in STORM_SCALE:
        monkeypatch.delenv(name, raising=False)
    for name, value in switches.items():
        monkeypatch.setenv(name, value)


@pytest.mark.parametrize("switches, says", [
    (dict(GPUWM_SPARSE_RADIATION="1"), "GPUWM_SPARSE_RADIATION=1, .*last radiation of every column"),
    (dict(GPUWM_STORM_SCALE_FAST="1", GPUWM_MULTIRATE_PBL_EXTRAP="ab2"),
     "GPUWM_MULTIRATE_PBL_EXTRAP=ab2, .*rates of two calls"),
    (dict(GPUWM_MULTIRATE_PHYSICS="1", GPUWM_MULTIRATE_MP_STEPS="2"),
     "GPUWM_MULTIRATE_MP_STEPS=2, .*microphysics increments")])
def test_a_storm_scale_setting_that_holds_planes_keeps_a_domain_whole(tmp_path, monkeypatch, switches, says):
    """Only ``gpuwm run`` asked.  Every other door kept one set of planes per buffer over several windows."""
    from gpuwm.core import streaming
    from gpuwm.experiment import load_experiment
    from tilestream.autoplan import CannotPlan
    _storm_scale(monkeypatch, **switches)
    with pytest.raises(StreamingRefused, match=says):
        load_experiment(_too_big(tmp_path, "on", ""))
    exp = load_experiment(_too_big(tmp_path, "auto", ""))
    small, large = (streaming.planner_machine(vram_bytes=gib << 30, name="card") for gib in (7, 40))
    with pytest.raises(CannotPlan, match=says):
        streaming.cold_single_domain_decision(exp, machine=small)
    assert not streaming.cold_single_domain_decision(exp, machine=large).stream


def test_the_storm_scale_profile_runs_in_tiles_with_room_for_its_longest_step(tmp_path, monkeypatch):
    from gpuwm.core import storm_scale_fast, streaming
    from gpuwm.core.adaptive_clock import acoustic_step_ceiling, wrf_num_sound_steps
    from gpuwm.experiment import load_experiment
    grid = {**GRID, "dt": 4.0, "dx": 1000.0, "dy": 1000.0}
    cfg = RunConfig(**grid, use_adaptive_time_step=True, max_time_step=8)
    _storm_scale(monkeypatch)
    usual = acoustic_step_ceiling(cfg), streaming._halo_for(cfg)
    assert usual[0] == wrf_num_sound_steps(8.0, 1000.0, 1000.0)
    _storm_scale(monkeypatch, GPUWM_STORM_SCALE_FAST="1")
    load_experiment(_too_big(tmp_path, "on", ""))
    assert storm_scale_fast.keeps_domain_whole() is None
    assert acoustic_step_ceiling(cfg) == wrf_num_sound_steps(36.0, 1000.0, 1000.0)
    assert streaming._halo_for(cfg) - usual[1] == 3 * (acoustic_step_ceiling(cfg) - usual[0]) // 2
    # A fixed clock takes its own step, with the switch or without.
    assert acoustic_step_ceiling(RunConfig(**grid)) == RunConfig(**grid).time_step_sound


def test_two_windows_on_one_buffer_count_a_model_step_once(monkeypatch):
    """The buffer's driver counted its windows: the first called the surface at every step, the second at none."""
    pytest.importorskip("cupy")
    from gpuwm.core import multirate
    from tilestream.checkpoint import driver_restart_header, restart_scalars

    class Driver:
        bldt_seconds = 6.0

    _storm_scale(monkeypatch, GPUWM_MULTIRATE_PHYSICS="1")
    whole, buffer, cadence, seen = Driver(), Driver(), None, []
    for step in range(5):
        want = multirate.pbl_step_decision(whole, 6.0, 6.0 * step)
        for _window in range(2):
            multirate.set_pbl_cadence(buffer, cadence)
            assert multirate.pbl_step_decision(buffer, 6.0, 6.0 * step) == want
        cadence = multirate.pbl_checkpoint_payload(buffer)[0]
        assert cadence == multirate.pbl_checkpoint_payload(whole)[0]
        header = {"elapsed_seconds": 6.0 * step, "driver": driver_restart_header(
            dict(call_counts={}, ysu_nan_guard_fires=0, microphysics_updates=0, multirate_pbl=cadence))}
        assert header["driver"]["longstep"] == {"mr_pbl": cadence}
        cadence = restart_scalars(header)["multirate_pbl"]
        seen.append(want)
    assert seen == [(True, 6.0), (False, 6.0), (True, 12.0), (False, 6.0), (True, 12.0)]
    # A run resumed without the switch keeps its own surface interval.
    _storm_scale(monkeypatch)
    resumed = Driver()
    multirate.pbl_restore_payload(resumed, dict(cadence, bldt_seconds=12.0), {}, None)
    assert resumed.bldt_seconds == 6.0


def test_other_schemes_still_run_cut():
    validate_ranked_physics(RunConfig(**GRID, bl_pbl_physics=1))
    validate_ranked_physics(RunConfig(**GRID, aer_opt=2))
    validate_ranked_physics(RunConfig(**GRID, cu_physics=3))


def _too_big(tmp_path, mode, setting):
    """The 12 km GFS quickstart as a 3 km domain, with ``setting`` and ``[tiles]``."""
    from pathlib import Path
    text = (Path(__file__).resolve().parents[1] / "configs/gfs_12km_quickstart.toml").read_text(encoding="utf-8")
    for old, new in (("nx = 60", "nx = 400"), ("ny = 48", "ny = 300"), ("dx = 12000.0", "dx = 3000.0"),
                     ("time_step = 60", "time_step = 15"), ("cu_physics = 1", "cu_physics = 0"),
                     ("cudt_minutes = 5.0", "cudt_minutes = 0.0"), *([] if setting.startswith("[") else [("[shared]", "[shared]\n" + setting)])):
        assert old in text
        text = text.replace(old, new, 1)
    config = tmp_path / "big.toml"
    config.write_text(text + (f"\n{setting}\n" if setting.startswith("[") else "") + f'\n[tiles]\nmode = "{mode}"\n', encoding="utf-8")
    return config


@pytest.mark.parametrize("setting", ["cloud_shadow_3d = 1", "lightning_option = 1\ndo_radar_ref = 1",
    "traj_opt = 1\ndm_has_traj = true\ntrajectory_input = '&traj_spec traj_type(1)%lon = -97.0, traj_type(1)%lat = 40.0, "
    "traj_type(1)%lev = 1000.0 /'"])
def test_a_setting_the_windows_put_together_loads_in_tiles(tmp_path, setting):
    from gpuwm.core import streaming
    from gpuwm.experiment import load_experiment
    load_experiment(_too_big(tmp_path, "on", setting))
    exp = load_experiment(_too_big(tmp_path, "auto", setting))
    small = streaming.planner_machine(vram_bytes=7 << 30, name="card")
    assert streaming.cold_single_domain_decision(exp, machine=small).stream


@pytest.fixture
def uncompared_chemistry(monkeypatch):
    """Chemistry with a process nobody has compared in tiles. Every set that starts today is compared, so a set stands in."""
    monkeypatch.setattr("tilestream.sfire_smoke.RANKED_PROCESSES", frozenset())


@pytest.mark.parametrize("setting, says", [
    ('chem_sets = "cams_aq"', "chemistry in tiles does not run")])
def test_a_domain_that_cannot_run_in_tiles_says_so_before_the_download(tmp_path, setting, says, uncompared_chemistry):
    """``mode = "on"`` loaded and ``auto`` planned tiles; the run stopped after its whole preparation."""
    from gpuwm.core import streaming
    from gpuwm.experiment import load_experiment
    from tilestream.autoplan import CannotPlan
    with pytest.raises(StreamingRefused, match=says):
        load_experiment(_too_big(tmp_path, "on", setting))
    exp = load_experiment(_too_big(tmp_path, "auto", setting))
    small, large = (streaming.planner_machine(vram_bytes=gib << 30, name="card") for gib in (7, 40))
    with pytest.raises(CannotPlan, match=says):
        streaming.cold_single_domain_decision(exp, machine=small)
    assert not streaming.cold_single_domain_decision(exp, machine=large).stream


def test_spectral_nudging_in_tiles_says_its_price_before_the_run():
    from gpuwm.spectral_nudging.config import NudgingConfig
    from tilestream.nudging_windows import price_lines
    def lines(streamed=True, rows=None, **given):
        controls = NudgingConfig(enabled=True, **given)
        exp = SimpleNamespace(nudging=SimpleNamespace(for_domain=lambda grid: controls if grid == 1 else None),
                              root=SimpleNamespace(grid_id=1))
        return price_lines(exp, SimpleNamespace(streamed_forecast=streamed, streamed=SimpleNamespace(rows=rows)))
    [every] = lines()
    assert "the dynamics twice in each tile" in every and "fgdt = 0 asks for them at every step" in every
    [seldom] = lines(fgdt=10.0)
    assert "fgdt = 10 asks for them every 10 minutes" in seldom
    assert lines(streamed=False) == lines(mode="grid", convention="wrf") == []
    rows = [dict(grid_id=1, road="resident"), dict(grid_id=2, road="streamed")]
    assert lines(rows=rows) == [] and len(lines(rows=[dict(grid_id=1, road="streamed")])) == 1


def test_a_nudged_domain_is_split_over_the_cards_of_one_machine_and_not_of_two():
    from gpuwm.core.devices import DeviceOptions, refuse_split_readers
    from gpuwm.spectral_nudging.config import NudgingConfig

    def exp(controls):
        run = SimpleNamespace(nx=600, ny=480, tslist="", sf_surface_physics=2, pxlsm_soil_nudge=0)
        domain = SimpleNamespace(grid_id=1, run=run)
        return SimpleNamespace(domains=(domain,), root=domain,
                               nudging=SimpleNamespace(for_domain=lambda grid: controls))
    surface = dict(grid_sfdda=1, sgfdda_interval_m=60.0, rinblw=250.0, gfdda_interval_m=360.0, guv_sfc=3e-4)
    kinds = [NudgingConfig(enabled=True, **given) for given in (
        dict(mode="grid", convention="wrf", guv=3e-4), dict(mode="spectral", cutoff_x=1, cutoff_y=1),
        dict(mode="grid", convention="wrf", guv=3e-4, **surface))]
    soil = exp(None)
    soil.root.run.sf_surface_physics, soil.root.run.pxlsm_soil_nudge = 7, 1
    for drawn in (*(exp(controls) for controls in kinds), soil):
        refuse_split_readers(drawn, DeviceOptions(count=2, ids=(0, 1)), chosen=True)
        with pytest.raises(DevicesRefused, match="over several machines, and nudging keeps the analyses"):
            refuse_split_readers(drawn, DeviceOptions(count=2, hosts=(("a", (0,)), ("b", (0,)))), chosen=True)


def test_nudging_to_surface_analyses_runs_in_tiles_and_has_a_price():
    from gpuwm.core.streaming import cannot_run_in_tiles
    from gpuwm.spectral_nudging.config import NudgingConfig
    from gpuwm.spectral_nudging.surface_forecast import memory_shapes
    from tilestream.nudging_windows import buffer_bytes, cell_bytes
    cfg = SimpleNamespace(**{**GRID, "ensdim": 144, "grid_id": 1, "chem_sets": ""})
    surface = dict(enabled=True, mode="grid", convention="wrf", grid_sfdda=2, sgfdda_interval_m=60.0, sgfdda_end_h=6.0,
                   rinblw=250.0, gfdda_interval_m=360.0, guv_sfc=3e-4, guv=0.0, gt=0.0, gq=0.0)
    controls = NudgingConfig(**surface)
    exp = SimpleNamespace(nudging=SimpleNamespace(for_domain=lambda grid_id: controls))
    assert cannot_run_in_tiles(cfg, exp=exp, grid_id=1) is None
    window = RunConfig(**{**GRID, "nx": 200, "ny": 180})
    held = sum(4 * prod(shape) for shape in memory_shapes(window, controls, 6 * 3600.0, window=True).values())
    assert held < buffer_bytes(window, controls) < 1.02 * held
    assert buffer_bytes(window, NudgingConfig(**{**surface, "guv": 3e-4})) > 1.5 * held     # and the analyses above
    soil = replace(window, sf_surface_physics=7, sf_sfclay_physics=7, bl_pbl_physics=7, num_soil_layers=2,
                   pxlsm_soil_nudge=1, sgfdda_interval_m=60)
    assert buffer_bytes(soil, None) == 4 * 6 * window.nx * window.ny and buffer_bytes(window, None) == 0
    assert cell_bytes(window, controls)[1] == 20.0


@pytest.mark.parametrize("kind", [1, 2])
def test_a_nudged_domain_is_planned_in_tiles_with_its_analyses(tmp_path, kind):
    """The plan holds room for them: on every buffer, and for two analyses in host memory."""
    from gpuwm.core import streaming
    from gpuwm.experiment import load_experiment
    from tilestream import nudging_windows
    small = streaming.planner_machine(vram_bytes=7 << 30, name="card")
    plans = {}
    for name, table in (("plain", ""), ("nudged", f"[nudging]\ngrid_fdda = {kind}\ngq = 3.0e-4")):
        (tmp_path / name).mkdir()
        exp = load_experiment(_too_big(tmp_path / name, "auto", table))
        options = streaming.options_for_domain(exp.root, exp.tiles)
        plans[name] = exp, streaming.radiation_footprint(exp.root.run, options, machine=small)
        assert streaming.cold_single_domain_decision(exp, machine=small).stream
    exp, nudged = plans["nudged"]
    plain = plans["plain"][1]
    run = exp.root.run
    window = (200, 180)
    cells = window[0] * window[1] * run.nz
    added = nudged.buffer_bytes(cells, window) - plain.buffer_bytes(cells, window)
    held = nudging_windows.buffer_bytes(replace(run, nx=window[0], ny=window[1]), exp.nudging.for_domain(1))
    assert 0.98 * held < added < 1.05 * held
    domain = run.nx * run.ny * run.nz
    fields = 2 * 4 * 4 * domain    # u, v, temperature, vapour; two times
    assert nudged.store_bytes(domain) - plain.store_bytes(domain) >= fields
    # Spectral nudging holds some levels of the whole domain on the card, however small the windows.
    assert (nudged.domain_fixed_bytes > plain.domain_fixed_bytes) == (kind == 2)


#: A nest for that domain, in the place of the line it is put before.
NEST = """
[[domain]]
grid_id = 2
parent_id = 1
i_parent_start = 100
j_parent_start = 100
parent_grid_ratio = 3
parent_time_step_ratio = 3
nx = 120
ny = 120
specified = false
nested = true
history_interval_s = 1800.0
radt = 12.0
cu_physics = 0
cudt_minutes = 0.0
diff_6th_factor = 0.12

[fetch]
"""


def test_an_outer_domain_that_cannot_run_in_tiles_stays_out_of_them(tmp_path, uncompared_chemistry):
    """Under ``auto`` the plan put it in tiles, and the run stopped after every domain was prepared."""
    from gpuwm.core import preflight, streaming
    from gpuwm.experiment import load_experiment
    config = _too_big(tmp_path, "auto", 'chem_sets = "cams_aq"')
    text = config.read_text(encoding="utf-8")
    config.write_text(text.replace("\n[fetch]\n", NEST, 1), encoding="utf-8")
    exp = load_experiment(config)
    road = {gib: preflight.estimate_phases(
        exp, source="gfs", vram_gib=gib, machine=streaming.planner_machine(vram_bytes=gib << 30, name="card")).tree_road
        for gib in (8, 40)}
    assert "grid_id = 1" in road[8].refusal and "chemistry in tiles does not run" in road[8].refusal
    assert road[40].refusal is None and not road[40].streams_any


def test_a_digital_filter_too_big_for_the_card_runs_in_tiles_with_nests_too(tmp_path, monkeypatch, capsys, uncompared_chemistry):
    """Red before: with nests the filter held every domain whole on the card, and the tree was refused before the download."""
    from types import SimpleNamespace as Args
    import tomllib
    from gpuwm import go_cli
    from gpuwm.core import preflight, streaming
    from gpuwm.experiment import load_experiment
    from tilestream import autoplan
    for name in ("_host_memavailable", "_host_memtotal"):   # the card is asked here, not what other programs leave of the RAM
        monkeypatch.setattr(autoplan, name, lambda: 64 << 30)
    monkeypatch.setattr("gpuwm.ingest.host_decode_window.available_host_bytes", lambda: 64 << 30)
    card = {"free_bytes": 15 << 29, "total_bytes": 17 << 29, "name": "card", "local_memory_bytes_per_thread": 0}
    monkeypatch.setattr(preflight, "device_memory_probe_subprocess", lambda *a, **k: dict(card))
    filtered = _too_big(tmp_path, "auto", "dfi_opt = 1\ndfi_fwdstop_seconds = 1800")
    # One domain runs the filter in tiles and fits.
    alone = go_cli.memory_gate({"config": str(filtered), "source": "gfs", "cadence": 3})
    assert not alone["refuse"] and alone["phases"].streamed_forecast
    filtered.write_text(filtered.read_text(encoding="utf-8").replace("\n[fetch]\n", NEST, 1), encoding="utf-8")
    for restart in ({}, {"restart": "a.npz"}):
        gate = go_cli.memory_gate({"config": str(filtered), "source": "gfs", "cadence": 3, **restart})
        assert not gate["refuse"] and gate["phases"].streamed_forecast
    from gpuwm import cli
    capsys.readouterr()
    cli.main(["check", str(filtered), "--vram-gib", "8.5", "--free-gib", "8"])
    said = capsys.readouterr()
    assert "OVER BUDGET" not in said.out + said.err
    # Without a [tiles] table it goes on in tiles by itself.
    text = filtered.read_text(encoding="utf-8")
    bare = tomllib.loads(text)
    del bare["tiles"]
    filtered.write_text(text.replace('[tiles]\nmode = "auto"\n', "", 1), encoding="utf-8")
    assert "[tiles]" not in filtered.read_text(encoding="utf-8")
    gate = go_cli.memory_gate({"config": str(filtered), "source": "gfs", "cadence": 3})
    assert gate["refuse"] and go_cli._streams_instead(Args(tiles=None, devices=None), gate, filtered, bare) is not None
    with pytest.raises(streaming.StreamingRefused, match="chemistry in tiles"):
        load_experiment(_too_big(tmp_path, "on", "dfi_opt = 1\ndfi_fwdstop_seconds = 1800\nchem_sets = \"cams_aq\""))
    (tmp_path / "plain").mkdir()
    plain = _too_big(tmp_path / "plain", "auto", "")
    card["free_bytes"] = 7 << 30        # half a GiB less than the carried-on tree in tiles needs, and too small for this one whole
    assert go_cli.memory_gate({"config": str(plain), "source": "gfs", "cadence": 3})["phases"].streamed_forecast


@requires_cupy
@pytest.mark.parametrize("flag", ["off", "auto"])
def test_the_run_flag_replaces_a_mode_on_that_cannot_run(tmp_path, monkeypatch, capsys, flag, uncompared_chemistry):
    """``gpuwm run FILE --tiles off`` runs the domain whole; the file's own ``mode = "on"`` must not refuse it first."""
    from gpuwm import case_data, cli, config
    from gpuwm.core import streaming
    from gpuwm.experiment import load_experiment

    class Ready(Exception):
        pass

    def ready(exp):
        raise Ready(exp.tiles.mode)

    monkeypatch.setattr(case_data, "load_experiment_case", lambda path, **_: (load_experiment(path), None))
    monkeypatch.setattr(config, "validate_experiment_preparation", ready)
    # The question is the order of flag and file, not whether this computer's native programs are of today.
    monkeypatch.setattr("gpuwm.bridges.check_startup_bridges", lambda: None)
    # Nor whether it has a card: an earlier test of this file had answered that, and alone this one stopped there.
    monkeypatch.setattr("gpuwm.forecast_gpu.require_forecast_gpu", lambda *_, **__: None)
    forced = _too_big(tmp_path, "on", 'chem_sets = "cams_aq"')
    text = forced.read_text(encoding="utf-8")
    forced.write_text(text.split("\n[fetch]\n")[0] + """
[case_data]
forcing = ["gfs.grib2"]
vtable = "Vtable.GFS"
wps_namelist = "big.namelist.wps"
geog_root = "geog"
sfcp_to_sfcp = true
output_title = "tiles"

[tiles]
mode = "on"
""", encoding="utf-8")
    with pytest.raises(Ready, match=flag):
        cli.main(["run", str(forced), "--tiles", flag])
    capsys.readouterr()
    assert cli.main(["run", str(forced)]) == 2 and "chemistry in tiles does not run" in capsys.readouterr().err
    exp = load_experiment(_too_big(tmp_path, "off", 'chem_sets = "cams_aq"'))
    with pytest.raises(StreamingRefused, match="--tiles on"):
        streaming.with_tiles_mode(exp, "on")


def _with_tiedtke(tmp_path, mode, tiles=""):
    config = _too_big(tmp_path, mode, "")
    text = config.read_text(encoding="utf-8")
    assert text.count("cu_physics = 0") == 1
    for old, new in (("cu_physics = 0", "cu_physics = 6"), ("nx = 400", "nx = 1200"), ("ny = 300", "ny = 900")):
        text = text.replace(old, new, 1)
    config.write_text(text + tiles, encoding="utf-8")
    return config


def test_tiedtke_runs_in_any_tiles(tmp_path, monkeypatch):
    """The default decides every column by itself, so no tile and no card has to hold a whole row."""
    from gpuwm import numerics
    from gpuwm.core import streaming
    from gpuwm.core.devices import DeviceOptions
    from gpuwm.experiment import load_experiment
    monkeypatch.setattr(numerics, "strict_promised", lambda: False)
    monkeypatch.delenv("GPUWM_WRF_LIBMVEC", raising=False)
    exp = load_experiment(_with_tiedtke(tmp_path, "on", "tile_nx = 600\ntile_ny = 100\n"))
    cfg = exp.root.run
    windows = streaming.tile_specs(cfg, streaming.decide(cfg, exp.tiles))
    assert {t.interior_nx for t in windows} == {600} and max(t.cnx for t in windows) < 1200
    assert streaming.ranked_decision(cfg, DeviceOptions(count=2, ids=(0, 0), grid="1x2")).stream
    # The stock vectorized referee's lanes are places in the row.
    monkeypatch.setenv("GPUWM_WRF_LIBMVEC", "1")
    with pytest.raises(DevicesRefused, match="whole 1200-column row"):
        streaming.ranked_decision(cfg, DeviceOptions(count=2, ids=(0, 0), grid="1x2"))


def test_tiedtke_in_strict_runs_whole_or_in_whole_rows(tmp_path, monkeypatch):
    """One convecting column decides for its whole row: windows of part of a row were another forecast, unsaid."""
    from gpuwm.core import streaming, tiedtke
    monkeypatch.setattr(tiedtke, "row_decides", lambda: True)
    from gpuwm.core.devices import DeviceOptions
    from gpuwm.experiment import load_experiment
    from tilestream.autoplan import CannotPlan
    with pytest.raises(StreamingRefused, match=r"cu_physics = 6 \(Tiedtke\).*tile_nx = 1200"):
        load_experiment(_with_tiedtke(tmp_path, "on", "tile_nx = 600\ntile_ny = 100\n"))
    exp = load_experiment(_with_tiedtke(tmp_path, "auto"))
    small, large = (streaming.planner_machine(vram_bytes=gib << 30, name="card") for gib in (24, 200))
    cut = streaming.cold_single_domain_decision(exp, machine=small)
    assert cut.stream and cut.resident_bytes <= cut.budget_bytes and "whole rows" in cut.reason
    windows = streaming.tile_specs(exp.root.run, cut)
    assert len(windows) > 1 and {t.cnx for t in windows} == {1200} and sum(t.interior_ny for t in windows) == 900
    assert not streaming.cold_single_domain_decision(exp, machine=large).stream
    # Asked for tiles without a size, the plan is whole rows too, on a card that holds the domain as well.
    asked = load_experiment(_with_tiedtke(tmp_path, "on"))
    for card in (small, large):
        plan = streaming.cold_single_domain_decision(asked, machine=card)
        assert plan.stream and {t.interior_nx for t in streaming.tile_specs(asked.root.run, plan)} == {1200}
    # Where whole rows do not fit either, the refusal says what they need and what this run has for them.
    for plan in (exp, asked):
        with pytest.raises(CannotPlan, match=r"Tiedtke.*Tiles of whole rows need at least [\d.]+ GiB here, "
                                             r"and this run has [\d.]+ GiB for them") as said:
            streaming.cold_single_domain_decision(plan, machine=streaming.planner_machine(vram_bytes=6 << 30, name="card"))
        need, has = (float(n) for n in re.findall(r"([\d.]+) GiB (?:here|for them)", str(said.value)))
        assert 0.0 < has < 6.0 < need < 24.0
    rows = load_experiment(_with_tiedtke(tmp_path, "on", "tile_nx = 1200\ntile_ny = 100\n"))
    cfg = rows.root.run
    decision = streaming.decide(cfg, rows.tiles)
    assert {(t.cnx, t.interior_nx) for t in streaming.tile_specs(cfg, decision)} == {(1200, 1200)}
    with pytest.raises(DevicesRefused, match="whole 1200-column row"):
        streaming.ranked_decision(cfg, DeviceOptions(count=2, ids=(0, 0), grid="1x2"))
    assert streaming.ranked_decision(cfg, DeviceOptions(count=2, ids=(0, 0), grid="2x1")).stream


def test_whole_rows_are_no_way_round_another_setting(tmp_path, monkeypatch, uncompared_chemistry):
    """Tiedtke with a chemistry set that does not run in tiles: whole rows do for the first, and nothing does for the second."""
    from gpuwm.core import streaming, tiedtke
    monkeypatch.setattr(tiedtke, "row_decides", lambda: True)
    from gpuwm.experiment import load_experiment
    from tilestream.autoplan import CannotPlan
    config = _with_tiedtke(tmp_path, "auto")
    text = config.read_text(encoding="utf-8")
    config.write_text(text.replace("[shared]\n", '[shared]\nchem_sets = "cams_aq"\n', 1), encoding="utf-8")
    assert "chem_sets" in config.read_text(encoding="utf-8")
    with pytest.raises(CannotPlan):
        streaming.cold_single_domain_decision(load_experiment(config),
                                              machine=streaming.planner_machine(vram_bytes=24 << 30, name="card"))
