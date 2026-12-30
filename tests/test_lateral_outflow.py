"""``lbc_outflow``: where the wind leaves a specified domain its edge passes the model's own air out.

What the served tables do on a card is tests/test_lateral_outflow_gpu.py; here, which runs take the rule, what
it is called in a configuration and what it costs in a memory plan.
"""
from dataclasses import replace
from types import SimpleNamespace

import pytest


def _config(**changes):
    from gpuwm.config import RunConfig
    return RunConfig(nx=24, ny=20, nz=6, dx=3000., dy=3000., ztop=12000., dt=15., run_seconds=3600., moist=True,
                     specified=True, spec_zone=1, relax_zone=4, spec_bdy_width=5, **changes)


@pytest.fixture
def fast(monkeypatch):
    from gpuwm import numerics
    monkeypatch.setattr(numerics, "is_strict", lambda: False)
    monkeypatch.setattr(numerics, "peek", lambda: "fast")


def test_a_specified_root_takes_the_rule_in_fast_numerics(fast, monkeypatch):
    """Named breakage: an edge the wind leaves by held the frames' air and grew a line of storms."""
    from gpuwm import numerics, wrf_exact
    from gpuwm.ingest import lateral_outflow as rule
    cfg = _config()
    assert cfg.lbc_outflow == "model"
    for ask in (rule.applies, rule.planned):
        assert ask(cfg)
        assert not ask(replace(cfg, lbc_outflow="forcing"))
        assert not ask(replace(cfg, specified=False, nested=True))
        assert not ask(replace(cfg, relax_timescale_s=600.0))       # gpuwm downscale --point's own zone
    monkeypatch.setattr(wrf_exact, "ENABLED", True)
    assert not rule.applies(cfg) and not rule.planned(cfg)
    monkeypatch.setattr(wrf_exact, "ENABLED", False)
    monkeypatch.setattr(numerics, "is_strict", lambda: True)
    monkeypatch.setattr(numerics, "peek", lambda: "strict")
    assert not rule.applies(cfg) and not rule.planned(cfg)


def test_a_state_takes_it_only_while_it_steps_its_own_edge(fast, monkeypatch):
    from gpuwm.core import launch_observer
    from gpuwm.ingest import lateral_outflow as rule
    cfg = _config()

    def state(**changes):
        record = dict(clock=object(), rolling=False, outflow_served=False)
        sides = changes.pop("seam_sides", ())
        extra = {name: changes.pop(name) for name in ("_dfi_boundary_start", "_host_setup_state") if name in changes}
        return SimpleNamespace(_lateral_boundary_device=SimpleNamespace(**{**record, **changes}),
                               lateral_boundaries=SimpleNamespace(seam_sides=sides), **extra)

    assert rule.active(state(), cfg)
    assert rule.active(state(seam_sides=("east", "north")), cfg)                        # a tile at two sides
    assert not rule.active(state(seam_sides=("west", "east", "south", "north")), cfg)   # a tile at none
    assert not rule.active(state(outflow_served=True), cfg)      # a packed member's tables carry it already
    assert not rule.active(state(rolling=True), cfg)
    assert not rule.active(state(_dfi_boundary_start=0.0), cfg)
    assert not rule.active(state(_host_setup_state=True), cfg)
    monkeypatch.setattr(launch_observer, "OBSERVER", lambda *a, **k: None)
    assert rule.active(state(), cfg)     # the adjoint records the edge the forecast has, and differentiates it


@pytest.mark.parametrize("dt", [15, 54])
def test_a_state_stepped_without_a_domain_clock_has_the_run_s_boundary_clock(fast, dt):
    """Named breakage: the sensitivity door's state had no clock, so its edge was WRF's zone: on a real 3 km case
    its forecast's 10 m wind was up to 7.9 m/s from ``gpuwm run``'s in the outer 8 rows after 15 minutes.

    Steps of 54 s pass the hour inside a step; both clocks then start at the time since that hour."""
    import numpy as np
    from gpuwm.core.clock import DomainClock
    from gpuwm.ingest import lateral_bc
    cfg = replace(_config(), dt=float(dt))
    starts = (0.0, 3600.0)
    record = SimpleNamespace(clock=None, rolling=False, outflow_served=False)
    state = SimpleNamespace(
        elapsed_seconds=0.0, _lateral_boundary_device=record,
        lateral_boundaries=SimpleNamespace(seam_sides=(), interval_at=lambda t: SimpleNamespace(
            start_seconds=max(s for s in starts if s <= t))))
    lateral_bc.bind_state_clock(state, cfg)
    run = DomainClock(SimpleNamespace(step_ticks=dt, dt_fp32=np.float32(dt), lbc_interval_ticks=3600,
                                      lbc_round_ticks=dt if 3600 % dt else 1), 1, 10**6)
    for step in range(7200 // dt):
        if run.lbc_reset_due():
            run.mark_force()
        run.prepare_step()
        lateral_bc.enter_step(state)
        assert record.clock.elapsed_seconds == run.elapsed_seconds
        assert record.clock.dtbc_launch_fp32 == run.dtbc_launch_fp32
        assert record.clock.dtbc_launch_fp32.dtype == np.float32
        run.advance()
        state.elapsed_seconds += cfg.dt
    lateral_bc.bind_state_clock(state, cfg)                      # a clock that is there stays
    assert type(record.clock) is lateral_bc.StateClock
    record.clock = run
    lateral_bc.bind_state_clock(state, cfg)
    lateral_bc.enter_step(state)
    assert record.clock is run


def test_the_key_is_refused_by_name_and_absent_from_identity_at_its_default():
    from gpuwm.checkpoint_identity import CAMPAIGN_IMPLICIT_RUN_KEYS
    from gpuwm.config import ConfigurationRefused, validate_run_config
    from gpuwm.ingest.prepared_cache import PREPARATION_INERT_RUN_FIELDS
    from gpuwm.io.restart import configuration_echo
    cfg = _config()
    with pytest.raises(ConfigurationRefused, match="lbc_outflow must be"):
        validate_run_config(replace(cfg, lbc_outflow="wrf"))
    assert CAMPAIGN_IMPLICIT_RUN_KEYS["lbc_outflow"] == "model"
    assert "lbc_outflow" not in configuration_echo(cfg)
    assert configuration_echo(replace(cfg, lbc_outflow="forcing"))["lbc_outflow"] == "forcing"
    assert "run.lbc_outflow" in PREPARATION_INERT_RUN_FIELDS


def test_the_served_tables_are_in_the_memory_plan(fast):
    """Named breakage: a run admitted without them stops on an unplanned scratch slot at its first step."""
    from gpuwm.core.preflight import lbc_interval_values, scratch_slot_registry
    from gpuwm.ingest.lateral_outflow import shape_values, weight_values
    cfg = _config()
    slots = scratch_slot_registry(cfg, n_lbc_intervals=2)
    assert slots["lbc_outflow_tables"] == (lbc_interval_values(cfg),)
    assert slots["lbc_outflow_weight"] == (4, weight_values(cfg)) == (4, 2*6*24)      # every side's at once
    assert slots["lbc_outflow_shape"] == (shape_values(cfg),) == (6*24,)
    plain = scratch_slot_registry(replace(cfg, lbc_outflow="forcing"), n_lbc_intervals=2)
    assert not [name for name in plain if name.startswith("lbc_outflow")]


def test_the_columns_of_all_sides_are_the_ordinary_kernels_text():
    """Named breakage: an edit to edge_outflow_columns that the joined launch does not follow would run on in every
    forecast while the adjoint and the batched members take the new text."""
    from gpuwm.core.kernels import module_source
    from gpuwm.ingest import lateral_outflow as rule
    text = module_source("lbc_outflow")
    joined = rule.joined_source(text)
    body = lambda source, name: source[source.index("    const int s = (int)(tid/width);", source.index(f"void {name}(")):]
    ordinary = body(text, "edge_outflow_columns")
    assert body(joined, "edge_outflow_columns_sides") == ordinary[:ordinary.index("\n}\n") + 3]
    for old, new in (("const real* __restrict__ qv_t,", "const real* __restrict__ qx_t,"),
                     ("if (tid >= (size_t)along*width) return;", "if (tid >= (size_t)width*along) return;"),
                     ("int side, int donor,", "int donor, int side,")):
        with pytest.raises(ValueError, match="outflow columns"):
            rule.joined_source(text.replace(old, new))
    assert rule._SIDE.itemsize == 17*8 + 4*4 and set(rule._SIDE_NUMBERS) < set(rule._COLUMN_NUMBERS)


def _rows_read(cfg, width, domain=None):
    """The row each side's wind profile is read on: ``evaluate`` with the launches written down in place of run."""
    from types import SimpleNamespace as Named
    from gpuwm.ingest import lateral_outflow as rule
    named = {}

    def launch(entry, pointers, scalars, count):
        if entry == "edge_wind_shape":
            named[("west", "east", "south", "north")[int(scalars[6])]] = int(scalars[8])

    state = Named(**dict.fromkeys("u v qv mub2d mup thb thp php c1h c2h c1f c2f dnw msfu msfv".split()), p_top=5000.0, has_msf=True)
    rule.evaluate(state, cfg, names=("u", "v", "theta", "phi", "mu"), table=lambda name, side: (None, None),
                  served=lambda name, side: (None, None), weights=None, shape=None, width=width, dtbc=0.0, seams=15,
                  thb_3d=False, launch=launch, domain=domain)
    return named


@pytest.mark.parametrize("width", [5, 10])
def test_a_tile_reads_the_wind_profile_on_the_row_the_domain_reads(width):
    """Named breakage: the depth stopped at the middle of the tile's WINDOW.  With HRRR's ten edge rows a window of 60 read
    row 29 where the domain read row 30, so a run in tiles had another wind along its edge than the same run whole."""
    from gpuwm.ingest.lateral_outflow import SHAPE_DEPTH
    whole = _config().__class__(**{**_config().__dict__, "nx": 200, "ny": 180, "spec_bdy_width": width, "relax_zone": width - 1})
    deep = SHAPE_DEPTH*width
    assert set(_rows_read(whole, width).values()) == {deep}
    for cells in range(33, 66):
        for axis, sides in (("ny", ("south", "north")), ("nx", ("west", "east"))):
            rows = _rows_read(replace(whole, **{axis: cells}), width, domain=(180, 200))
            assert {rows[side] for side in sides} == {deep}, (axis, cells)
    # A domain that is itself small stops at its own middle, whole and in tiles alike.
    small = replace(whole, nx=52, ny=50)
    rows = _rows_read(small, width)
    assert rows == dict(west=min(deep, 25), east=min(deep, 25), south=min(deep, 24), north=min(deep, 24))
    assert _rows_read(replace(small, nx=44, ny=44), width, domain=(50, 52)) == rows


def test_a_window_without_that_row_is_refused_by_name():
    """Named breakage: the kernel would read past the window's last row."""
    from gpuwm.config import ConfigurationRefused
    cfg = replace(_config(), nx=200, ny=40, spec_bdy_width=15, relax_zone=14)
    assert _rows_read(replace(cfg, ny=46), 15, domain=(180, 200))["south"] == 45
    with pytest.raises(ConfigurationRefused, match=r"\[tiles\] tile_ny: .* 40 cells .* 45 cells in .*at least 6 larger"):
        _rows_read(cfg, 15, domain=(180, 200))


def test_every_tile_knows_its_domain():
    """Named breakage: a tile's tables did not say how large the domain is they were cut from."""
    from gpuwm.core import streaming
    from gpuwm.ingest.lateral_bc import LateralBoundaries
    from tilestream.spec import plan_tiles
    specs = plan_tiles(96, 64, 32, 26, 17, periodic=False)
    whole = LateralBoundaries((), 10, 1, 9)
    assert whole.domain_shape is None
    tables = streaming.tile_boundary_tables(whole, specs)
    assert {tables[i].domain_shape for i in range(len(specs))} == {(64, 96)}
    assert {streaming.window_boundaries(whole, spec).domain_shape for spec in specs} == {(64, 96)}


def test_tables_of_a_part_say_how_large_their_domain_is():
    """Named breakage: a part whose tables did not say it read the wind profile on its own window's row, without a word."""
    from types import SimpleNamespace as Named
    from gpuwm.ingest import lateral_outflow as rule
    state = Named(_lateral_boundary_device=Named(outflow_key=None), lateral_boundaries=Named(seam_sides=("north",)))
    with pytest.raises(ValueError, match="domain_shape"):
        rule.serve(state, _config(), None, 0.0, "a new step")
