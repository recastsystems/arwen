"""Offline child configuration, startup receipt and exact hourly ring contract."""
from types import SimpleNamespace

import numpy as np
import pytest

from gpuwm.ingest.lateral_bc import (
    BoundaryInterval, FieldBoundary, LateralBoundaries, SideBoundary,
    hold_ring_tables, ring_cell_radius,
)


def _cfg(dx=320., seconds=900, mp=18, envelope=None):
    from gpuwm.offline_child import child_envelope_km

    return SimpleNamespace(dx=dx, dy=dx, run_seconds=seconds, moist=True,
                           mp_physics=mp, lbc_hydrometeor_envelope_km=(
                               child_envelope_km(dx, seconds) if envelope is None
                               else envelope))


@pytest.mark.parametrize("dx,seconds,radius", [
    (320, 60, 0), (500, 300, 0), (1000, 900, 0), (1499, 3600, 0),
    (1500, 300, 0), (1500, 900, 0), (2000, 900, 0), (3000, 1800, 0),
    (2250, 3599, 0), (2250, 3600, 6), (3000, 3600, 5), (3000, 7200, 5),
])
def test_default_envelope_columns(dx, seconds, radius):
    assert ring_cell_radius(_cfg(dx, seconds)) == radius


def test_derived_and_supplied_child(tmp_path):
    from gpuwm.downscale import _derive_child_run_config, _render_child_toml
    from gpuwm.offline_child import resolve_child_run_config

    parent = dict(nx=20, ny=18, dx=1000., dy=1000.)
    result = _derive_child_run_config(
        dict(parent, nz=4, ztop=9000., dt=5., moist=True, mp_physics=8,
             map_proj=1, terrain_opt=1, time_step_sound=4, grid_id=3,
             hybrid_opt=2, etac=.2, hypsometric_opt=2,
             lbc_hydrometeor_envelope_km=25.), parent=parent,
        ratio=2, child_nx=12, child_ny=10, run_seconds=600.,
        output_interval_s=300., clock_seconds=(60., 600.))
    key = "lbc_hydrometeor_envelope_km"
    assert result.pop(key) == 0.
    path = tmp_path / "child.toml"
    path.write_text(_render_child_toml(result))
    assert resolve_child_run_config(path).lbc_hydrometeor_envelope_km == 0.
    result[key] = 2.
    path.write_text(_render_child_toml(result))
    assert resolve_child_run_config(path).lbc_hydrometeor_envelope_km == 2.


def test_parent_interval_and_warning(capsys):
    from gpuwm.offline_child import child_edge_plan

    for dt in (60, 900):
        plan = child_edge_plan(_cfg(seconds=dt), dt, announce=True)
        out = capsys.readouterr().err
        assert out.count("Child edge") == 1
        assert "320 x 320 m" in out and f"{dt} s" in out and "0 km" in out
        assert ("shorter parent output interval" in out) == (dt == 900)
        assert plan["streak_risk"] == (dt == 900)


@pytest.mark.parametrize("mp,expected", [
    (18, "qc qr qi qs qg qh qndrop qnr qni qns qng qnh qvolg qvolh"),
    (9, "qc qr qi qs qg qh nc nr ni ns ng nh"),
    (8, "qc qr qi qs qg nr ni"),
    (28, "qc qr qi qs qg nr ni nc"),
])
def test_carried_condensate(mp, expected):
    from gpuwm.offline_child import child_condensate

    names = expected.split()
    assert set(child_condensate(_cfg(mp=mp), names + [
        "u", "qv", "qnn", "nwfa", "nifa", "qke_adv"])) == set(names)


def _edge(names, dt, isolated=False):
    rng = np.random.default_rng(12)
    fields = {}
    for n in names.split():
        sides = {}
        for s in ("west", "east", "south", "north"):
            shape = (3, 35, 5) if s in ("west", "east") else (3, 5, 35)
            a, b = rng.random((2,) + shape, dtype=np.float32)
            if isolated:
                a[:] = b[:] = 0
                if s == "west":
                    a[:, 12, :] = 4
            sides[s] = SideBoundary(a, (b-a) / np.float32(dt))
        fields[n] = FieldBoundary(**sides)
    return LateralBoundaries((BoundaryInterval(0, dt, fields),))


def test_wet_and_dry_receipt_and_warning(capsys):
    from gpuwm.offline_child import serve_child_edge

    b = _edge("qh qnh qvolh qnn", 900, isolated=True)
    for km in (0., 25.):
        actual, report = serve_child_edge(b, _cfg(envelope=km), 900)
        assert report["envelope_km"] == km
        # A log line since 3cab79e0bf, not a WARNING: a healthy run asks nothing of anyone.
        told = capsys.readouterr().err
        assert ("west edge: hail, qnh, qvolh" in told) == bool(km)
        assert "WARNING" not in told
        for name in ("qh", "qnh", "qvolh"):
            row = report["served_fraction_of_source_by_side"][name]
            assert row == dict(west=0. if km else 1., east=None, south=None, north=None)
            assert bool(actual.intervals[0].fields[name].west.value.any()) == (km == 0.)
        assert actual.intervals[0].fields["qnn"] is b.intervals[0].fields["qnn"]


@pytest.mark.parametrize("strict,exact,choice,limited", [
    (False, False, "model", True), (True, False, "model", False),
    (False, True, "model", False), (False, False, "forcing", False),
])
def test_child_advects_condensate_without_losing_parent_fields(monkeypatch, strict, exact, choice, limited):
    from gpuwm import numerics, wrf_exact
    from gpuwm.offline_child import serve_child_edge

    cfg = _cfg(mp=900)
    cfg.lbc_outflow = choice
    monkeypatch.setattr(wrf_exact, "ENABLED", exact)
    monkeypatch.setattr(numerics, "is_strict", lambda: strict)
    water = "qr nr qi ni qc nc qg ng volg qs"
    raw = _edge(water + " qv nwfa nifa", 900)
    served, report = serve_child_edge(raw, cfg, 900)
    expected = frozenset(water.split()) if limited else frozenset()
    assert frozenset(report.get("advection_only", ())) == expected
    assert served.advected_condensate == expected
    assert not raw.advected_condensate
    assert served.intervals[0] is raw.intervals[0]
    # A streamed archive computes its receipt when it builds its tables.
    ready, _ = serve_child_edge(raw, cfg, 900, prepared_report={"near_zero": []})
    assert ready.advected_condensate == expected
    assert ready.intervals is raw.intervals


def test_hourly_2250_matches_existing_ring_byte_for_byte():
    from gpuwm.offline_child import serve_child_edge

    b = _edge("qr qi qs qc qg nr ni", 3600)
    fields = b.intervals[0].fields
    reference = {(n, s, k): getattr(getattr(f, s), k).copy()
                 for n, f in fields.items()
                 for s in ("west", "east", "south", "north")
                 for k in ("value", "tendency")}
    hold_ring_tables(reference, fields, 3600., 6)
    actual, report = serve_child_edge(b, _cfg(2250, 3600, 8), 3600)
    assert report["envelope_km"] == 25. and actual.intervals[0].ring_prepared
    for (n, s, k), value in reference.items():
        assert getattr(getattr(actual.intervals[0].fields[n], s), k).tobytes() == value.tobytes()


def test_hold_override_reaches_moving_segment(tmp_path):
    from argparse import ArgumentParser
    from gpuwm.downscale import register_cli
    from gpuwm.moving_downscale import _segment_args
    from gpuwm.offline_child import child_edge_config
    from gpuwm.config import RunConfig

    parser = ArgumentParser()
    sub = parser.add_subparsers()
    register_cli(sub)
    command = ["downscale", "wrfout", "--out", "child", "--edge-hold"]
    args = parser.parse_args([*command, "0"])
    assert _segment_args(args).edge_hold == 0.
    for value in ("-1", "nan", "inf"):
        with pytest.raises(SystemExit):
            parser.parse_args([*command, value])
    config = tmp_path / "child.toml"
    config.write_text("[run]\nlbc_hydrometeor_envelope_km = 25.0\n")
    cfg = RunConfig(nx=240, ny=240, nz=49, dx=1000., dy=1000., ztop=20000., dt=5., run_seconds=1800.)
    assert child_edge_config(cfg, config, 3600, edge_hold=args.edge_hold).lbc_hydrometeor_envelope_km == 0.
    assert child_edge_config(cfg, config, 3600).lbc_hydrometeor_envelope_km == 25.
    assert "edge hold follows the parent frame interval" in (
        sub.choices["downscale"].format_help())


@pytest.mark.parametrize("km", [0., 25.])
def test_continuation_keeps_future_intervals_without_counting_them(km):
    from dataclasses import replace
    from gpuwm.offline_child import serve_child_edge

    first, = _edge("qr", 900, isolated=True).intervals
    rest, = _edge("qr", 900).intervals
    rest = replace(rest, start_seconds=900, end_seconds=1800)
    archive = LateralBoundaries((first, rest))
    short = _cfg(seconds=450, envelope=km)
    full = _cfg(seconds=1800, envelope=km)
    resumed, report = serve_child_edge(archive, short, 900)
    _, expected = serve_child_edge(LateralBoundaries((first,)), short, 900)
    assert report == expected
    assert report["served_fraction_of_source_by_side"]["qr"]["east"] is None
    reference, _ = serve_child_edge(archive, full, 900)
    assert len(resumed.intervals) == len(reference.intervals) == 2
    for t in (0, 450, 900, 1234, 1799):
        got, want = resumed.interval_at(t), reference.interval_at(t)
        assert got.start_seconds == want.start_seconds
        assert got.ring_prepared == want.ring_prepared == bool(km)
        for side in ("west", "east", "south", "north"):
            for part in ("value", "tendency"):
                a = getattr(getattr(got.fields["qr"], side), part)
                b = getattr(getattr(want.fields["qr"], side), part)
                assert a.tobytes() == b.tobytes()


def test_coarse_subhourly_default_preserves_a_passing_cell(tmp_path):
    from gpuwm.config import RunConfig
    from gpuwm.offline_child import child_edge_config, serve_child_edge

    cfg = RunConfig(nx=96, ny=160, nz=49, dx=1500., dy=1500., ztop=20000.,
                    dt=6., run_seconds=900., moist=True, mp_physics=18)
    path = tmp_path / "child.toml"
    path.write_text("[run]")
    table = _edge("qr qnr qh qnh", 900, isolated=True)
    selected = child_edge_config(cfg, path, 900.)
    result, report = serve_child_edge(table, selected, 900.)
    assert result.intervals[0] is table.intervals[0]
    assert report["envelope_km"] == 0
    assert all(v == 1 for v in report["served_fraction_of_source"].values())
    selected = child_edge_config(cfg, path, 900., edge_hold=6.25)
    result, report = serve_child_edge(table, selected, 900.)
    assert report["radius_columns"] == 3
    assert all(v == 0 for v in report["served_fraction_of_source"].values())


@pytest.mark.parametrize("moist", (0, 1))
@pytest.mark.parametrize("width", (1, 5))
def test_the_edge_strips_are_the_whole_snapshots(moist, width, monkeypatch):
    """The four strips coupled alone against the whole coupled volumes cut to them, byte for byte."""
    from gpuwm import offline_child

    rng = np.random.default_rng(3)
    nz, ny, nx = 7, 23, 31

    def field(*shape):
        return rng.normal(size=shape).astype(np.float32)

    fields = {"ZNW": np.linspace(1.0, 0.0, nz + 1) ** 1.2, "MUB": 9e4 + 1e3 * rng.random((ny, nx)), "MU": field(ny, nx) * 100,
              "U": field(nz, ny, nx + 1), "V": field(nz, ny + 1, nx), "W": field(nz + 1, ny, nx), "T": field(nz, ny, nx),
              "THM": field(nz, ny, nx), "PH": field(nz + 1, ny, nx), "MAPFAC_U": 1 + 0.01 * field(ny, nx + 1),
              "MAPFAC_V": 1 + 0.01 * field(ny + 1, nx), "MAPFAC_M": 1 + 0.01 * field(ny, nx)}
    told = dict.fromkeys(("valid_time", "geometry_sha256", "advisory_inferred_mp_physics", "source_physics_binding",
                          "target_mp_physics", "backend", "positive_definite_clamp", "vertical_remap", "conversion",
                          "terrain_policy"))
    state = SimpleNamespace(
        fields=fields, microphysics={"qv": abs(field(nz, ny, nx)), "nr": abs(field(nz, ny, nx)) * 1e5}, valid_time=None,
        receipt={**told, "path": "frame", "source_mp_physics": 8, "hybrid_opt": 2, "etac": 0.2, "p_top": 5000.0})
    monkeypatch.setattr(offline_child, "interpolate_parent_initial_state", lambda *args, **given: state)
    child_cfg = SimpleNamespace(use_theta_m=moist)
    donors = SimpleNamespace(info=SimpleNamespace(source_kind="history"))
    whole = offline_child._own_geography_boundary_snapshot(
        "frame", None, source_mp_physics=8, physics_binding=None, target_mp_physics=8, morr_rimed_ice=None, backend=None,
        child_eta_levels=None, child_cfg=child_cfg, geography=None, _donors=donors)
    strips, receipt = offline_child._own_geography_boundary_sides(
        state, path="frame", child_cfg=child_cfg, spec_bdy_width=width, _donors=donors)
    assert list(strips) == ["west", "east", "south", "north"]
    for side, held in strips.items():
        expected = offline_child.extract_lateral_side(whole.fields, side, width)
        assert set(held) == set(expected) and tuple(held) == receipt["field_inventory"]
        for name in held:
            assert held[name].dtype == np.float32
            assert held[name].tobytes() == expected[name].astype(np.float32).tobytes(), (side, name)
