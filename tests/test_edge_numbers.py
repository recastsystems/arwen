"""The specified ring of the schemes that size a mass without a number themselves.

THE BREAKAGE THIS PREVENTS.  A source with hydrometeors (HRRR, RRFS) brought its
rain, snow and graupel in over the edge with no number under these schemes: the
number was thinned in the first interior rows while the mass was put back every
step, and the scheme held the mass at its largest particle, a strip of false
echo along the inflow edge.
"""
from types import SimpleNamespace

import numpy as np
import pytest

from gpuwm import correct_mode
from gpuwm.boundary_fields import (
    BOUNDARY_HYDROMETEOR_MASSES, admissible_boundary_inventory,
    boundary_hydrometeor_fields, source_boundary_species)
from gpuwm.config import RunConfig
from gpuwm.ingest import lateral_bc

FIVE = BOUNDARY_HYDROMETEOR_MASSES
NSSL = ("qndrop", "qnr", "qni", "qns", "qng", "qvolg")


def _cfg(mp, **overrides):
    values = dict(nx=12, ny=12, nz=24, dx=3000.0, dy=3000.0, ztop=16000.0,
                  dt=15.0, run_seconds=60.0, moist=True, specified=True,
                  mp_physics=mp)
    return RunConfig(**{**values, **overrides})


def _exact(mp):
    return _cfg(mp, **correct_mode.resolve("exact").settings)


def _start(mp, **overrides):
    from test_real_init import _analyzed_hrrr_real_init
    result, cfg = _analyzed_hrrr_real_init(
        mp, shape=(12, 13), specified=True, cloud_water=[0.0, 1e-5, 2e-5, 5e-5, 2e-4, 3e-4],
        init_kwargs={"boundary_species": source_boundary_species("hrrr-prs")}, **overrides)
    return result.state, cfg


def _ring(state):
    """The coupled frame, uncoupled in the scheme's native units."""
    coupled = lateral_bc._coupled_device_fields(state)
    mu = state.total_mu()
    chm = state.c1h[:, None, None] * mu[None] + state.c2h[:, None, None]
    return {name: coupled[name] / chm for name in state._external_scalar_boundary_fields}


def _density(state):
    from gpuwm.ingest.edge_numbers import _LevelAir
    mu = state.total_mu()
    return np.stack([_LevelAir(state, mu, k).rho() for k in range(state.qv.shape[0])])


def test_wdm6_takes_the_measured_drop_numbers_on_every_frame():
    """The analysis counts drops per kg. WDM6 uses nr/(rho*qr) in its slope."""
    from test_real_init import _analyzed_hrrr_real_init

    frames = []
    for factor in (1, 2):
        counts = {"nc": 1e8 * factor, "nr": 2e3 * factor}
        extra = {"Q" + name.upper() + suffix: value for name, value in counts.items()
                 for suffix in ("", "_SFC")}
        result, cfg = _analyzed_hrrr_real_init(
            16, shape=(12, 13), specified=True, extra_fields=extra,
            init_kwargs={"boundary_species": source_boundary_species("hrrr"),
                         "boundary_only": factor == 2})
        state = result.state
        ring = _ring(state)
        assert set(counts) <= set(ring)
        assert admissible_boundary_inventory(cfg, ring)
        volume = np.asarray(result.total_specific_volume, dtype=np.float32)
        assert np.ptp(volume) > 1.0
        for name, per_kg in counts.items():
            expected = per_kg / volume
            np.testing.assert_allclose(getattr(state, name), expected, rtol=2e-6)
            np.testing.assert_allclose(ring[name], expected, rtol=2e-6)
        frames.append(state)
    interval = lateral_bc.build_state_lateral_boundaries(frames, [0., 3600.]).intervals[0]
    assert lateral_bc.paired_ring_numbers(interval.fields, FIVE) == ("nc", "nr")
    for name in counts:
        face = interval.fields[name].west
        np.testing.assert_allclose(face.tendency * 3600., face.value, rtol=2e-6)


def test_wdm6_only_carries_analyzed_numbers_beside_their_own_mass():
    from gpuwm.boundary_fields import potential_external_scalar_fields

    state, cfg = _start(16)
    assert state._external_scalar_boundary_fields == ("qv", *FIVE)
    assert admissible_boundary_inventory(cfg, ("qv", *FIVE))
    assert admissible_boundary_inventory(cfg, ("qv", "qr", "nr"))
    assert not admissible_boundary_inventory(cfg, ("qv", "qr", "nc"))
    assert potential_external_scalar_fields(cfg, boundary_species=FIVE) == ("qv", *FIVE, "nc", "nr")
    extra = {"QNR": 2e3, "QNR_SFC": 2e3}
    state, _ = _start(16, extra_fields=extra)
    assert state._external_scalar_boundary_fields == ("qv", *FIVE, "nr")
    exact, _ = _start(16, extra_fields=extra, **correct_mode.resolve("exact").settings)
    assert exact._external_scalar_boundary_fields == ("qv", *FIVE)
    np.testing.assert_allclose(exact.nr, 2e3, rtol=2e-6)


def test_an_nssl_ring_carries_the_moments_of_its_masses():
    assert boundary_hydrometeor_fields(_cfg(18), FIVE) == (*FIVE, *NSSL)
    assert boundary_hydrometeor_fields(_cfg(18), ("qr",)) == ("qr", "qnr")
    assert admissible_boundary_inventory(_cfg(18), ("qv", *FIVE, *NSSL))
    assert boundary_hydrometeor_fields(_exact(18), FIVE) == FIVE
    # The one-moment NSSL (19, 21) reads no number.
    one = dict(nssl_2moment_on=0, nssl_hail_on=0, nssl_density_on=0)
    assert boundary_hydrometeor_fields(_cfg(18, **one), FIVE) == FIVE


def test_an_nssl_ring_number_is_the_schemes_own():
    """calcnfromq: exponentials of 8e6, 3e8 (nssl_snow_number = "edge") and 2e5 m^-4 at 1000, 100 and 700 kg m^-3."""
    state, _ = _start(18)
    ring, rho = _ring(state), _density(state)
    p = 1.0e5 * (287.04 * np.asarray(state.total_theta()) * (1 + 1.6077 * np.asarray(state.qv))
                 * rho / 1.0e5) ** 1.4
    assert 0.05 < rho.min() < rho.max() < 1.4 and p.max() < 1.02e5
    for mass, number, intercept, bulk in (("qr", "qnr", 8.0e6, 1000.0), ("qs", "qns", 3.0e8 * 0.3, 100.0),
                                          ("qg", "qng", 2.0e5, 700.0)):
        q = np.asarray(ring[mass], np.float64)
        wet = q > 1e-9
        assert wet.sum() > 500
        n0 = 3.0e8 if mass == "qs" else intercept
        own = intercept * (q * rho / (np.pi * bulk * n0)) ** 0.25 / rho
        if mass == "qg":
            own = np.minimum(own, q / 9.896e-9)
        np.testing.assert_allclose(ring[number][wet], own[wet], rtol=2e-3)
        np.testing.assert_array_equal(ring[number][~(q > 0)], 0.0)
    cloud = ring["qc"] > 1e-9
    np.testing.assert_allclose(ring["qndrop"][cloud], np.minimum(ring["qc"][cloud] * 3.2747913e11, 408163264.0), rtol=1e-5)
    ice = ring["qi"] > 1e-9
    np.testing.assert_allclose(ring["qni"][ice], ring["qi"][ice] / 4.712391e-10, rtol=1e-5)
    grains = ring["qg"] > 1e-9
    np.testing.assert_allclose(ring["qvolg"][grains], ring["qg"][grains] / 700.0, rtol=1e-5)
    # The start is the scheme's to size, at its first call: its zeros stay.
    for name in NSSL:
        assert not np.asarray(getattr(state, name)).any()


def test_an_nssl_number_the_analysis_gives_is_kept():
    state, _ = _start(18)
    state.qnr[:, 3, 4] = 123.0
    ring = _ring(state)
    np.testing.assert_allclose(ring["qnr"][:, 3, 4], 123.0, rtol=1e-6)


def test_exact_mode_keeps_the_ring_of_wrf():
    state, _ = _start(18, **correct_mode.resolve("exact").settings)
    assert not set(NSSL) & set(state._external_scalar_boundary_fields)


def test_an_nssl_ring_number_is_held_and_closed_with_its_mass():
    names = ("qr", "qnr", "qg", "qng", "qvolg")
    rng = np.random.default_rng(3)
    tables = {}
    for name, scale in zip(names, (1e-4, 1e4, 1e-4, 1e2, 1e-7)):
        for side in ("west", "east", "south", "north"):
            shape = (4, 30, 5) if side in ("west", "east") else (4, 5, 30)
            tables[name, side, "value"] = (rng.random(shape) ** 6 * scale).astype(np.float32)
            tables[name, side, "tendency"] = np.zeros(shape, np.float32)
    before = {key: value.copy() for key, value in tables.items()}
    lateral_bc.hold_hydrometeor_ring_envelope(
        lambda name, side, item: tables[name, side, item], names, 3600.0, 4)
    cut = tables["qr", "west", "value"] / before["qr", "west", "value"]
    assert cut.min() < 0.5
    np.testing.assert_allclose(tables["qnr", "west", "value"] / before["qnr", "west", "value"], cut, rtol=1e-4)
    np.testing.assert_allclose(tables["qvolg", "west", "value"] / before["qvolg", "west", "value"],
                               tables["qg", "west", "value"] / before["qg", "west", "value"], rtol=1e-4)
    # The last step of an interval can cancel the number to zero beside its mass.
    shape = (3, 6, 6)
    state = SimpleNamespace(
        qr=np.full(shape, 1e-4, np.float32), qnr=np.zeros(shape, np.float32),
        alt=np.full(shape, 1.0, np.float32), p=np.full(shape, 9e4, np.float32),
        thp=np.zeros(shape, np.float32), thb=np.full(3, 300.0, np.float32), use_theta_m=0)
    assert lateral_bc.close_ring_numbers(state, _cfg(18, nx=6, ny=6, nz=3), (("qr", "qnr"),)) == 3 * 20
    np.testing.assert_allclose(state.qnr[:, 0], 8.0e6 * (1e-4 / (np.pi * 1000 * 8.0e6)) ** 0.25, rtol=1e-3)
    assert not state.qnr[:, 1:-1, 1:-1].any()


def test_a_packed_members_nssl_edge_numbers_are_put_back_and_closed_as_alone(monkeypatch):
    """gpuwm.ensemble.batch_boundaries reads the same pairs as a run alone."""
    from gpuwm import numerics
    from gpuwm.ensemble.batch_boundaries import _ring_number_closure, force_back_scalars
    monkeypatch.setattr(numerics, "peek", lambda: "fast")
    cfg, names = _cfg(18, nx=6, ny=6, nz=3), ("qv", *FIVE, *NSSL)
    assert set(names) <= set(force_back_scalars(cfg, names))
    shape = (2, 3, 6, 6)
    member = {name: np.zeros(shape, np.float32) for name in (*FIVE, *NSSL, "qv", "thp")}
    member["qr"][...] = member["qg"][...] = 1.0e-4
    member.update(alt=np.ones(shape, np.float32), p=np.full(shape, 9e4, np.float32))
    arrays = {**member, "thb": np.full(3, 300.0, np.float32)}
    state = SimpleNamespace(members=2, use_theta_m=0, storage=SimpleNamespace(arrays=arrays),
                            member_view=lambda name, m: arrays[name][m] if name in member else arrays[name])
    tables = SimpleNamespace(
        boundaries=[SimpleNamespace(intervals=[SimpleNamespace(start_seconds=0.0, end_seconds=3600.0)])],
        select=lambda clock: SimpleNamespace(interval=0, offset=np.float32(3600.0)))
    _ring_number_closure(state, cfg, tables, None, list(names))()
    for name in ("qnr", "qng", "qvolg"):
        assert (member[name][:, :, 0] > 0).all() and not member[name][:, :, 1:-1, 1:-1].any()


def test_a_start_on_a_preparation_without_them_is_not_refused():
    from gpuwm.prepared_single_domain_forecast import refuse_ring_without_numbers

    def reader(fields):
        return SimpleNamespace(header={"metadata": {"lbc": {"intervals": [{"fields": list(fields)}]}}})

    old = ("mu", "phi", "theta", "u", "v", "qv", *FIVE)
    for mp in (9, 18, 56):
        assert admissible_boundary_inventory(_cfg(mp), ("qv", *FIVE))
        refuse_ring_without_numbers(_cfg(mp), reader(old), source="hrrr", prepared_root=None)


# ------------------------------------------- a preparation made before 3.1.4

def _later(state):
    """The same ground an hour on: other air, less rain, the snow gone from half of it."""
    for name, factor in (("qc", 1.5), ("qr", 0.4), ("qi", 2.0), ("qs", 0.7), ("qg", 3.0)):
        if getattr(state, name, None) is None:
            continue
        value = np.asarray(getattr(state, name)).copy()
        value *= np.float32(factor)
        if name == "qs":
            value[:, ::2] = 0.0
        getattr(state, name)[...] = value
    state.thp += np.float32(1.5)
    state.mup += np.float32(120.0)
    state.qv *= np.float32(1.1)
    return state


def _series(mp, *, pieces=1):
    """``(cfg, coord, base, boundaries)`` of a preparation of this release."""
    from test_real_init import _analyzed_hrrr_real_init
    made = [_analyzed_hrrr_real_init(
        mp, shape=(12, 13), specified=True, cloud_water=[0.0, 1e-5, 2e-5, 5e-5, 2e-4, 3e-4],
        terrain_m=700.0, init_kwargs={"boundary_species": source_boundary_species("hrrr-prs")})
        for _ in range(2)]
    (first, cfg), (last, _) = made
    boundaries = lateral_bc.build_state_lateral_boundaries(
        [first.state, _later(last.state)], [0.0, 3600.0])
    if pieces > 1:
        interval = boundaries.intervals[0]
        names = [n for n in interval.fields if n in lateral_bc._HYDROMETEOR_RING_FIELDS]
        knots = {(name, side): np.stack([
            np.asarray(getattr(interval.fields[name], side).value) * np.float32(1.0 + 0.1 * k)
            for k in range(1, pieces)]) for name in names for side in ("west", "east", "south", "north")}
        lateral_bc.attach_ring_motion(interval, lateral_bc.RingMotion(pieces, knots))
    return cfg, first, boundaries


def _as_before_314(cfg, boundaries):
    """The same boundary as an older release sealed it: the masses alone."""
    from dataclasses import replace

    from gpuwm.ingest.edge_numbers import edge_number_pairs
    lost = {moment for _, moment in edge_number_pairs(cfg)}
    intervals = []
    for one in boundaries.intervals:
        old = lateral_bc.BoundaryInterval(
            one.start_seconds, one.end_seconds,
            {name: value for name, value in one.fields.items() if name not in lost})
        motion = lateral_bc.interval_ring_motion(one)
        if motion is not None:
            lateral_bc.attach_ring_motion(old, lateral_bc.RingMotion(
                motion.pieces, {key: value for key, value in motion.knots.items() if key[0] not in lost}))
        intervals.append(old)
    return replace(boundaries, intervals=tuple(intervals)), lost


@pytest.mark.parametrize("mp", (9, 18, 56))
def test_an_older_preparations_edge_is_given_its_numbers_as_it_is_read(mp):
    """They are the numbers a preparation of this release makes: the rule reads
    the same air out of the sealed tables."""
    from gpuwm.ingest.edge_numbers import number_sealed_edge
    cfg, start, fresh = _series(mp)
    old, lost = _as_before_314(cfg, fresh)
    assert lost and lost <= set(fresh.intervals[0].fields)
    numbered = number_sealed_edge(cfg, old, coord=start.coord, base=start.base)
    want, got = fresh.intervals[0], numbered.intervals[0]
    assert set(got.fields) == set(want.fields)
    for name, field in want.fields.items():
        for side in ("west", "east", "south", "north"):
            a, b = getattr(field, side), getattr(got.fields[name], side)
            if name not in lost:
                assert b is getattr(old.intervals[0].fields[name], side)
                continue
            first, last = np.asarray(a.value, np.float64), a.value + np.asarray(a.tendency, np.float64) * 3600.0
            assert (first > 0).sum() > 100
            np.testing.assert_allclose(b.value, first, rtol=2e-3, err_msg=f"{name} {side}")
            np.testing.assert_allclose(b.value + np.asarray(b.tendency, np.float64) * 3600.0, last,
                                       rtol=4e-3, atol=2e-6 * first.max(), err_msg=f"{name} {side} at the end")


def test_an_older_nssl_edge_gets_the_snow_number_the_run_names():
    """The later one by default, and that of WRF 4.6.1 in a run that is carried on with it."""
    from dataclasses import replace

    from gpuwm.ingest.edge_numbers import number_sealed_edge
    cfg, start, fresh = _series(18)
    old, _ = _as_before_314(cfg, fresh)
    assert cfg.nssl_snow_number == "edge" and "qns" not in old.intervals[0].fields
    later, former = (np.asarray(number_sealed_edge(one, old, coord=start.coord, base=start.base)
                                .intervals[0].fields["qns"].west.value, np.float64)
                     for one in (cfg, replace(cfg, nssl_snow_number="wrf_461")))
    assert (former > 0).sum() > 100
    np.testing.assert_allclose(later[former > 0] / former[former > 0], 10.0 ** 1.5, rtol=1e-3)


def test_a_given_edge_keeps_the_identity_its_checkpoints_name():
    """A run that began on the older preparation goes on from its checkpoint."""
    from gpuwm.ingest.edge_numbers import number_sealed_edge
    from gpuwm.state_serialization_contract import (
        lateral_boundary_prefix_identity, setup_fingerprint)
    cfg, start, fresh = _series(18)
    old, _ = _as_before_314(cfg, fresh)
    start.state.lateral_boundaries = old
    sealed = setup_fingerprint(start.state), lateral_boundary_prefix_identity(start.state)
    start.state.lateral_boundaries = number_sealed_edge(cfg, old, coord=start.coord, base=start.base)
    assert "qnr" in start.state.lateral_boundaries.intervals[0].fields
    assert (setup_fingerprint(start.state), lateral_boundary_prefix_identity(start.state)) == sealed


def test_the_knots_of_a_moved_ring_are_given_numbers_too():
    from gpuwm.ingest.edge_numbers import edge_number_pairs, number_sealed_edge
    cfg, start, fresh = _series(18, pieces=4)
    old, _ = _as_before_314(cfg, fresh)
    numbered = number_sealed_edge(cfg, old, coord=start.coord, base=start.base)
    motion = lateral_bc.interval_ring_motion(numbered.intervals[0])
    assert motion.pieces == 4
    for mass, moment in edge_number_pairs(cfg):
        for side in ("west", "east", "south", "north"):
            grains, number = motion.knots[mass, side], motion.knots[moment, side]
            assert number.shape == grains.shape
            np.testing.assert_array_equal(number > 0, grains > 0)


@pytest.mark.parametrize("kept, numbered_at_end", [(5.0e-7, True), (0.0, False)])
def test_a_mass_that_nearly_leaves_keeps_a_number_and_its_rounding_gets_none(kept, numbered_at_end):
    """The end of an interval is a start and a tendency in FP32.  What that leaves of a
    mass that is gone is no mass; five parts in ten million of it still are."""
    from dataclasses import replace

    from gpuwm.ingest.edge_numbers import number_sealed_edge
    cfg, start, fresh = _series(18)
    old, _ = _as_before_314(cfg, fresh)
    one = old.intervals[0]
    snow = lateral_bc.FieldBoundary(**{side: replace(
        table, tendency=(-table.value.astype(np.float64) * (1.0 - kept) / 3600.0).astype(np.float32))
        for side in ("west", "east", "south", "north") for table in (getattr(one.fields["qs"], side),)})
    old = replace(old, intervals=(lateral_bc.BoundaryInterval(
        one.start_seconds, one.end_seconds, {**one.fields, "qs": snow}),))
    row = number_sealed_edge(cfg, old, coord=start.coord, base=start.base).intervals[0].fields["qns"].west
    wet = snow.west.value > 0
    assert wet.sum() > 100
    end = row.value + np.asarray(row.tendency, np.float64) * 3600.0
    # A number that ends at none leaves the rounding of its own start behind.
    assert ((end > 3.0e-7 * row.value)[wet]).mean() == (1.0 if numbered_at_end else 0.0)


def test_an_edge_that_already_has_them_and_a_scheme_without_a_rule_are_left_alone():
    from gpuwm.ingest.edge_numbers import number_sealed_edge
    cfg, start, fresh = _series(18)
    assert number_sealed_edge(cfg, fresh, coord=start.coord, base=start.base) is fresh
    old, _ = _as_before_314(cfg, fresh)
    assert number_sealed_edge(_cfg(8), old, coord=start.coord, base=start.base) is old
    exact = _exact(18)
    assert number_sealed_edge(exact, old, coord=start.coord, base=start.base) is old


def test_an_edge_whose_air_cannot_be_read_runs_as_it_is_and_says_so(capsys, monkeypatch):
    from dataclasses import replace

    from gpuwm.ingest.edge_numbers import number_sealed_edge
    cfg, start, fresh = _series(18)
    old, _ = _as_before_314(cfg, fresh)
    one = old.intervals[0]
    bare = replace(old, intervals=(lateral_bc.BoundaryInterval(
        one.start_seconds, one.end_seconds, {k: v for k, v in one.fields.items() if k != "phi"}),))
    from gpuwm import explain
    monkeypatch.setattr(explain, "_PRINTED_ONCE", set())
    for _ in range(2):
        assert number_sealed_edge(cfg, bare, coord=start.coord, base=start.base) is bare
    said = capsys.readouterr().err
    assert said.count("This prepared start is from before 3.1.4: cloud, rain, ice, snow and graupel at its edge") == 1


def test_a_series_still_being_made_is_given_the_same_numbers(tmp_path):
    """An older preparation read interval by interval: the same words as read whole."""
    from gpuwm.ingest.boundary_stream import StreamedIntervals
    from gpuwm.ingest.edge_numbers import number_sealed_edge
    cfg, start, fresh = _series(18)
    old, lost = _as_before_314(cfg, fresh)
    series = StreamedIntervals.__new__(StreamedIntervals)
    series.bounds, series.fields = ((0.0, 3600.0),), tuple(old.intervals[0].fields)
    series._lock, series._loaded, series._number = __import__("threading").RLock(), {0: old.intervals[0]}, None
    stream = lateral_bc.LateralBoundaries(series, old.spec_bdy_width, old.spec_zone, old.relax_zone)
    whole = number_sealed_edge(cfg, old, coord=start.coord, base=start.base)
    assert number_sealed_edge(cfg, stream, coord=start.coord, base=start.base) is stream
    for name in lost:
        for side in ("west", "east", "south", "north"):
            a, b = (getattr(one.intervals[0].fields[name], side) for one in (whole, stream))
            np.testing.assert_array_equal(a.value, b.value)
            np.testing.assert_array_equal(a.tendency, b.tendency)


def test_the_cache_reader_gives_an_older_start_its_numbers(tmp_path, monkeypatch):
    """The whole road: an older cache on disk, read by the restore every door uses."""
    from gpuwm.ingest.prepared_cache import restore_prepared_cache, write_prepared_cache
    cfg, start, fresh = _series(18)
    old, lost = _as_before_314(cfg, fresh)
    lateral_bc.attach_lateral_boundaries(start.state, old)
    plane = np.ones((cfg.ny, cfg.nx), dtype=np.float32)
    layers = np.ones((9, cfg.ny, cfg.nx), dtype=np.float32)
    met = SimpleNamespace(fields={
        "LANDSEA": plane, "SKINTEMP": 280.0 * plane, "SOILT": 281.0 * layers, "SOILW": 0.2 * layers,
        "T2": 279.0 * plane, "U10": plane, "V10": plane})
    static = {"MAPFAC_M": plane, "MAPFAC_U": np.ones((cfg.ny, cfg.nx + 1), np.float32),
              "MAPFAC_V": np.ones((cfg.ny + 1, cfg.nx), np.float32), "F": 1e-4 * plane, "E": 0 * plane,
              "SINALPHA": 0 * plane, "COSALPHA": plane}
    start.state.set_map_coriolis(static["MAPFAC_M"], static["MAPFAC_U"], static["MAPFAC_V"], static["F"],
                                 static["E"], sina=static["SINALPHA"], cosa=static["COSALPHA"])
    write_prepared_cache(tmp_path / "sealed", identity={"source": "older"}, met=met, boundaries=old,
                         initial_result=start)
    state = restore_prepared_cache(tmp_path / "sealed", expected_identity={"source": "older"}, cfg=cfg,
                                   static=static, array_module=np).initial_result.state
    fields = state.lateral_boundaries.intervals[0].fields
    assert lost <= set(fields)
    np.testing.assert_allclose(fields["qnr"].west.value, fresh.intervals[0].fields["qnr"].west.value, rtol=2e-3)


# ------------------------------------------------------------- Milbrandt-Yau

def test_a_milbrandt_ring_number_is_that_of_the_schemes_entry_block():
    """module_mp_milbrandt2mom.F:1459-1510, transcribed in float64."""
    from math import gamma
    numbers = ("nc", "nr", "ni", "ns", "ng")
    assert boundary_hydrometeor_fields(_cfg(9), FIVE) == (*FIVE, *numbers)
    assert boundary_hydrometeor_fields(_exact(9), FIVE) == FIVE
    state, _ = _start(9)
    ring, rho = _ring(state), _density(state).astype(np.float64)
    theta, qv = np.asarray(state.total_theta(), np.float64), np.asarray(state.qv, np.float64)
    moist = 1 + 461.6 / 287.0 * qv
    pressure = 1.0e5 * (287.0 * theta * moist * rho / 1.0e5) ** (1004.5 / 717.5)
    t = theta * (pressure / 1.0e5) ** (287.0 / 1004.5)
    assert 250 < t.min() < 273 < t.max() < 300

    def held(mass, intercept, coefficient, power):
        n0 = np.broadcast_to(intercept, rho.shape)
        lam = (n0 * coefficient * gamma(1 + power) / (rho * ring[mass])) ** (1 / (1 + power))
        return n0 / lam / rho

    for mass in FIVE:
        wet = ring[mass] > 1e-9
        assert wet.sum() > 300
        own = {
            "qc": lambda: 2.0e8 / rho,
            "qr": lambda: held("qr", 1.0e7, np.pi / 6 * 1000.0, 3.0),
            "qi": lambda: 5.0 * np.exp(0.304 * (273.16 - np.maximum(233.0, t))) / rho,
            "qs": lambda: held("qs", np.minimum(2.0e8, 2.0e6 * np.exp(-0.12 * np.minimum(-0.001, t - 273.16))),
                               0.1597, 2.078),
            "qg": lambda: held("qg", 4.0e6, np.pi / 6 * 400.0, 3.0)}[mass]()
        np.testing.assert_allclose(ring["n" + mass[1]][wet], own[wet], rtol=3e-2)
    for name in numbers:
        assert not np.asarray(getattr(state, name)).any()


# ------------------------------------------------------------- NTU

@pytest.mark.parametrize("ccnty", [2, 4])
def test_an_ntu_ring_number_is_the_schemes_relation_of_temperature(ccnty):
    from gpuwm.ingest.edge_numbers import _LevelAir
    numbers = ("nc", "nr", "ns", "ng")
    assert boundary_hydrometeor_fields(_cfg(56), FIVE) == (*FIVE, *numbers)
    assert boundary_hydrometeor_fields(_exact(56), FIVE) == FIVE
    state, _ = _start(56, ntu_ccnty=ccnty)
    ring, mu = _ring(state), state.total_mu()
    t = np.stack([_LevelAir(state, mu, k).temperature() for k in range(state.qv.shape[0])])
    bounds = {"qc": (1.0e-6, 1.0e-4), "qr": (2.0e-5, 6.0e-3), "qs": (1.0e-5, 1.0e-2), "qg": (1.0e-5, 2.0e-2)}
    for mass, number in zip(("qc", "qr", "qs", "qg"), numbers):
        wet = (ring[mass] > 1e-9) & (t > 235.0)
        assert wet.sum() > 200
        bulk = {"qc": 1000.0, "qr": 1000.0, "qs": 910.0}.get(mass, np.where(t >= 273.15, 900.0, 642.0))
        mean = np.cbrt(ring[mass] / (np.pi / 6 * bulk * ring[number]))[wet]
        low, high = bounds[mass]
        # A size of the scheme's own range, well inside its largest particle.
        assert low < np.median(mean) < 0.5 * high, (mass, np.median(mean))
    warm = (ring["qr"] > 1e-9) & (t > 280.0)
    own = np.exp(-5793.7852 + 3191.1171 * np.log(t) - 582.73279 * np.log(t) ** 2 + 35.346854 * np.log(t) ** 3
                 + 0.25 * np.log(np.maximum(ring["qr"], 1e-30)))
    np.testing.assert_allclose(ring["nr"][warm], own[warm], rtol=1e-2)


@pytest.mark.parametrize("mp", (9, 18, 56, 8, 28, 10))
def test_the_check_of_a_prepared_start_names_the_plain_edge_of_every_scheme(mp):
    """The check asks with a view of the configuration that has five of its settings and no source.

    Breakage: every single-domain NSSL forecast stopped before its first step with "'types.SimpleNamespace' object
    has no attribute 'nssl_2moment_on'" (3 km HRRR start with NSSL and Noah).
    """
    from gpuwm.prepared_single_domain_forecast import _lbc_field_inventories
    cfg = SimpleNamespace(moist=True, mp_physics=mp)
    assert ["mu", "phi", "qv", "theta", "u", "v"] in _lbc_field_inventories(cfg)
