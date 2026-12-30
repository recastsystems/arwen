"""fractional_seaice = 1 reaches the RUC initial state the way real.exe builds it.

Before this, every preparation road called the soil ingest at its default
(binary, 0.5), so a sea-ice fraction in [0.02, 0.5) was zeroed and one in
[0.5, 1) snapped to 1 before the run started: the 0.02 threshold the seam,
the LSM and the lake read had no cell to act on.  Measured on the go door
(GFS start over the Gulf of St Lawrence, 2026-02-10 18Z): GFS carried 62
points in the band, the prepared input none, in the fractional_seaice = 1
arm too.

The referee is the HRRR v4.1.21 fork's share/module_soil_pre.F
adjust_for_seaice_post, RUCLSMSCHEME arm (:337-393), transcribed below as a
scalar loop independent of gpuwm.ingest.ruc_soil.fractional_sea_ice_post.
"""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np

from tests.test_soil_node_contract import _node_contract

ROOT = Path(__file__).resolve().parents[1]


def _fork_ruc_post(xice, tsk, sst, tmn, tslb, smois, sh2o, *, flag_sst):
    """module_soil_pre.F:337-393 (fork), one cell at a time, float32."""
    f = np.float32
    n = tslb.shape[0]
    tsk = tsk.astype(f).copy()
    tslb = tslb.astype(f).copy()
    smois = smois.astype(f).copy()
    sh2o = sh2o.astype(f).copy()
    for j in range(xice.shape[0]):
        for i in range(xice.shape[1]):
            x = f(xice[j, i])
            if not x > f(0):
                continue
            t = f(tsk[j, i])
            if flag_sst:
                t = f(x * f(min(f(271.4), t)) + f(f(1) - x) * f(sst[j, i]))
            else:
                t = f(x * f(min(f(271.4), t)) + f(f(1) - x) * t)
            tsk[j, i] = t
            total = f(3.0)
            tslb[0, j, i] = t
            tslb[n - 1, j, i] = f(tmn[j, i])
            for loop in range(2, n):
                mid = f(f(f(total / f(n)) / f(4.0))
                        + f(f(loop - 2) * f(total / f(n))))
                tslb[loop - 1, j, i] = f(f(f(f(total - mid) * t)
                                           + f(mid * f(tmn[j, i]))) / total)
            smois[:, j, i] = f(1.0)
            sh2o[:, j, i] = f(0.0)
    return tsk, tslb, smois, sh2o


def _fields(shape, xice, *, sst=None):
    from gpuwm.ingest.soil_contract import (MAPPED_SOIL_MOISTURE,
                                            MAPPED_SOIL_TEMPERATURE)
    fields = {"SKINTEMP": np.full(shape, 268.0), "LANDSEA": np.zeros(shape),
              "SEAICE": np.asarray(xice, dtype=np.float64),
              "SNOW": np.zeros(shape), "SNOWH": np.zeros(shape),
              MAPPED_SOIL_TEMPERATURE: np.full((9, *shape), 280.0),
              MAPPED_SOIL_MOISTURE: np.full((9, *shape), 0.3)}
    if sst is not None:
        fields["SST"] = np.asarray(sst, dtype=np.float64)
    return fields


def _kw(shape):
    return dict(sf_surface_physics=3, num_soil_layers=9,
                soil_type=np.full(shape, 14),
                deep_soil_temperature=np.full(shape, 280.0),
                soil_layer_contract=_node_contract(),
                landmask=np.zeros(shape), water_temperature_policy="wrf_compat")


def test_fractional_sea_ice_post_is_the_fork_arm():
    from gpuwm.ingest.ruc_soil import fractional_sea_ice_post
    rng = np.random.default_rng(7)
    shape = (3, 5)
    xice = np.array([[0, .02, .05, .3, .49], [.5, .7, .99, 1, 0],
                     [.1, .2, 0, .45, .03]], dtype=np.float32)
    tsk = rng.uniform(255, 276, shape).astype(np.float32)
    sst = rng.uniform(270, 279, shape).astype(np.float32)
    tmn = np.where(xice > 0, 271.4, 280.0).astype(np.float32)
    tslb = rng.uniform(260, 285, (9, *shape)).astype(np.float32)
    smois = rng.uniform(.1, .4, (9, *shape)).astype(np.float32)
    sh2o = smois.copy()
    for flag_sst in (True, False):
        got = fractional_sea_ice_post(
            xice=xice, tsk=tsk, sst=sst if flag_sst else None,
            deep_soil_temperature=tmn, soil_temperature=tslb,
            soil_moisture=smois, liquid_moisture=sh2o)
        want = _fork_ruc_post(xice, tsk, sst, tmn, tslb, smois, sh2o,
                              flag_sst=flag_sst)
        for g, w in zip(got, want):
            np.testing.assert_array_equal(
                np.asarray(g, np.float32).view(np.uint32),
                np.asarray(w, np.float32).view(np.uint32))


def test_ruc_soil_keeps_the_fraction_and_builds_the_ice_column():
    from gpuwm.ingest.ruc_soil import preprocess_land_surface_soil
    shape = (1, 4)
    xice = [[.01, .2, .7, 1.0]]
    sst = [[272.0, 271.8, 271.5, 271.4]]
    fields = _fields(shape, xice, sst=sst)
    default = preprocess_land_surface_soil(fields, **_kw(shape))
    binary = preprocess_land_surface_soil(fields, fractional_seaice=False,
                                          **_kw(shape))
    frac = preprocess_land_surface_soil(fields, fractional_seaice=True,
                                        **_kw(shape))
    # the default is the binary arm, word for word
    for name in ("tsk", "soil_temperature", "soil_moisture",
                 "liquid_moisture", "landmask", "xland", "xice"):
        np.testing.assert_array_equal(getattr(default, name),
                                      getattr(binary, name))
    np.testing.assert_array_equal(binary.xice, [[0, 0, 1, 1]])
    np.testing.assert_array_equal(np.asarray(frac.xice, np.float32),
                                  np.float32([[0, .2, .7, 1]]))
    np.testing.assert_array_equal(frac.landmask, [[0, 1, 1, 1]])
    # the ice cells take the fork's blended TSK and ice column
    want = _fork_ruc_post(
        np.asarray(frac.xice, np.float32), np.float32([[268, 268, 268, 268]]),
        np.float32(sst), np.asarray(frac.deep_soil_temperature, np.float32),
        np.asarray(binary.soil_temperature, np.float32),
        np.asarray(binary.soil_moisture, np.float32),
        np.asarray(binary.liquid_moisture, np.float32), flag_sst=True)
    ice = np.asarray(frac.xice) > 0
    np.testing.assert_array_equal(np.asarray(frac.tsk, np.float32)[ice],
                                  want[0][ice])
    np.testing.assert_array_equal(
        np.asarray(frac.soil_temperature, np.float32)[:, ice], want[1][:, ice])
    np.testing.assert_array_equal(np.asarray(frac.soil_moisture)[:, ice], 1.0)
    np.testing.assert_array_equal(np.asarray(frac.liquid_moisture)[:, ice], 0.0)
    # the open-water cell below 0.02 is the binary arm's
    np.testing.assert_array_equal(np.asarray(frac.tsk)[0, 0],
                                  np.asarray(binary.tsk)[0, 0])


def test_every_preparation_road_hands_the_soil_ingest_the_switch():
    """A road that calls the soil ingest without fractional_seaice runs the
    binary arm under fractional_seaice = 1 and erases every fraction."""
    calls = []
    for path in sorted((ROOT / "gpuwm").rglob("*.py")) + sorted(
            (ROOT / "tilestream").rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if (isinstance(node, ast.Call)
                    and getattr(node.func, "id", getattr(node.func, "attr", None))
                    == "preprocess_land_surface_soil"):
                keys = {k.arg for k in node.keywords}
                # and real.exe's seaice_threshold, or the HRRR recipe's
                # 271.4 K open-water-to-ice rule silently does not run there,
                # and WRF's least fraction, which depends on the line of the code
                calls.append((path.relative_to(ROOT).as_posix(), node.lineno,
                              {"fractional_seaice", "seaice_threshold",
                               "ice_fraction_floor"} <= keys))
    assert len(calls) >= 10, calls
    missing = [c for c in calls if not c[2]]
    assert not missing, missing


def test_preparation_keeps_the_real_002_boundary():
    from gpuwm.ingest.ruc_soil import preprocess_land_surface_soil
    edge = np.float32(0.02)
    below = np.nextafter(edge, np.float32(0.0))
    above = np.nextafter(edge, np.float32(1.0))
    # The static/mapped carrier is float64, even for source REAL values.
    xice = np.asarray([[below, edge, above, 0.0199999993]], np.float64)
    assert xice[0, 1] < 0.02
    assert np.float32(xice[0, 3]) == edge
    fields = _fields((1, 4), xice, sst=np.full((1, 4), 272.0))
    actual = preprocess_land_surface_soil(
        fields, fractional_seaice=True, **_kw((1, 4)))
    want = xice.astype(np.float32)
    want[want < edge] = 0.0
    np.testing.assert_array_equal(
        np.asarray(actual.xice, np.float32).view(np.uint32),
        want.view(np.uint32))
    np.testing.assert_array_equal(actual.landmask, [[0, 1, 1, 1]])


#: SKINTEMP, SST and SEAICE of eleven water cells planted into a met_em file, and the SEAICE and TSK that real.exe of
#: WRF 4.6.1 wrote for them (sf_surface_physics = 3, fractional_seaice = 1, seaice_threshold = 271.4).
REAL_EXE = np.array([
    (271.00, 271.9, 0.00, 0.25, 271.67498779296875), (271.39, 271.9, 0.00, 0.25, 271.7724914550781),
    (271.41, 271.9, 0.00, 0.00, 271.8999938964844), (271.50, 271.2, 0.00, 0.00, 271.20001220703125),
    (265.00, 272.0, 0.00, 0.25, 270.25), (271.00, 271.9, 0.01, 0.25, 271.67498779296875),
    (271.00, 271.9, 0.10, 0.25, 271.67498779296875), (271.00, 271.9, 0.30, 0.30, 271.6300048828125),
    (271.00, 271.9, 0.60, 0.60, 271.3599853515625), (273.00, 274.0, 0.10, 0.25, 273.3500061035156),
    (273.00, 274.0, 0.60, 0.60, 272.44000244140625)], np.float32).T[:, None, :]


def test_an_ice_cell_of_wrfs_ruc_holds_a_quarter_of_ice_at_least():
    """WRF raises the fraction before it blends the skin; without that a start had other ice and up to 1.8 K other skin."""
    from gpuwm.ingest.ruc_soil import preprocess_land_surface_soil
    skin, sst, given, fraction, blended = REAL_EXE
    shape = skin.shape
    fields = {**_fields(shape, given, sst=sst), "SKINTEMP": skin.astype(np.float64)}
    start = lambda **kw: preprocess_land_surface_soil(fields, fractional_seaice=True, seaice_threshold=271.4, **kw, **_kw(shape))
    wrf, hrrr = start(ice_fraction_floor=0.25), start()
    np.testing.assert_array_equal(np.asarray(wrf.xice, np.float32), fraction)
    np.testing.assert_array_equal(np.asarray(wrf.tsk, np.float32), blended)
    np.testing.assert_array_equal(np.asarray(wrf.soil_temperature[0], np.float32)[fraction > 0], blended[fraction > 0])
    # HRRR's own real.exe has the line commented out: the fractions stay, and so does what is ice.
    np.testing.assert_array_equal(np.asarray(hrrr.xice, np.float32), np.where(fraction > 0, given, 0))
    np.testing.assert_array_equal(hrrr.landmask, wrf.landmask)


def test_the_least_fraction_goes_with_wrfs_line_of_the_code():
    from types import SimpleNamespace
    from gpuwm.core.landuse import ice_fraction_floor_of
    run = lambda **kw: SimpleNamespace(**{**dict(sf_surface_physics=3, fractional_seaice=1, ruc_qvg_cold_start="wrf"), **kw})
    assert ice_fraction_floor_of(run()) == 0.25
    for other in (dict(ruc_qvg_cold_start="air"), dict(fractional_seaice=0), dict(sf_surface_physics=2), dict(sf_surface_physics=4)):
        assert ice_fraction_floor_of(run(**other)) == 0.0, other


def test_later_ice_records_hold_the_same_least_fraction():
    from gpuwm.surface_series import snapped_ice
    land = np.array([[False, False, False, True]])
    ice = np.array([[0.01, 0.1, 0.6, 0.9]], np.float32)
    got = lambda **kw: np.asarray(snapped_ice(ice, land, fractional=True, **kw), np.float32)[0, :3]
    np.testing.assert_array_equal(got(floor=0.25), np.float32([0, 0.25, 0.6]))
    np.testing.assert_array_equal(got(), np.float32([0, 0.1, 0.6]))


def _sealed(start):
    from gpuwm.native_wrf_contract import canonical_noah_surface
    return {name: np.asarray(value) for name, value in canonical_noah_surface(start).items()}


def test_a_start_prepared_before_314_gets_the_least_fraction_as_it_is_read():
    """It was refused. The eleven cells real.exe wrote, sealed with the analysed fractions, against a new preparation."""
    from types import SimpleNamespace
    from gpuwm.ingest.prepared_cache import surface_as_read
    from gpuwm.ingest.ruc_soil import preprocess_land_surface_soil
    skin, sst, given, fraction, _ = REAL_EXE
    shape = skin.shape
    fields = {**_fields(shape, given, sst=sst), "SKINTEMP": skin.astype(np.float64)}
    start = lambda **kw: _sealed(preprocess_land_surface_soil(
        fields, fractional_seaice=True, seaice_threshold=271.4, **kw, **_kw(shape)))
    old, new, static = start(), start(ice_fraction_floor=0.25), {"LANDMASK": np.zeros(shape)}
    run = lambda **kw: SimpleNamespace(**{**dict(sf_surface_physics=3, fractional_seaice=1, ruc_qvg_cold_start="wrf"), **kw})
    met = {"SKINTEMP": fields["SKINTEMP"], "LANDSEA": np.zeros(shape)}
    read = lambda surface, cfg=run(), part=slice(None), **domain: surface_as_read(
        {name: value[..., part] for name, value in surface.items()}, identity={"domain_config": domain}, cfg=cfg,
        met_fields={name: value[..., part] for name, value in met.items()}, static={"LANDMASK": static["LANDMASK"][..., part]})
    got = read(old)
    assert set(got) == set(new) and (old["SEAICE"] != new["SEAICE"]).sum() == 6
    for name, value in new.items():
        assert got[name].dtype == value.dtype, name
        if name in ("TSK", "TSLB"):  # the water's temperature is worked out of the blend: to the last place
            np.testing.assert_array_max_ulp(np.float32(got[name]), np.float32(value), maxulp=1)
        else:
            np.testing.assert_array_equal(got[name], value, err_msg=name)
    # A part of the domain reads the words of the whole; a new start and HRRR's line of the code are left alone.
    parts = [read(old, part=slice(i, i + 4)) for i in range(0, shape[1], 4)]
    for name, value in got.items():
        np.testing.assert_array_equal(np.concatenate([part[name] for part in parts], axis=-1), value)
    for same in (read(new), read(old, ice_fraction_floor=0.25), read(old, run(ruc_qvg_cold_start="air")), read(old, run(fractional_seaice=0))):
        want = new if np.array_equal(same["SEAICE"], new["SEAICE"]) else old
        assert all(np.array_equal(same[name], want[name]) for name in want)


def test_an_older_ice_series_gets_the_least_fraction_as_it_is_read():
    from types import SimpleNamespace
    from gpuwm.surface_series import KIND, least_ice
    run = lambda form: SimpleNamespace(sf_surface_physics=3, fractional_seaice=1, ruc_qvg_cold_start=form)
    ice, own = np.array([[0, 0.1, 0.6, np.nan]], np.float32), {"producer": {"kind": KIND}}
    np.testing.assert_array_equal(least_ice(ice, own, run("wrf")), np.float32([[0, 0.25, 0.6, np.nan]]))
    # HRRR's line of the code, and a file of the user's own, stay as given.
    assert least_ice(ice, own, run("air")) is ice and least_ice(ice, {}, run("wrf")) is ice


def test_a_start_with_the_fractions_as_analysed_goes_on_and_one_with_wrfs_serves_no_other():
    from dataclasses import replace
    from datetime import datetime
    from gpuwm.config import RunConfig
    from gpuwm.experiment import experiment_from_run_config
    from gpuwm.ingest.prepared_cache import (compare_prepared_domain_config, effective_prepared_domain_config,
                                             prepared_domain_config_identity)
    run = replace(RunConfig(nx=28, ny=28, nz=12, dx=3000., dy=3000., ztop=16000., dt=3., run_seconds=30.),
                  sf_surface_physics=3, num_soil_layers=9)
    said = lambda **kw: prepared_domain_config_identity(
        experiment_from_run_config(replace(run, **kw), datetime(2024, 2, 3)).root)
    wrf, air = said(fractional_seaice=1), said(fractional_seaice=1, ruc_qvg_cold_start="air")
    assert compare_prepared_domain_config(air, wrf) == (["ice_fraction_floor"], [])
    assert compare_prepared_domain_config(wrf, air) == ([], ["ice_fraction_floor"])
    from gpuwm.prepared_single_domain_forecast import _resolve_cache_identity_compatibility
    taken, how = _resolve_cache_identity_compatibility(
        source="gfs", observed={"domain_config": air}, expected={"domain_config": wrf}, not_in_use={})
    assert taken == {"domain_config": air}
    assert [row["field"] for row in how["compatibility_overrides"]] [-1:] == ["domain_config.ice_fraction_floor"]
    assert effective_prepared_domain_config(air) != effective_prepared_domain_config(wrf)
    # Without fractional ice the setting leaves the start alone, and one tree serves both.
    assert compare_prepared_domain_config(said(ruc_qvg_cold_start="air"), said())[1] == []
    assert "ice_fraction_floor" not in said()
