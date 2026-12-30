"""The pressure levels around the domains alone give the words of whole levels."""
from datetime import datetime
import hashlib
from types import SimpleNamespace

import numpy as np
import pytest

from conftest import requires_wps_masked_chain_bridge
from gpuwm.config import RunConfig
from gpuwm import gfs_direct
from gpuwm.gfs_direct import (
    _HYDROMETEORS, _PRESSURE_LEVELS_HPA, _TWO_D, _decode_whole_lead, _load_bridge_snapshots,
    _pressure_window_environment)
from gpuwm.ingest.atmospheric_window import WindowedAtmosphericSnapshot
from gpuwm.ingest.boundary_real import map_direct_time
from gpuwm.ingest.grib import Era5Snapshot
from gpuwm.ingest.horiz import HorizontalSnapshot, interpolate_era5_to_lambert
from gpuwm.ingest.lateral_bc import StateBoundaryFrames
from gpuwm.static.lambert import LambertGrid

CYCLE = datetime(2026, 7, 20)
LEVELS = np.asarray(_PRESSURE_LEVELS_HPA, dtype=np.float64)
NY, NX = 61, 77
#: Rows 14 to 49 and columns 16 to 60 of the crop, whole levels otherwise.
WINDOW = (14, 50, 16, 61)
VOLUMES = ("GHT", "T", "RH", "U", "V", *_HYDROMETEORS)


def _digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _values(hour):
    rng = np.random.default_rng(31 + hour)
    p, shape = LEVELS[:, None, None] / 1000., (LEVELS.size, NY, NX)
    values = {"GHT": -7800. * np.log(p) + rng.normal(0., 9., shape),
              "T": 208. + 83. * p ** .38 + rng.normal(0., 2., shape),
              "RH": rng.uniform(2., 99., shape),
              "U": rng.uniform(-17., 29., shape), "V": rng.uniform(-17., 24., shape)}
    values.update({name: rng.uniform(0., 4.e-5, shape) for name in _HYDROMETEORS})
    values.update({name: rng.uniform(.1, .4, (NY, NX)) for name in _TWO_D})
    invariant = np.random.default_rng(7)
    values.update(PSFC=rng.uniform(98000., 99500., (NY, NX)), LANDSEA=np.ones((NY, NX)),
                  SOURCE_OROGRAPHY=invariant.uniform(0., 300., (NY, NX)), XICE=np.zeros((NY, NX)))
    for name in ("SKINTEMP", "T2", *(name for name in _TWO_D if name.startswith("GFS_ST"))):
        values[name] = rng.uniform(281., 299., (NY, NX))
    return {name: np.asarray(value, dtype="<f4") for name, value in values.items()}


def _decoded(root, dummy, window=None, row=None, hours=(0, 3)):
    """A decoder's folder, its levels cut to ``window``."""

    lines = ["hour\tvariable\tbytes\tsha256\tfilename"]
    for hour in hours:
        (root / f"f{hour:03d}").mkdir(parents=True)
        values = _values(hour)
        for name in (*VOLUMES[:5], *_HYDROMETEORS, *_TWO_D):
            value, relative = values[name], f"f{hour:03d}/{name}.f32le"
            if window is not None and name in VOLUMES:
                value = value[:, window[0]:window[1], window[2]:window[3]]
            np.ascontiguousarray(value).tofile(root / relative)
            lines.append(f"{hour}\t{name}\t{value.nbytes}\t{_digest(root / relative)}\t{relative}")
    (root / "decoded-sha256.tsv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (root / "inventory.tsv").write_text("test inventory\n", encoding="utf-8")
    source, last_lat, last_lon = _digest(dummy), 30. + .25 * (NY - 1), 250. + .25 * (NX - 1)
    gate = {
        "status": "PASS", "schema": "gpuwm-gfs-grib2-bridge-v1", "cycle": "2026-07-20 00:00:00",
        "forecast_hours": ",".join(map(str, hours)), "pressure_levels_pa": ",".join(str(int(level * 100)) for level in LEVELS),
        "nx": NX, "ny": NY, "lat1": 30., "lon1": 250., "dx": .25, "dy": .25, "lat2": last_lat,
        "lon2": last_lon, "num_data_points": NX * NY, "scan_mode": "0x40", "originating_center": 7,
        "master_table_version": 2, "local_table_version": 1,
        "forecast_generating_process_ids": ",".join(f"{hour}:{96 if hour else 81}" for hour in hours),
        "land_mask_parameter": 0,
        "invariant_fields": "SOURCE_OROGRAPHY,LANDSEA",
        "invariant_fingerprint_fnv1a64": "SOURCE_OROGRAPHY:abc,LANDSEA:def",
        "hydrometeors": ",".join(_HYDROMETEORS), "snow_convention": "raw",
        "source_sha256": ",".join(f"{hour}:{source}" for hour in hours), "inventory_sha256": _digest(root / "inventory.tsv"),
        "decoded_manifest_sha256": _digest(root / "decoded-sha256.tsv")}
    if row is None and window is not None:
        row = ",".join(map(str, window))
    if row is not None:
        gate["pressure_window"] = row
    (root / "gate.tsv").write_text(
        "".join(f"{name}\t{value}\n" for name, value in gate.items()), encoding="utf-8")
    return root


@pytest.fixture
def folders(tmp_path):
    dummy = tmp_path / "dummy.grib2"
    dummy.write_bytes(b"GRIB")
    records = ((0, dummy), (3, dummy))

    def load(root, **options):
        return _load_bridge_snapshots(root, CYCLE, records, expected_levels_hpa=LEVELS, **options)

    whole = load(_decoded(tmp_path / "whole", dummy))
    asked = []

    def whole_lead(hour):
        asked.append(hour)
        return whole[(0, 3).index(hour)]

    small = load(_decoded(tmp_path / "small", dummy, WINDOW), whole_lead=whole_lead)
    return whole, small, asked, lambda row: load(
        _decoded(tmp_path / "other", dummy, WINDOW, row), whole_lead=whole_lead)


def _grid(lat=37., lon=-100.5):
    return LambertGrid(lat, lon, 30., 60., -97., 9000., 9000., 41, 45)


def _same(left, right):
    assert left.fields.keys() == right.fields.keys()
    for name, value in left.fields.items():
        assert value.dtype == right.fields[name].dtype and value.shape == right.fields[name].shape, name
        assert value.tobytes() == right.fields[name].tobytes(), name


def test_only_the_levels_are_cut_and_a_whole_lead_is_one_call_away(folders):
    whole, small, asked, _ = folders
    assert type(whole[1]) is Era5Snapshot and type(small[1]) is WindowedAtmosphericSnapshot
    for name, value in whole[1].fields.items():
        held = small[1].fields[name]
        expected = value[:, WINDOW[0]:WINDOW[1], WINDOW[2]:WINDOW[3]] if name in VOLUMES else value
        assert held.shape == expected.shape and held.tobytes() == expected.tobytes(), name
    assert not asked
    _same(small[1].full_snapshot(), whole[1])
    assert asked == [3]


@requires_wps_masked_chain_bridge
def test_a_domain_inside_the_window_gets_the_same_words(folders):
    whole, small, asked, _ = folders
    for index in (0, 1):
        _same(*(interpolate_era5_to_lambert(
            source[index], _grid(), backend="cpu", relative_humidity_convention="gfs_mixed")
            for source in (whole, small)))
    assert not asked


@requires_wps_masked_chain_bridge
def test_a_domain_past_the_window_reads_the_whole_lead(folders):
    whole, small, asked, _ = folders
    _same(*(interpolate_era5_to_lambert(
        source[1], _grid(42., -96.), backend="cpu", relative_humidity_convention="gfs_mixed")
        for source in (whole, small)))
    assert asked == [3]


@requires_wps_masked_chain_bridge
def test_a_later_time_still_maps_its_edges_alone(folders):
    whole, small, asked, _ = folders
    cfg = RunConfig(nx=40, ny=44, nz=12, dx=9000., dy=9000., ztop=18000., dt=12., run_seconds=3600.,
                    moist=True, specified=True, mp_physics=8, mp28_aerosol_source="synthetic")
    edges = [map_direct_time(
        interpolate_era5_to_lambert, source[1], _grid(), cfg=cfg, forcing=StateBoundaryFrames(),
        boundary_species=("qc", "qr", "qi", "qs", "qg"), compact=True, backend="cpu",
        relative_humidity_convention="gfs_mixed") for source in (whole, small)]
    assert all(isinstance(value, HorizontalSnapshot) for value in edges)
    assert edges[1].fields["TT"].shape != (LEVELS.size, 44, 40)
    _same(*edges)
    assert not asked


def test_the_whole_lead_is_decoded_once_and_without_the_box(folders, tmp_path, monkeypatch):
    whole, asked, dummy = folders[0], [], tmp_path / "dummy.grib2"

    def bridge(command, *, env, **_):
        asked.append(command)
        assert env == {"GPUWM_GFS_SNOW_CONVENTION": "raw"}
        assert open(command[2], encoding="utf-8").read() == f"3\t{dummy}\t96\n"
        _decoded(tmp_path / "whole-f003", dummy, hours=(3,))
        return SimpleNamespace(returncode=0, stderr="")

    monkeypatch.setattr(gfs_direct.subprocess, "run", bridge)
    for _ in range(2):
        _same(_decode_whole_lead(
            bridge="bridge", decoded=tmp_path / "small", cycle_time=CYCLE,
            hour=3, path=dummy, sha256=_digest(dummy),
            environment={"GPUWM_GFS_SNOW_CONVENTION": "raw", **_pressure_window_environment(
                [np.array([30.])], [np.array([-100.])])}), whole[1])
    assert len(asked) == 1 and asked[0][0] == "bridge" and asked[0][-1] == "--lead-batch"


@pytest.mark.parametrize("row", ["", "1,2,3", "14,50,16,x", "50,14,16,61", "14,62,16,61"])
def test_a_malformed_window_is_refused(folders, row):
    with pytest.raises(ValueError, match="malformed pressure window"):
        folders[3](row)


def test_a_reader_that_asked_for_whole_levels_refuses_a_window(folders, tmp_path):
    dummy = tmp_path / "dummy.grib2"
    with pytest.raises(ValueError, match="did not ask for"):
        _load_bridge_snapshots(tmp_path / "small", CYCLE, ((0, dummy), (3, dummy)),
                               expected_levels_hpa=LEVELS)


def test_the_box_holds_every_point_and_crosses_the_dateline():
    def box(latitudes, longitudes):
        environment = _pressure_window_environment(
            [np.array(latitudes)], [np.array(longitudes)])
        return [float(value) for text in environment.values() for value in text.split(",")]

    assert box([30., 41.], [-101., -88.]) == pytest.approx([30., 41., -101., -88.])
    assert box([30., 41.], [179., -178.]) == pytest.approx([30., 41., 179., 182.])
    assert box([-5., 5.], [359., 1.]) == pytest.approx([-5., 5., 359., 361.])
    # Round a pole the points fill every longitude, and no box is named.
    assert not _pressure_window_environment(
        [np.full(8, 88.)], [np.arange(8) * 45. - 180.])
    assert not box([85., 89.5], [10., 12.])
