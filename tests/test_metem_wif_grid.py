"""The met_em route hands initialize_real the mass-point lat/lon it holds.

prepare_metem_run computes ``grid.latlon_mass()`` and checks it against the
met_em file, then called initialize_real with no ``grid=``.  An mp=28 met_em
run on the WIF climatology (aer_init_opt = wif_input_opt = 1) whose met_em
lacks QNWFA/QNIFA builds nwfa/nifa from those coordinates, and so refused
"could not derive the model mass-point latitudes/longitudes" while holding
them.  The HRRR route's boundary strips got the same fix in e62827329.
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from test_preparation_door_order import card  # noqa: F401  (fixture)


class _Reached(Exception):
    """The door reached initialize_real; the test stops it there."""


def test_the_met_em_door_passes_its_mass_point_coordinates(card, monkeypatch,  # noqa: F811
                                                           tmp_path):
    import gpuwm.ingest.metem as metem
    import gpuwm.ingest.real as real
    from gpuwm import metem_door, metem_forecast
    from gpuwm.static.projection import grids_from_projection_config
    from test_metem_memory_advisory import _case

    run = _case(tmp_path, monkeypatch, device_low=False, host_low=False)
    exp = run.experiment
    monkeypatch.setattr(metem_forecast, "read_met_em_terrain",
                        lambda path: np.zeros((exp.root.run.ny,
                                               exp.root.run.nx)))
    monkeypatch.setattr(metem_forecast, "adapt_experiment_vertical",
                        lambda experiment, *_a, **_k: (experiment, None))
    grids = {int(domain.grid_id): grid for domain, grid in zip(
        exp.domains, grids_from_projection_config(exp))}

    def read_met_em(path):
        grid_id = next(gid for gid, files in run.paths.items()
                       if path in files)
        lat, lon = grids[grid_id].latlon_mass()
        return SimpleNamespace(
            path=path, snapshot=None, terrain=None, source_orography=None,
            statics={"XLAT_M": lat, "XLONG_M": lon})

    monkeypatch.setattr(metem, "read_met_em", read_met_em)
    monkeypatch.setattr(metem, "met_em_series_identity", lambda case: {})
    monkeypatch.setattr(metem_door, "metgrid_initialization_controls",
                        lambda case, run, cfg=None: {})
    calls = []

    def initialize_real(snapshot, cfg, coord, terrain, **kwargs):
        calls.append(kwargs)
        raise _Reached

    monkeypatch.setattr(real, "initialize_real", initialize_real)
    with pytest.raises(_Reached):
        # The CPU stand-in backend: stage 1 runs with GPUWM_NO_LOCAL_GPU.
        metem_forecast.prepare_metem_run(run, tmp_path / "prepared",
                                         preprocess_backend="cpu")
    (kwargs,) = calls
    lat, lon = grids[int(exp.domains[0].grid_id)].latlon_mass()
    np.testing.assert_array_equal(kwargs["grid"]["XLAT_M"], lat)
    np.testing.assert_array_equal(kwargs["grid"]["XLONG_M"], lon)
    # And the initializer's WIF door reads exactly those coordinates from it.
    derived = real._wif_grid_latlon_from(kwargs["grid"], None)
    np.testing.assert_array_equal(derived[0], lat)
    np.testing.assert_array_equal(derived[1], lon)


def test_a_caller_with_no_coordinates_is_still_refused_by_name():
    """The refusal stays for a configuration that truly lacks them."""
    import gpuwm.ingest.real as real

    assert real._wif_grid_latlon_from(None, None) is None
    assert real._wif_grid_latlon_from(None, SimpleNamespace()) is None
    text = open(real.__file__, encoding="utf-8").read()
    assert "the model mass-point latitudes/longitudes (pass" in text


@pytest.mark.parametrize("later_has_cloud", [True, False])
def test_the_met_em_edges_take_the_cloud_and_rain_every_file_carries(monkeypatch, card, tmp_path,  # noqa: F811
                                                                    later_has_cloud):
    """The start took the files' QC and QR and the edges water vapour alone: the analysed cloud left
    through the edges and none came in.  Files that lose them on the way keep the edges at vapour."""
    import gpuwm.ingest.metem as metem
    import gpuwm.ingest.real as real
    from gpuwm import metem_door, metem_forecast, netcdf_bridge
    from gpuwm.static.projection import grids_from_projection_config
    from test_metem_memory_advisory import _case

    run = _case(tmp_path, monkeypatch, device_low=False, host_low=False)
    exp = run.experiment
    root = int(exp.domains[0].grid_id)
    flags = {"FLAG_QC": 1, "FLAG_QR": 1, "FLAG_QI": 0}
    run.metadata[root].global_attributes.update(flags)
    for name in ("QC", "QR", "QI"):
        run.metadata[root].variables[name] = run.metadata[root].variables["TT"]

    class Later:
        def __init__(self, path):
            self.attributes = flags if later_has_cloud else {}

        __enter__ = lambda self: self
        __exit__ = lambda self, *a: None
        ncattrs = lambda self: list(self.attributes)
        getncattr = lambda self, name: self.attributes[name]

    monkeypatch.setattr(netcdf_bridge, "open_dataset", Later)
    later = tmp_path / "met_em.d01.later.nc"
    later.write_bytes(b"preserved input fixture")
    monkeypatch.setitem(run.paths, root, (run.paths[root][0], later))
    wanted = ("qc", "qr") if later_has_cloud else ()

    monkeypatch.setattr(metem_forecast, "read_met_em_terrain",
                        lambda path: np.zeros((exp.root.run.ny, exp.root.run.nx)))
    monkeypatch.setattr(metem_forecast, "adapt_experiment_vertical",
                        lambda experiment, *_a, **_k: (experiment, None))
    lat, lon = grids_from_projection_config(exp)[0].latlon_mass()
    monkeypatch.setattr(metem, "read_met_em", lambda path: SimpleNamespace(
        path=path, snapshot=None, terrain=None, source_orography=None,
        statics={"XLAT_M": lat, "XLONG_M": lon}))
    monkeypatch.setattr(metem, "met_em_series_identity", lambda case: {})
    monkeypatch.setattr(metem_door, "metgrid_initialization_controls", lambda case, run, cfg=None: {})
    calls = []

    def initialize_real(snapshot, cfg, coord, terrain, **kwargs):
        calls.append(kwargs)
        raise _Reached

    monkeypatch.setattr(real, "initialize_real", initialize_real)
    with pytest.raises(_Reached):
        metem_forecast.prepare_metem_run(run, tmp_path / "prepared", preprocess_backend="cpu")
    assert calls[0].get("boundary_species", ()) == wanted


def _in_single_precision(lat, lon):
    """Mass points as geogrid computes them: onto a Lambert cone and back, every step in 32 bits."""
    f, rad = np.float32, np.float32(np.pi / 180)
    cone, centre = np.sin(f(38) * rad), f(-97)
    out = np.tan((f(90) - f(lat)) * rad / f(2)) ** cone, (f(lon) - centre) * rad * cone
    x, y = out[0] * np.sin(out[1]), out[0] * np.cos(out[1])
    back = f(90) - f(2) * np.arctan(np.sqrt(x * x + y * y) ** (f(1) / cone)) / rad
    return back, np.arctan2(x, y) / cone / rad + centre


@pytest.mark.parametrize("shift, runs", [(0.0, True), (0.01, False)], ids=["metgrids-file", "another-place"])
def test_a_changing_sea_from_met_em_stands_on_the_runs_grid(card, monkeypatch, tmp_path, shift, runs):  # noqa: F811
    """sst_update = 1: the records carry the file's single-precision coordinates, metres from the run's own, and every
    run stopped at its start.  A file of another place is refused as before."""
    import hashlib
    import json
    import tomllib

    import gpuwm.ingest.metem as metem
    import gpuwm.ingest.real as real
    from gpuwm import metem_door, metem_forecast, surface_analysis
    from gpuwm.experiment import build_experiment
    from gpuwm.static.projection import grids_from_projection_config
    from test_metem_memory_advisory import _case

    run = _case(tmp_path, monkeypatch, device_low=False, host_low=False)
    run.toml_text = run.toml_text.replace("[shared]\n", "[shared]\nsst_update = 1\n", 1)
    exp = run.experiment = build_experiment(tomllib.loads(run.toml_text), source="changing sea")
    cfg = exp.domains[0].run
    assert cfg.sst_update == 1
    monkeypatch.setattr(metem_forecast, "read_met_em_terrain", lambda path: np.zeros((cfg.ny, cfg.nx)))
    monkeypatch.setattr(metem_forecast, "adapt_experiment_vertical", lambda experiment, *_a, **_k: (experiment, None))
    lat, lon = grids_from_projection_config(exp)[0].latlon_mass()
    there = _in_single_precision(lat, lon)
    assert 0 < np.abs(there[0] - lat).max() < 1e-3 and np.float32(lat).tobytes() != there[0].tobytes()
    there = there[0] + np.float32(shift), there[1]
    monkeypatch.setattr(metem, "read_met_em", lambda path, **_: SimpleNamespace(
        path=path, snapshot=None, terrain=None, source_orography=None, statics={"XLAT_M": there[0], "XLONG_M": there[1]}))
    monkeypatch.setattr(metem, "met_em_series_identity", lambda case: {})
    monkeypatch.setattr(metem_door, "metgrid_initialization_controls", lambda case, run, cfg=None: {})
    monkeypatch.setattr(surface_analysis, "produce_wrflowinp",
                        lambda files, stream, **_: stream.write_bytes(b"records") and {})

    def prepare_analysis(grid, inputs, output, *, interval_seconds, **_):
        output.mkdir()
        rows = {}
        for name, value in (("water", 1.0), ("lake", 0.0), ("sst", 290.0)):
            plane = np.full((cfg.ny, cfg.nx), value, "<f4").tobytes()
            (output / f"{name}.f32").write_bytes(plane)
            rows[name] = dict(filename=f"{name}.f32", sha256=hashlib.sha256(plane).hexdigest())
        (output / "manifest.json").write_text(json.dumps(dict(
            schema="gpuwm-surface-analysis-v1", time_policy="hold-latest-no-lookahead", shape=[cfg.ny, cfg.nx],
            surface_categories=dict(water=17, ice=15, lake=21), water=rows["water"], lake=rows["lake"],
            inputs=[dict(source=source, path=str(path)) for source, path in inputs],
            coordinates_sha256=hashlib.sha256(b"".join(np.asarray(v, "<f4").tobytes() for v in there)).hexdigest(),
            records=[dict(rows["sst"], target="SST", mask="ocean", interval_seconds=interval_seconds,
                          valid_time=exp.start_time.strftime("%Y-%m-%dT%H:%M:%SZ"))])))
        return output / "manifest.json"

    monkeypatch.setattr(surface_analysis, "prepare_analysis", prepare_analysis)

    def initialize_real(*_args, **_kwargs):
        raise _Reached

    monkeypatch.setattr(real, "initialize_real", initialize_real)
    asked = dict(shape=(cfg.ny, cfg.nx), start_time=exp.start_time, cfg=cfg, latitude=lat, longitude=lon,
                 start_sst=None, start_xice=None, whole=False)
    held = []
    for folder in ("first", "carried-on"):
        with pytest.raises(_Reached if runs else ValueError, match=None if runs else "met_em coordinates disagree"):
            metem_forecast.prepare_metem_run(run, tmp_path / folder, preprocess_backend="cpu")
        manifest = tmp_path / folder / "surface-d01" / "manifest.json"
        if runs:
            held.append(surface_analysis.open_series(manifest, **asked))
        else:
            with pytest.raises(ValueError, match="surface analysis coordinates differ from the model"):
                surface_analysis.open_series(manifest, **asked)
    if runs:
        assert len(held[0].records) == 1 and held[0].sha256 == held[1].sha256
