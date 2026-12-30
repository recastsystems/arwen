"""A downscaled child of every microphysics scheme: what its parent's files hold, and what the child makes itself."""
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from gpuwm import offline_child as oc
from gpuwm import offline_child_bins as bins
from gpuwm.core.fast_sbm_bulk_start import mass_grid_kg
from gpuwm.core.nest_fields import nest_field_kinds

LIFTED = (5, 11, 27, 29, 30, 40, 52, 95, 96)


@pytest.mark.parametrize("mp", LIFTED)
def test_the_scheme_is_a_parent_of_its_own_child(mp):
    assert mp in oc.OFFLINE_CHILD_MP_PHYSICS


@pytest.mark.parametrize("mp", sorted(set(oc.OFFLINE_CHILD_MP_PHYSICS) - {0}))
def test_every_transported_species_is_read_from_the_files_or_made(mp):
    online = {name for name in nest_field_kinds(SimpleNamespace(moist=True, mp_physics=mp))
              if name not in ("u", "v", "w", "t", "ph", "mu")}
    read = set(oc._transported_source_fields(mp))
    assert read | set(bins.made_species(mp)) == online
    assert read <= set(oc._scheme_wrf_to_state(mp).values())


@pytest.mark.parametrize("mp,ice", [(5, "qi"), (95, "qs")])
def test_the_rime_factor_travels_as_a_mass(mp, ice):
    rng = np.random.default_rng(1)
    held = rng.random((3, 4, 5)) > 0.4
    mass = np.where(held, rng.random(held.shape) * 1e-3, 0).astype(np.float32)
    factor = (1 + 4 * rng.random(held.shape)).astype(np.float32)
    rimed = oc._rimed_mass({"F_RIMEF_PHY": factor}, {ice: mass}, mp)["F_RIMEF_PHY"]
    back = oc._rime_factor(rimed, mass, factor.max())
    np.testing.assert_allclose(back, np.where(held, factor, 1), rtol=5e-7)
    # Half a cell of heavy graupel beside clear air keeps its riming; the bare factor would lose half of it.
    half = oc._rime_factor(np.float32([0.5 * 5 * 1e-3]), np.float32([0.5 * 1e-3]), 5.0)
    np.testing.assert_allclose(half, 5.0, rtol=5e-7)


def test_a_parent_of_another_scheme_has_no_rime_factor():
    assert oc._rimed_mass({"F_RIMEF_PHY": np.ones(3)}, {"qi": np.ones(3)}, 8) == {}


def _parent_water(cells=3000):
    rng = np.random.default_rng(7)
    span = {"qc": (-7, -3), "qr": (-7, -2), "qi": (-8, -3), "qs": (-7, -2.3), "qg": (-7, -2),
            "nc": (6, 9), "nr": (1, 5), "ni": (2, 6), "ns": (1, 5), "ng": (0, 4)}
    fields = {name: (10 ** rng.uniform(*ends, cells)).astype(np.float32) for name, ends in span.items()}
    fields["qr"][::7] = 0
    fields["ng"][:400] = 0
    return fields


def test_the_bins_hold_the_parents_masses_and_numbers():
    fields = _parent_water()
    made = bins.water_bins(np, fields, lambda at: (np.ones(at.size), 1.0), lambda at: at % 2 == 0)
    grid = mass_grid_kg()
    for mass, number, first, end, _sigma, _usual in bins.CATEGORIES:
        q, n = np.zeros(len(fields[mass])), np.zeros(len(fields[mass]))
        for plane in range(first, end):
            at, values = made[plane]
            q[at] += values
            n[at] += values / grid[plane % 33]
        np.testing.assert_allclose(q, fields[mass], rtol=1e-6)
        assert not n[fields[mass] == 0].any()
        with np.errstate(divide="ignore", invalid="ignore"):
            wanted = fields[number] / fields[mass]
        reach = ((fields[mass] > 0) & (wanted > 1 / grid[(end - 1) % 33]) & (wanted < 1 / grid[first % 33]))
        assert reach.sum() > 500
        np.testing.assert_allclose(n[reach], fields[number][reach], rtol=1e-6)
        assert n[(fields[mass] > 0) & (fields[number] == 0)].all()


def test_an_edge_mass_without_a_number_gets_one_from_the_air_over_terrain():
    """The number of such a mass needs the air's density, so the child's own base mass over its terrain."""
    nz, ny, nx, width = 3, 12, 14, 5
    dnw = np.full(nz, -1.0 / nz, np.float32)
    phb = np.broadcast_to(np.linspace(0.0, 9.0e4, nz + 1, dtype=np.float32)[:, None, None], (nz + 1, ny, nx))
    state = SimpleNamespace(
        mub=None, mub2d=np.full((ny, nx), 9.0e4, np.float32), phb=phb, dnw=dnw,
        c1h=np.ones(nz, np.float32), c2h=np.zeros(nz, np.float32),
        c1f=np.ones(nz + 1, np.float32), c2f=np.zeros(nz + 1, np.float32))
    cfg = SimpleNamespace(ny=ny, nx=nx, use_theta_m=0)
    make = bins._Edge(cfg, state, np.ones((ny, nx), np.float32), width)
    for side, shape in (("west", (nz, ny, width)), ("north", (nz, width, nx))):
        values = {name: np.zeros(shape, np.float32) for row in bins.CATEGORIES for name in row[:2]}
        values.update({name: np.zeros(shape, np.float32) for name in ("theta", "qv")},
                      mu=np.zeros((1,) + shape[1:], np.float32), nn=np.full(shape, 1.0e13, np.float32),
                      phi=np.zeros((nz + 1,) + shape[1:], np.float32))
        for mass, *_ in bins.CATEGORIES:
            values[mass][...] = 9.0e4 * 1.0e-4
        made = make._frame(side, values)
        assert np.isfinite(made).all()
        for mass, _number, first, end, *_ in bins.CATEGORIES:
            np.testing.assert_allclose(made[first:end].sum(axis=0), values[mass], rtol=1e-5)


def test_edge_intervals_get_their_bins_once_and_the_next_one_ahead():
    built = []

    class Tables(list):
        bounds = tuple((60.0 * i, 60.0 * (i + 1)) for i in range(5))

    def make(interval):
        built.append(interval)
        return interval * 10

    series = bins._Series(Tables([1, 2, 3, 4, 5]), make)
    assert len(series) == 5 and series.bounds[-1] == (240.0, 300.0)
    assert [series[0], series[0], series[1], series[2]] == [10, 10, 20, 30]
    assert series[-1] == 50
    assert series[3:5] == (40, 50)
    assert built[:3] == [1, 2, 3]
    assert len(series._kept) <= series.window_cache_size


def _written(mp):
    from gpuwm.config import RunConfig
    from gpuwm.io.history_layout import produced_history_shapes
    return produced_history_shapes(RunConfig(
        nx=12, ny=10, nz=20, dx=3000.0, dy=3000.0, ztop=16000.0, dt=15.0, run_seconds=60.0, moist=True, mp_physics=mp))


@pytest.mark.parametrize("mp", sorted(set(oc.OFFLINE_CHILD_MP_PHYSICS) - {0}))
def test_a_parent_run_writes_every_species_its_child_reads(mp):
    names = {state: name for name, state in oc._scheme_wrf_to_state(mp).items()}
    assert {names[species] for species in oc._transported_source_fields(mp)} <= set(_written(mp))


@pytest.mark.parametrize("mp", [5, 95])
def test_the_ferrier_schemes_write_the_rime_factor(mp):
    assert _written(mp)["F_RIMEF_PHY"] == (20, 10, 12)


def test_an_edge_moment_is_limited_with_the_ice_it_belongs_to():
    for number, mass in {"ni2": "qi2", "qir2": "qi2", "qib2": "qi2", "qvoli3": "qi3", "qaoli": "qi", "nr": "qr",
                         "qndrop": "qc", "qv": "qv"}.items():
        assert oc.edge_mass_of(number) == mass


#: Builds the registry as tools/build_registry.py does. A tree without the retained replay receipt takes its three rows
#: from the registry, which carries them whole.
_BUILD = """
import json, pathlib, sys
import tools.build_registry as builder
plain = pathlib.Path.read_text
def read_text(self, *args, **kwargs):
    if self.name != "misc-wrf471.json" or self.exists():
        return plain(self, *args, **kwargs)
    parts = json.loads(plain(builder.REGISTRY_PATH, encoding="utf-8"))["components"]
    rows = {key: dict(parts[part]["options"][option]["extensions"]["wrf471_qualification"]) for part, option, key in (
        ("microphysics", "etanew-mp95", "mp95"), ("microphysics", "udm-mp27", "mp27"),
        ("surface_layer", "ideal-scm", "sf89"))}
    for row in rows.values():
        row.pop("receipt")
    return json.dumps({"rows": rows})
pathlib.Path.read_text = read_text
sys.exit(builder.main(sys.argv[1:]))
"""


def test_the_generator_admits_them_and_gives_the_shipped_registry(tmp_path):
    """A build from a registry that still refuses these schemes is the shipped file, byte for byte."""
    root = Path(__file__).resolve().parents[1]
    shipped = (root / "gpuwm/physics_registry_v2.json").read_bytes()
    registry = json.loads(shipped)
    options = registry["components"]["microphysics"]["options"]
    for name in ("ferrier-aligo-mp5", "cam-mg-mp11", "udm-mp27", "rcon-mp29", "fast-sbm-mp30", "p3-mp52", "etanew-mp95",
                 "madwrf-mp96"):
        assert options[name]["consumers"]["offline_child"] == {"refusal": None, "same_scheme": True}
        earlier, = options[name].pop("compatible_previous_nest_edges")
        assert earlier["offline_child"]["same_scheme"] is False and earlier["offline_child"]["refusal"]
        options[name]["consumers"]["offline_child"] = earlier["offline_child"]
    older, built = tmp_path / "older.json", tmp_path / "out" / "physics_registry_v2.json"
    older.write_text(json.dumps(registry), encoding="utf-8")
    run = subprocess.run([sys.executable, "-c", _BUILD, "--registry", str(older), "--out", str(built), "--jobs", "2"],
                         cwd=root, env={**os.environ, "PYTHONPATH": str(root)}, capture_output=True, text=True, timeout=900)
    assert run.returncode == 0, run.stderr[-2000:]
    assert built.read_bytes() == shipped


@pytest.mark.parametrize("mp", [5, 95])
def test_the_reader_of_the_ground_under_the_child_keeps_the_riming(tmp_path, mp):
    """The limit of the child's rime factor is the whole parent's, whose largest lies far from the child here."""
    from test_parent_window import NZ, _archive, _compare
    from gpuwm.parent_window import ParentFrames

    def rimed(ds, frame):
        _whole_parent_file(mp)(ds, frame)
        ds["F_RIMEF_PHY"][0, 2, 2, 3] = 40.0

    contract, placement = _archive(tmp_path, mp=mp, packed=True, change=rimed)
    frames = _compare(contract, placement, "cpu", target=mp)
    assert "F_RIMEF_PHY" in {read["field"] for read in frames.whole_reads}
    cfg = _child(mp, placement, NZ)
    state = oc.interpolate_parent_initial_state(
        contract.frames[0].path, placement, physics_binding=contract.physics_binding, target_mp_physics=mp,
        child_cfg=cfg, backend="cpu", _frames=ParentFrames.of(contract, placement, cfg))
    factor = state.fields["F_RIMEF_PHY"]
    assert 10.0 < factor.max() <= 40.0 and factor.min() >= 1.0


def test_the_whole_parents_largest_rime_factor_is_asked_only_above_the_one_under_the_child():
    asked = []
    ice, whole = np.float32([1e-4, 1e-4, 0.0]), lambda: asked.append(1) or 9.0
    assert oc._rime_factor(np.float32([3e-4, 1e-4, 1.0]), ice, 5.0, whole).tolist() == pytest.approx([3, 1, 1]) and not asked
    assert oc._rime_factor(np.float32([7e-4, 2e-3, 1.0]), ice, 5.0, whole).tolist() == pytest.approx([7, 9, 1]) and asked


def _child(mp, placement, nz):
    from dataclasses import replace
    from test_offline_child_vertical import _cfg
    return replace(_cfg(nz), nx=placement.child_nx, ny=placement.child_ny, mp_physics=mp)


def _whole_parent_file(mp):
    """Puts every field a parent of ``mp`` writes for a child into a made history file."""
    span = {"n": (2, 6), "q": (-9, -3)}

    def change(ds, frame):
        rng = np.random.default_rng(900 + frame)
        air = ("Time", "bottom_top", "south_north", "west_east")
        shape = ds["QVAPOR"].shape
        for name, state in oc._scheme_wrf_to_state(mp).items():
            if name in ds.variables:
                continue
            low, high = span["n" if state.startswith(("n", "qn")) else "q"]
            ds.createVariable(name, "f4", air)[:] = np.where(
                rng.random(shape) < 0.6, 10.0 ** rng.uniform(low, high, shape), 0.0).astype(np.float32)
        for name, _ in oc._surface_emission_rows(mp):
            if name not in ds.variables:
                ds.createVariable(name, "f4", ("Time", "south_north", "west_east"))[:] = rng.random(
                    (1, *shape[2:])).astype(np.float32)
        if mp in oc._RIME_FACTOR:
            ds.createVariable("F_RIMEF_PHY", "f4", air)[:] = (1 + 9 * rng.random(shape)).astype(np.float32)
    return change


@pytest.mark.parametrize("mp", sorted(set(oc.OFFLINE_CHILD_MP_PHYSICS) - {0}))
def test_both_readers_of_a_parent_take_the_same_fields_of_every_scheme(tmp_path, mp):
    """The columns under the child alone and the whole parent: the same names, and every word of the child the same."""
    from test_parent_window import NZ, _archive, _compare

    contract, placement = _archive(tmp_path, mp=mp, change=_whole_parent_file(mp))
    frames = _compare(contract, placement, "cpu", target=mp)
    raw, moisture, _ = oc._initial_parent_fields(contract.frames[0].path, mp, 0)
    part = frames.take(contract.frames[0].path)
    assert part.raw.keys() == raw.keys() and part.moisture.keys() == moisture.keys()
    assert set(moisture) == set(oc._transported_source_fields(mp))
    assert ("F_RIMEF_PHY" in raw) == (mp in oc._RIME_FACTOR)
    assert {name for name, _ in oc._surface_emission_rows(mp)} <= raw.keys()


def test_a_field_the_reader_of_the_ground_cannot_serve_sends_the_frame_to_the_whole_reader(tmp_path):
    """A packed field nobody listed: its stored words are not taken for its values."""
    from test_parent_window import NZ, _archive
    from gpuwm.parent_window import ParentFrames

    def packed(ds, frame):
        _whole_parent_file(5)(ds, frame)
        ds["F_RIMEF_PHY"].scale_factor = np.float32(2.0)

    contract, placement = _archive(tmp_path, mp=5, change=packed)
    assert ParentFrames.of(contract, placement, _child(5, placement, NZ)).take(contract.frames[0].path) is None


@pytest.mark.parametrize("scheme, refused", [
    (dict(mp_physics=29), False), (dict(mp_physics=40, aercu_opt=2), True),
    (dict(mp_physics=40, aercu_opt=0), False), (dict(mp_physics=27), False), (dict(mp_physics=96), False)])
def test_a_child_whose_tiles_are_not_shown_runs_whole_or_is_refused(scheme, refused):
    from gpuwm import downscale_pricing
    from tilestream.autoplan import CannotPlan

    cfg = SimpleNamespace(**scheme)
    whole = SimpleNamespace(decision=SimpleNamespace(stream=False))
    tiles = SimpleNamespace(decision=SimpleNamespace(stream=True))
    assert downscale_pricing._whole_only(cfg, whole) is whole
    if refused:
        with pytest.raises(CannotPlan, match="runs whole on the card only"):
            downscale_pricing._whole_only(cfg, tiles)
    else:
        assert downscale_pricing._whole_only(cfg, tiles) is tiles
