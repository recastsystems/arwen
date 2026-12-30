"""LANDMASK and LU_INDEX of cells that start under sea or lake ice: 1 and ISICE, as WRF writes them, and read back as water.

Breakage this prevents: our files said 0 and 17 there beside IVGTYP 15 and XLAND 1.  And with WRF's words in them, a child,
a station's admission or a map of the land would take the frozen sea for land.
"""
import os
import sys
from datetime import datetime, timedelta
from types import SimpleNamespace

import netCDF4
import numpy as np
import pytest

from conftest import requires_netcdf_bridge
from gpuwm.ingest.ice_snow import ground_under_ice, with_start_ice
from test_offline_child_ice_thickness import _derived, _own_geography, _parent

CODES = {"ISICE": 15, "ISWATER": 17, "ISLAKE": 21}
#: land, glacier, sea, frozen sea, sea that was frozen and is open now, lake, frozen lake, a cell the map calls both, sea
#: that starts as ice for its temperature alone, with no ice fraction
MAP_LAND = np.array([[1, 1, 0, 0, 0, 0, 0, 0, 0]], np.float32)
MAP_KIND = np.array([[7, 15, 17, 17, 17, 21, 21, 17, 17]], np.float32)
RUNS_LAND = np.array([[1, 1, 0, 1, 1, 0, 1, 1, 1]], np.float32)
RUNS_KIND = np.array([[7, 15, 17, 15, 17, 17, 15, 5, 15]], np.int32)
WRF_LAND = np.array([[1, 1, 0, 1, 1, 0, 1, 0, 1]], np.float32)
WRF_KIND = np.array([[7, 15, 17, 15, 15, 21, 15, 17, 15]], np.float32)
BESIDE = {"SEAICE": np.array([[0, 0, 0, 0.6, 0, 0, 1, 0, 0]], np.float32),
          "XLAND": np.array([[1, 1, 2, 1, 2, 2, 1, 2, 1]], np.float32),
          "LAKEMASK": np.array([[0, 0, 0, 0, 0, 1, 1, 0, 0]], np.float32),
          "TMN": np.array([[284, 262, 0, 271.4, 271.4, 0, 271.4, 0, 271.4]], np.float32)}


def _words(land=MAP_LAND, kind=MAP_KIND):
    return {"HGT": land, "LANDMASK": land, "LU_INDEX": kind}


def _state(land=RUNS_LAND, kind=RUNS_KIND):
    return SimpleNamespace(physics=SimpleNamespace(fields={"landmask": land, "ivgtyp": kind}))


def _in_a_store(ranked):
    store = {"fields/landmask": RUNS_LAND, "fields/ivgtyp": RUNS_KIND}
    run = SimpleNamespace(ranked=ranked, raw_store=store) if ranked else SimpleNamespace(store=store)
    # The state beside a store is a tile's template: its own fields must not be asked.
    return SimpleNamespace(physics=SimpleNamespace(fields={"landmask": RUNS_LAND * 0, "ivgtyp": RUNS_KIND * 0}),
                           _streamed_domain=SimpleNamespace(tiled_run=run))


@pytest.mark.parametrize("state", (_state(), _in_a_store(False), _in_a_store(True)), ids=("whole", "tiles", "cards"))
def test_a_domain_writes_its_start_s_ice_as_wrf_does(state):
    words = _words()
    out = with_start_ice(words, state)
    np.testing.assert_array_equal(out["LANDMASK"], WRF_LAND)
    np.testing.assert_array_equal(out["LU_INDEX"], WRF_KIND)
    assert out["LANDMASK"].dtype == out["LU_INDEX"].dtype == np.float32 and out["HGT"] is words["HGT"]
    np.testing.assert_array_equal(words["LANDMASK"], MAP_LAND)              # what the engine reads is not touched


def test_the_first_frame_of_a_prepared_store_asks_the_store():
    case = SimpleNamespace(static_fields={}, streamed_store=SimpleNamespace(
        store={"fields/landmask": RUNS_LAND, "fields/ivgtyp": RUNS_KIND}))
    template = SimpleNamespace(physics=SimpleNamespace(fields={"landmask": RUNS_LAND[:, :3], "ivgtyp": RUNS_KIND[:, :3]}))
    np.testing.assert_array_equal(with_start_ice(_words(), template, case)["LU_INDEX"], WRF_KIND)


def test_the_ice_category_is_the_table_s_own():
    usgs = SimpleNamespace(geog_selection=SimpleNamespace(
        landuse_global_attrs=lambda: {"ISICE": 24, "ISWATER": 16, "ISLAKE": -1}))
    out = with_start_ice(_words(np.zeros((1, 2), np.float32), np.full((1, 2), 16, np.float32)),
                         _state(np.array([[1, 0]], np.float32), np.array([[24, 16]])), usgs)
    assert out["LU_INDEX"].tolist() == [[24, 16]] and out["LANDMASK"].tolist() == [[1, 0]]


@pytest.mark.parametrize("state", (None, SimpleNamespace(physics=None), _state(MAP_LAND, MAP_KIND.astype(int))))
def test_without_ice_on_water_the_words_are_the_map_s(state):
    words = _words()
    assert with_start_ice(words, state) is words


def test_the_ground_under_the_ice_is_the_map_again():
    land, kind = ground_under_ice({"LANDMASK": WRF_LAND, "LU_INDEX": WRF_KIND, **BESIDE}, CODES)
    np.testing.assert_array_equal(land, MAP_LAND)
    np.testing.assert_array_equal(kind, MAP_KIND)
    # Files up to 3.1.3 have the map's words already, and nothing changes in them.
    old = ground_under_ice({"LANDMASK": MAP_LAND, "LU_INDEX": MAP_KIND, **BESIDE}, CODES)
    np.testing.assert_array_equal(old[0], MAP_LAND)
    np.testing.assert_array_equal(old[1], MAP_KIND)
    # With nothing that tells ice from a glacier the file's words stand.
    assert ground_under_ice({"LANDMASK": WRF_LAND, "LU_INDEX": WRF_KIND}, CODES)[0] is WRF_LAND
    assert ground_under_ice({"LU_INDEX": WRF_KIND, **BESIDE}, CODES)[0] is None


def _as_wrf(path):
    """The file with its ice as WRF writes it, and as this version does."""
    with netCDF4.Dataset(path, "a") as dataset:
        ice = np.asarray(dataset["SEAICE"][:]) > 0
        assert ice.any()
        kind = np.asarray(dataset["LU_INDEX"][:])
        dataset.createVariable("LAKEMASK", "f4", ("Time", "south_north", "west_east"))[:] = kind == 21
        dataset["LANDMASK"][:] = np.where(ice, 1, dataset["LANDMASK"][:])
        dataset["LU_INDEX"][:] = np.where(ice, 15, kind)
    return path


@requires_netcdf_bridge
@pytest.mark.parametrize("surface", (_derived, _own_geography))
def test_a_child_is_the_same_from_either_file(tmp_path, surface):
    fields = []
    for name in ("map", "wrf"):
        (tmp_path / name).mkdir()
        path = _parent(tmp_path / name / "wrfout_d01_2025-12-22_12_00_00")
        with netCDF4.Dataset(path, "a") as dataset:
            dataset["LU_INDEX"][:, :9] = 21                     # the southern half of the ice lies on a lake
            dataset["LU_INDEX"][:, :, 12:], dataset["LANDMASK"][:, :, 12:] = 7, 1
        fields.append(surface(path if name == "map" else _as_wrf(path)).fields)
    assert set(fields[0]) == set(fields[1])
    for name in fields[0]:
        np.testing.assert_array_equal(fields[0][name], fields[1][name], err_msg=name)


@requires_netcdf_bridge
def test_a_child_started_from_its_own_file_has_the_ground_under_the_ice(tmp_path):
    from gpuwm.offline_child import read_child_surface_state
    path = _as_wrf(_parent(tmp_path / "wrfout_d01_2025-12-22_12_00_00"))
    fields = read_child_surface_state(path, child_nx=20, child_ny=18, num_soil_layers=4).fields
    assert (np.asarray(fields["LANDMASK"]) == 0).all() and (np.asarray(fields["LU_INDEX"]) == 17).all()
    assert (np.asarray(fields["SEAICE"]) > 0).any()


@requires_netcdf_bridge
def test_the_sea_a_child_reads_has_the_ice_in_it(tmp_path):
    from gpuwm.offline_child_keeps import _frame_planes
    path = _as_wrf(_parent(tmp_path / "wrfout_d01_2025-12-22_12_00_00"))
    planes, _ = _frame_planes(path, ("SEAICE", "LANDMASK", "LU_INDEX"))
    assert (planes["LANDMASK"] == 0).all() and (planes["LU_INDEX"] == 17).all()


@requires_netcdf_bridge
def test_a_station_beside_the_frozen_sea_is_matched_to_land(tmp_path):
    from gpuwm.verify.ensemble.members import WrfoutMember
    from gpuwm.verify.obs.model_source import WrfHistorySource
    path = _as_wrf(_parent(tmp_path / "wrfout_d01_2025-12-22_12:00:00"))
    member = object.__new__(WrfoutMember)
    member.files = {datetime(2025, 12, 22, 12): str(path)}
    assert (member.grid()[2] == 0).all()
    source = object.__new__(WrfHistorySource)
    source.valid_times, source.frame_path = (lambda: ["now"]), (lambda when: path)
    assert not source.land_mask().any()


def test_the_writer_asks_at_the_first_frame_and_after_a_move():
    from gpuwm.io.wrfout import PerDomainWrfoutWriters
    writers = object.__new__(PerDomainWrfoutWriters)
    node = SimpleNamespace(cfg=SimpleNamespace(grid_id=2), state=SimpleNamespace(physics=None))
    writers.model = SimpleNamespace(_prepared_by_grid_id={2: SimpleNamespace(static_fields={}, geog_selection=None)})
    writers._metadata_by_grid_id = {2: _words()}
    np.testing.assert_array_equal(writers._fixed_words(node)["LU_INDEX"], MAP_KIND)     # a nest that has not begun
    node.state = _state()
    first = writers._fixed_words(node)
    np.testing.assert_array_equal(first["LU_INDEX"], WRF_KIND)
    assert writers._fixed_words(node) is first and writers._metadata_by_grid_id[2] is first
    writers._metadata_by_grid_id[2] = _words(MAP_LAND[:, ::-1], MAP_KIND[:, ::-1])      # refresh_domain after a move
    node.state = _state(RUNS_LAND[:, ::-1], RUNS_KIND[:, ::-1])
    np.testing.assert_array_equal(writers._fixed_words(node)["LU_INDEX"], WRF_KIND[:, ::-1])


@pytest.mark.parametrize("fields", ({}, {"landmask": RUNS_LAND[:, :3], "ivgtyp": RUNS_KIND[:, :3]}), ids=("none yet", "a tile's"))
def test_a_frame_nobody_could_answer_for_is_not_kept_for_the_run(fields):
    from gpuwm.io.wrfout import PerDomainWrfoutWriters
    writers = object.__new__(PerDomainWrfoutWriters)
    node = SimpleNamespace(cfg=SimpleNamespace(grid_id=2), state=SimpleNamespace(physics=SimpleNamespace(fields=fields)))
    writers.model = SimpleNamespace(_prepared_by_grid_id={2: SimpleNamespace(static_fields={}, geog_selection=None)})
    writers._metadata_by_grid_id = {2: _words()}
    np.testing.assert_array_equal(writers._fixed_words(node)["LU_INDEX"], MAP_KIND)
    node.state = _state()
    np.testing.assert_array_equal(writers._fixed_words(node)["LU_INDEX"], WRF_KIND)
    np.testing.assert_array_equal(writers._fixed_words(node)["LANDMASK"], WRF_LAND)


@pytest.mark.parametrize("ranked", (False, True), ids=("tiles", "cards"))
def test_a_child_s_file_written_behind_the_solver_says_the_same(ranked, monkeypatch):
    """Between two checkpoints a child in tiles hands its frame to a thread that has no state: 0 and 21 under the ice there."""
    from gpuwm import offline_child_run as run
    from gpuwm.io import child_history
    monkeypatch.setitem(sys.modules, "cupy", SimpleNamespace(asnumpy=np.asarray))
    files = []
    monkeypatch.setattr(child_history, "HistoryFile", lambda *args, **kwargs: files.append)
    cfg = SimpleNamespace(dt=20.0, nx=9, ny=1, nz=3, dx=4000.0, dy=4000.0, grid_id=2, hybrid_opt=2, etac=0.2,
                          sf_surface_physics=2, num_soil_layers=4)
    here = np.arange(9, dtype=np.float32)[None]
    initial = SimpleNamespace(valid_time=datetime(2024, 2, 3), fields={"XLAT": here * 0 + 46, "XLONG": here - 58})
    where = (cfg, initial, datetime(2024, 2, 3, 0, 15), {},
             SimpleNamespace(i_parent_start=61, j_parent_start=55, parent_grid_ratio=3))
    options = {"statics": {}, "surface": SimpleNamespace(
        fields={"LANDMASK": MAP_LAND, "LU_INDEX": MAP_KIND},
        identity={**CODES, "MMINLU": "MODIFIED_IGBP_MODIS_NOAH", "ISOILWATER": 14})}
    frozen = lambda: {"TSK": here}                                          # noqa: E731
    frozen.produced = ("TSK",)
    state = _in_a_store(ranked)
    run._write_frame("beside a checkpoint", state, *where, store_frame={"TSK": here}, **options)
    publish = run._publish_later("between two", state, *where, frozen=frozen, **options)
    del state._streamed_domain                                              # the solver goes on, or has ended
    publish()
    for frame in files:
        np.testing.assert_array_equal(frame["LANDMASK"], WRF_LAND)
        np.testing.assert_array_equal(frame["LU_INDEX"], WRF_KIND)
    assert len(files) == 2 and files[0].keys() == files[1].keys()


def test_no_frame_of_a_child_is_written_without_a_state_but_the_one_that_has_asked_it():
    import ast
    from pathlib import Path

    from gpuwm import offline_child_run as run
    tree = ast.parse(Path(run.__file__).read_text(encoding="utf-8"))
    without = [(function.name, {word.arg for word in call.keywords}) for function in tree.body
               if isinstance(function, ast.FunctionDef) for call in ast.walk(function)
               if isinstance(call, ast.Call) and getattr(call.func, "id", None) == "_write_frame"
               and isinstance(call.args[1], ast.Constant) and call.args[1].value is None]
    assert [name for name, _ in without] == ["_publish_later"] and "land" in without[0][1]


@pytest.mark.parametrize("made", ["with the run", "by a move", "by a birth"])
def test_a_carried_on_run_says_what_a_domain_started_as(made):
    """A two-way nest over the frozen lake leaves forest in its parent, also one that is born after the checkpoint.

    Its ice is told from the start, and the forest as the forest it is now."""
    from gpuwm.ingest.ice_snow import keep_start_ground
    from gpuwm.io.wrfout import PerDomainWrfoutWriters
    inner = [] if made == "with the run" else [SimpleNamespace(cfg=SimpleNamespace(grid_id=2), coupler=None)]
    domain = SimpleNamespace(cfg=SimpleNamespace(grid_id=1), state=_state(RUNS_LAND.copy(), RUNS_KIND.copy()), children=inner,
                             coupler=SimpleNamespace(relocation_count=int(made == "by a move")))
    if made == "by a birth":
        domain._born_at_ticks = 600
    keep_start_ground([domain])
    domain.state.physics.fields["ivgtyp"][0, 6] = 5                 # the checkpoint or the nest, in place
    writers = object.__new__(PerDomainWrfoutWriters)
    writers._metadata_by_grid_id = {1: _words()}
    kinds = writers._fixed_words(domain)["LU_INDEX"]
    # One built for the carry-on knows its map only: there the cell the map calls both is another one too.
    np.testing.assert_array_equal(kinds, [[*WRF_KIND[0, :6], 5, 17 if made == "with the run" else 5, 15]])
    # Built anew, it says what it runs with.
    domain.state = _state(RUNS_LAND, np.where(np.arange(9) == 3, 5, RUNS_KIND))
    writers._metadata_by_grid_id[1] = _words()
    assert writers._fixed_words(domain)["LU_INDEX"][0, 3] == 17


#: One row of a parent of a two-way nest: forest, forest, open sea, frozen sea, lake, frozen lake, glacier, a cell its map
#: calls water that runs as crops, forest.
OWN = {"landmask": [1, 1, 0, 1, 0, 1, 1, 1, 1], "ivgtyp": [5, 5, 17, 15, 17, 15, 15, 12, 5],
       "lakemask": [0, 0, 0, 0, 1, 1, 0, 0, 0], "xland": [1, 1, 2, 1, 2, 1, 1, 1, 1]}
OWN_MAP = _words(np.array([[1, 1, 0, 0, 0, 0, 1, 0, 1]], np.float32),
                 np.array([[5, 5, 17, 17, 21, 21, 15, 17, 5]], np.float32))
#: What the nest has there: a lake, crops, a frozen lake, forest, open sea, forest.  The rest is not under it.
NESTS = {"landmask": [0, 1, 1, 1, 0, 1], "ivgtyp": [17, 12, 15, 5, 17, 5], "lakemask": [1, 0, 1, 0, 0, 0],
         "xland": [2, 1, 1, 1, 2, 1]}


def _parent_of_a_nest(where):
    fields = {name: np.array([row], np.int32 if name == "ivgtyp" else np.float32) for name, row in OWN.items()}
    state = SimpleNamespace(physics=SimpleNamespace(fields=fields))
    if where != "whole":
        store = {f"fields/{name}": value for name, value in fields.items()}
        run = SimpleNamespace(store=store)
        if where == "cards":            # its store holds what was last gathered from the cards
            old = {name: value.copy() for name, value in store.items()}
            run = SimpleNamespace(ranked=True, raw_store=old, read_members=lambda names: old.update(
                {name: store[name].copy() for name in names}))
        state = SimpleNamespace(physics=SimpleNamespace(fields={name: value * 0 for name, value in fields.items()}),
                                _streamed_domain=SimpleNamespace(tiled_run=run))
    nest = SimpleNamespace(cfg=SimpleNamespace(grid_id=2), coupler=SimpleNamespace(_ground_fed=None), children=[])
    return SimpleNamespace(cfg=SimpleNamespace(grid_id=1), state=state, children=[nest], coupler=None), fields


def _feed(node, fields, first=0, times=[0]):
    from gpuwm.ingest.ice_snow import keep_start_ground
    keep_start_ground((node,))
    for name, row in NESTS.items():
        fields[name][0, first:first + len(row)] = row
    times[0] += 1
    node.children[0].coupler._ground_fed = (("placement", times[0]), ())


def _writers():
    from gpuwm.io.wrfout import PerDomainWrfoutWriters
    writers = object.__new__(PerDomainWrfoutWriters)
    writers._metadata_by_grid_id = {1: dict(OWN_MAP)}
    return writers


def _say_the_same(words, fields, cells):
    """LANDMASK, LU_INDEX, IVGTYP, XLAND and LAKEMASK of a file name one kind of ground in every one of ``cells``."""
    land, kind = words["LANDMASK"][0], words["LU_INDEX"][0]
    for cell in cells:
        runs, lake = fields["ivgtyp"][0, cell], fields["lakemask"][0, cell]
        assert land[cell] == fields["landmask"][0, cell] == 2 - fields["xland"][0, cell]
        assert kind[cell] == (21 if lake and not land[cell] else runs)
    assert land.dtype == kind.dtype == np.float32


@pytest.mark.parametrize("where", ("whole", "tiles", "cards"))
def test_the_five_ground_fields_agree_after_a_nest_fed_back(where):
    """THE BREAKAGE: a lake of the nest had XLAND 2, IVGTYP 17 and LAKEMASK 1 in its parent's file, LANDMASK 1, LU_INDEX 5."""
    node, fields = _parent_of_a_nest(where)
    writers = _writers()
    before = writers._fixed_words(node)
    np.testing.assert_array_equal(before["LANDMASK"], [[1, 1, 0, 1, 0, 1, 1, 0, 1]])        # its own ice, as WRF has it
    np.testing.assert_array_equal(before["LU_INDEX"], [[5, 5, 17, 15, 21, 15, 15, 17, 5]])
    assert writers._fixed_words(node) is before
    _feed(node, fields)
    words = writers._fixed_words(node)
    np.testing.assert_array_equal(words["LANDMASK"], [[0, 1, 1, 1, 0, 1, 1, 0, 1]])
    np.testing.assert_array_equal(words["LU_INDEX"], [[21, 12, 15, 5, 17, 5, 15, 17, 5]])
    _say_the_same(words, fields, range(6))
    assert writers._fixed_words(node) is words and words["HGT"] is before["HGT"]          # nothing is asked again
    # The nest moves on: what it leaves behind stays with the parent, and so it does in the file.
    _feed(node, fields, first=3)
    moved = writers._fixed_words(node)
    assert moved is not words
    _say_the_same(moved, fields, range(9))
    # The run carried on from here writes the same words from its first frame, also where the nest has ended since.
    again, laid = _parent_of_a_nest(where)
    from gpuwm.ingest.ice_snow import keep_start_ground
    keep_start_ground((again,))
    again.children = []
    for name, value in fields.items():
        laid[name][...] = value
    carried = _writers()._fixed_words(again)
    for name in ("LANDMASK", "LU_INDEX"):
        np.testing.assert_array_equal(carried[name], moved[name])


def test_ice_that_comes_and_goes_on_a_parents_water_leaves_its_words_alone():
    node, fields = _parent_of_a_nest("whole")
    writers = _writers()
    _feed(node, fields)
    words = writers._fixed_words(node)
    fields["ivgtyp"][0, [2, 4, 5, 6]] = 17, 15, 5, 15                                       # melted, frozen
    node.children[0].coupler._ground_fed = (("another feedback",), ())
    again = writers._fixed_words(node)
    np.testing.assert_array_equal(again["LANDMASK"], words["LANDMASK"])
    np.testing.assert_array_equal(again["LU_INDEX"], words["LU_INDEX"])


@pytest.mark.parametrize("carried_on", (False, True))
def test_a_moved_nest_tells_the_ground_of_a_nest_inside_it_the_same_after_a_stop(carried_on):
    """It is built anew for the carry-on, and the checkpoint has the inner nest's ground: its own map says what was there."""
    from gpuwm.ingest.ice_snow import keep_start_ground
    node, fields = _parent_of_a_nest("whole")
    node.coupler = SimpleNamespace(relocation_count=2)
    if carried_on:
        keep_start_ground((node,))
    _feed(node, fields)
    words = _writers()._fixed_words(node)
    _say_the_same(words, fields, range(9))
    np.testing.assert_array_equal(words["LANDMASK"], [[0, 1, 1, 1, 0, 1, 1, 1, 1]])


def _program(folder, name, holds):
    """A stand-in that answers ``--abi`` as the real program does and holds the words ``holds``."""
    from gpuwm import bridges
    marker = bridges.BRIDGE_ABI_MARKERS[name].decode()
    path = folder / name
    path.write_text(f"#!{sys.executable}\nimport sys\nprint({marker!r})\nsys.exit(0 if '--abi' in sys.argv else 9)\n# {holds}\n")
    path.chmod(0o755)
    return path


@pytest.mark.parametrize("name", ["rw_mlexport", "rw_fire_indices", "rw_globe_pack", "rw_grib2export"])
def test_a_program_from_before_the_ice_words_is_refused(tmp_path, name):
    from gpuwm import bridge_assets, bridges
    old = _program(tmp_path, name, "LANDMASK")
    new = tmp_path / "new"
    new.write_bytes(old.read_bytes() + b"# ISICE")
    fits, why = bridges.bridge_abi_matches(name, old)
    assert not fits and "frozen sea" in why and "before 3.1.4" in why
    with pytest.raises(bridge_assets.BridgeAssetError, match="frozen sea"):
        bridge_assets.verify_contract_marker(name, old)
    assert bridges.bridge_abi_matches(name, new)[0]
    # The Rust crate asks for the attribute by this name; without it a new build would be refused too.
    crate = _crates() / {"rw_fire_indices": "fire-indices"}.get(name, name.replace("_", "-"))
    assert any('"ISICE"' in f.read_text(encoding="utf-8") for f in crate.rglob("*.rs"))


def _crates():
    from pathlib import Path
    crates = Path(__file__).resolve().parent.parent / "tools/rustwx/crates"
    if not crates.is_dir():
        pytest.skip("the Rust sources are not in this tree")
    return crates


@pytest.mark.skipif(os.name == "nt", reason="the stand-in is a script")
def test_the_doors_say_that_the_program_is_too_old(tmp_path, monkeypatch):
    from gpuwm import fire_danger_state, grib2_export, ml_export
    for door, name in ((ml_export, "rw_mlexport"), (grib2_export, "rw_grib2export")):
        fits, why = door.BINARY.probe(_program(tmp_path, name, ""))
        assert not fits and "frozen sea" in why
        assert door.BINARY.probe(_program(tmp_path, name, "ISICE"))[0]
    monkeypatch.setenv("GPUWM_FIRE_INDICES", str(_program(tmp_path, "rw_fire_indices", "")))
    with pytest.raises(ValueError, match="frozen sea"):
        fire_danger_state.binary()
    ready = _program(tmp_path, "rw_fire_indices", "ISICE")
    assert fire_danger_state.binary() == ready
