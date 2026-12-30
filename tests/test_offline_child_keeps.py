"""The sea, the station files and the level files a downscaled child takes over from its parent."""
from datetime import datetime, timedelta
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from gpuwm import offline_child_keeps as keeps
from gpuwm.config import RunConfig

START = datetime(2026, 9, 9, 0)
ALL = frozenset(("SST", "SEAICE", "LANDMASK", "LU_INDEX", "XLAT", "XLONG"))


def child(**more):
    return RunConfig(**{**dict(nx=12, ny=9, nz=20, dx=1000.0, dy=1000.0, dt=6.0, ztop=12000.0, grid_id=2,
                               run_seconds=3600.0), **more})


def contract(hours=3, variables=ALL):
    frames = tuple(SimpleNamespace(path=Path(f"frame{i}"), valid_time=START + timedelta(minutes=30 * i),
                                   variables=variables) for i in range(hours))
    return SimpleNamespace(frames=frames, start_time=START)


@pytest.mark.parametrize("arguments,frames,words", [
    (dict(following=True), None, "it moves with the storm"),
    (dict(), contract(1), "it has one history file of the parent"),
    (dict(), contract(variables=ALL - {"SST"}), "the parent's history files hold no SST"),
])
def test_a_child_that_cannot_follow_the_sea_keeps_its_start_and_says_why(arguments, frames, words):
    said = []
    kept = keeps.kept_settings(child(sst_update=1), frames, tell=lambda line, why: said.append(line), **arguments)
    assert (kept.sst_update, kept.surface_analysis) == (0, "")
    assert len(said) == 1 and words in said[0]


def test_an_ordinary_child_keeps_all_of_them_without_a_word(tmp_path):
    cfg = child(sst_update=1, tslist=str(tmp_path / "tslist"), p_lev_diags=1, press_levels=(85000.0,),
                mean_diag=1, mean_freq=2, mean_interval=10)
    assert keeps.kept_settings(cfg, contract(), tell=pytest.fail) is cfg
    said = []
    for arguments in (dict(following=True), dict(split=True)):
        kept = keeps.kept_settings(cfg, contract(), tell=lambda line, why: said.append(line), **arguments)
        assert (kept.tslist, kept.p_lev_diags, kept.mean_diag) == ("", 0, 0)
    assert len(said) == 7                   # the sea changes over several cards too


def test_a_series_of_the_users_own_is_left_alone():
    cfg = child(sst_update=1, surface_analysis="/data/mine/manifest.json")
    assert keeps.kept_settings(cfg, contract(1), tell=pytest.fail) is cfg


def test_a_child_in_tiles_or_over_cards_follows_the_sea():
    """THE BREAKAGE: both kept the sea temperature and ice of the child's start while the parent's changed."""
    import inspect
    from gpuwm import offline_child_run
    cfg = child(sst_update=1)
    assert keeps.kept_settings(cfg, contract(), split=True, tell=pytest.fail) is cfg
    # Nothing between the choice of tiles and the start of the child turns the sea off again.
    text = inspect.getsource(offline_child_run)
    assert "held_in_tiles" not in text and "sst_update=0" not in text


def test_a_child_goes_on_as_the_run_its_checkpoint_belongs_to(tmp_path):
    """Up to 3.1.3 a child with a station list wrote no station file, and its checkpoint has no place in one."""
    cfg, said = child(sst_update=1, tslist=str(tmp_path / "tslist")), []
    tell = lambda line, why: said.append(line)
    old = keeps.as_the_checkpoint(cfg, None, tell=tell, header=dict(config=dict(sst_update=0)))
    assert (old.tslist, old.sst_update) == ("", 0) and len(said) == 2
    new = dict(config=dict(sst_update=1), tslist=dict(schema="gpuwm.tslist/v1"))
    assert keeps.as_the_checkpoint(cfg, None, tell=pytest.fail, header=new) is cfg


def test_the_parents_frames_become_a_series_with_one_record_for_each_change(tmp_path):
    ny, nx = 7, 10
    land = np.zeros((ny, nx), np.float32); land[:, 0] = 1
    lat, lon = np.meshgrid(np.linspace(28, 29, ny), np.linspace(-95, -94, nx), indexing="ij")
    sea = [np.full((ny, nx), 299.0 + warm, np.float32) for warm in (0.0, 0.25, 0.5, 0.5, 2.0)]
    asked = []

    def read(path, names):
        asked.append(str(path)); index = int(str(path)[5:])
        planes = dict(SST=sea[index], SEAICE=np.zeros((ny, nx), np.float32), LANDMASK=land,
                      LU_INDEX=np.where(land > 0, 7, 17).astype(np.float32), XLAT=lat, XLONG=lon)
        return {name: planes[name] for name in names}, dict(ISWATER=17, ISICE=15, ISLAKE=21)

    cfg = child(sst_update=1, sf_surface_physics=2)
    surface = SimpleNamespace(identity=dict(ISWATER=17, ISICE=15, ISLAKE=21), fields=dict(
        LANDMASK=np.zeros((9, 12), np.float32), LU_INDEX=np.full((9, 12), 17, np.float32)))
    initial = SimpleNamespace(fields=dict(XLAT=np.zeros((9, 12)), XLONG=np.ones((9, 12))))
    placement = SimpleNamespace(parent_nx=nx, parent_ny=ny, i_parent_start=3, j_parent_start=2, parent_grid_ratio=3)
    # The run ends at the third frame: the fifth is not read.
    bound, receipt = keeps.sea_from_the_parent(cfg, contract(5), placement, tmp_path, surface=surface,
                                               initial=initial, read=read)
    assert receipt["records"] == 3 and receipt["frames"] == 3 and "frame3" not in asked
    link = Path(bound.surface_analysis)
    nest = json.loads(link.read_text())
    outer = (link.parent / nest["outer"]).resolve()
    series = json.loads(outer.read_text())
    assert nest["chain"] == [[3, 2, 3]] and nest["shape"] == [9, 12] and series["shape"] == [ny, nx]
    # A new sea is read right after the frame of its time is written, so it shows in the frame after.
    assert [row["valid_time"][11:19] for row in series["schedule"]] == ["00:00:00", "00:00:01", "00:30:00"]
    warm = [row for row in series["records"] if row["target"] == "SST"][2]
    plane = np.fromfile(outer.parent / warm["filename"], np.float32).reshape(ny, nx)
    assert np.isnan(plane[:, 0]).all() and (plane[:, 1:] == 299.5).all()
    # A restart writes the same series again, word for word.
    before = outer.read_bytes(), link.read_bytes()
    keeps.sea_from_the_parent(cfg, contract(5), placement, tmp_path, surface=surface, initial=initial, read=read)
    assert (outer.read_bytes(), link.read_bytes()) == before


def test_a_child_without_a_land_surface_reads_no_sea(tmp_path):
    bound, receipt = keeps.sea_from_the_parent(child(sst_update=1), contract(), None, tmp_path, surface=None,
                                               initial=None)
    assert bound.sst_update == 0 and receipt == dict(records=0) and not list(tmp_path.iterdir())
