"""A following child: its door, the seam that carries it whole over a move, and its clock."""
from argparse import Namespace
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from gpuwm import moving_downscale as moving
from gpuwm import offline_child_carry as carry
from gpuwm.offline_child_warm import WarmStartRefusal

NZ, NY, NX = 3, 12, 15
CFG = SimpleNamespace(nx=NX, ny=NY, nz=NZ, grid_id=2, spec_zone=1, dt=1.5)

CHILD = """
[grid]
nx = {nx}
ny = 60
nz = 30
dx = {dx}
dy = {dx}
ztop = 20000.0

[run]
grid_id = 2
dt = 1.5
run_seconds = 540.0
output_interval_s = 60.0
specified = true
nested = false
spec_bdy_width = 5
relax_zone = 4
km_opt = 2
diff_opt = 2
bl_pbl_physics = 0
{more}
"""


def _args(tmp_path, *, more="", nx=60, dx=300.0, **changes):
    path = tmp_path / "les.toml"
    path.write_text(CHILD.format(nx=nx, dx=dx, more=more), encoding="utf-8")
    return Namespace(**{**dict(child_config=path, i_parent_start=None, j_parent_start=None,
                               physics_profile=None, child_levels=None, ratio=None,
                               child_size=None), **changes})


def test_the_childs_file_gives_everything_but_the_place(tmp_path):
    own = moving.own_child(_args(tmp_path), parent_dx=900.0)
    assert (own.nx, own.ny, own.ratio) == (60, 60, 3)
    assert own.cfg.bl_pbl_physics == 0 and own.cfg.km_opt == 2
    assert own.whole_steps(180.0) and not own.whole_steps(100.0)
    # The same words on the command line are no contradiction.
    moving.own_child(_args(tmp_path, ratio=3, child_size="60,60"), parent_dx=900.0)
    moving.own_child(_args(tmp_path, child_size="60"), parent_dx=900.0)


@pytest.mark.parametrize("changes, words", [
    (dict(physics_profile="wsm6"), "names its own physics"),
    (dict(ratio=5), "disagree"),
    (dict(child_size="90"), "disagree"),
    (dict(nx=61), "whole parent cells"),
    (dict(dx=350.0), "over a whole number"),
])
def test_a_child_that_cannot_follow_is_refused_before_it_starts(tmp_path, changes, words):
    with pytest.raises(moving.MovingDownscaleRefusal, match=words):
        moving.own_child(_args(tmp_path, **changes), parent_dx=900.0)


def test_a_child_file_with_a_station_list_follows_without_stations_and_says_so(tmp_path, capsys):
    """A station keeps its place on a fixed grid; a child that moves runs without them."""
    from gpuwm.offline_child import reset_resolution_notices

    stations = tmp_path / "tslist"
    stations.write_text("header\n", encoding="utf-8")
    reset_resolution_notices()
    own = moving.own_child(_args(tmp_path, more=f'tslist = "{stations.as_posix()}"'), parent_dx=900.0)
    assert own.cfg.tslist == ""
    said = capsys.readouterr().err
    assert "the child writes no station files" in said and "it moves with the storm" in said


def test_a_child_file_with_the_variable_step_may_follow(tmp_path):
    own = moving.own_child(_args(tmp_path, more="use_adaptive_time_step = true"), parent_dx=900.0)
    assert own.cfg.use_adaptive_time_step
    assert own.whole_steps(180.0)


def test_a_strip_request_is_refused_for_a_child_that_moves(tmp_path, monkeypatch):
    monkeypatch.setenv("GPUWM_CHILD_STRIPS", "{}")
    with pytest.raises(moving.MovingDownscaleRefusal, match="one fixed box"):
        moving.own_child(_args(tmp_path), parent_dx=900.0)


def _segments(places):
    start = datetime(2026, 5, 19, 21)
    frames = [SimpleNamespace(t=n, path=Path(str(n))) for n in range(len(places) + 1)]
    return [moving.Segment(
        index=n, start=start + timedelta(minutes=3 * n), end=start + timedelta(minutes=3 * (n + 1)),
        frames=(frames[n], frames[n + 1]), child_i=i, child_j=j, span_i=20, span_j=20,
        window_i=i - 6, window_j=j - 6, window_nx=32, window_ny=32, clamped=False, target=(0.0, 0.0))
        for n, (i, j) in enumerate(places)]


def _follow(tmp_path, monkeypatch, places, stop_in=None, times=(0, 180, 360, 540, 720), read=lambda folder: None, **changes):
    """The segments ``--follow`` hands to the ordinary door, with no model behind it."""
    import json

    from gpuwm import downscale
    from gpuwm.io import restart

    start = datetime(2026, 5, 19, 21)
    feet = [SimpleNamespace(valid_time=start + timedelta(seconds=t), path=Path("p"), to_json=dict, origin_i=0, origin_j=0) for t in times]
    asked, ground, strips = [], [], []

    def door(args):
        read(Path(args.parent[0]))
        out = Path(args.out)
        out.mkdir(parents=True)
        n = int(out.name[1:])
        frame = "wrfout_d03_2026-05-19_21_%02d_00"
        (out / (frame % (3 * n + 1))).write_text(f"run {len(asked)}")
        if n == stop_in:
            asked.append(args)
            raise KeyboardInterrupt
        (out / (frame % (3 * n + 3))).write_text(f"run {len(asked)}")
        if args.child_config is None:
            (out / downscale.DERIVED_CHILD_CONFIG_NAME).write_text(CHILD.format(nx=60, dx=300.0, more=""), "utf-8")
        asked.append(args)
        (out / "report.json").write_text(json.dumps({
            "result": "PASS", "final_restart": str(out / "last.npz"),
            "placement": {"i_parent_start": 7, "j_parent_start": 7}}), "utf-8")
        (out / "last.npz").write_bytes(b"")
        return 0

    def cut(segment, folder, grid, *, one_ground=False):
        folder.mkdir(parents=True)      # refuses a folder an earlier start left
        ground.append(one_ground)
        plane = np.zeros((32, 32))
        return dict(reference={"XLAT": plane, "XLONG": plane}, frames=2, seconds=0.0, workers=1,
                    geometry_disagreement={}, centre_latlon=[0.0, 0.0])

    for name, value in dict(
            _discover_parent_series=lambda paths, domain: [tmp_path / "wrfout_d02_2026-05-19_21_00_00"],
            _frame_spacing_m=lambda path: 900.0, _resolve_parent_restart=lambda *a: tmp_path / "parent.npz",
            downscale_main=door).items():
        monkeypatch.setattr(downscale, name, value)
    monkeypatch.setattr(restart, "read_restart_header", lambda path: {"config": {"spec_bdy_width": 5}})
    for name, value in dict(
            frame_footprints=lambda frames: (list(feet), None), child_targets=lambda *a, **k: ([], "a path"),
            plan_segments=lambda *a, **k: _segments(places), parent_moves=lambda feet: False, crop_segment=cut,
            window_physics_evidence=lambda restart, target, **k: target,
            strip_accumulations=lambda *a, target, **k: strips.append(target) or target,
            draw_run_windows=lambda *a: {"maps": 0}, draw_window_starts=lambda *a, **k: {"maps": 0},
            find_storm_track=lambda *a: None, _child_spec_zone=lambda out: 1, path_ground=lambda *a, **k: [],
            _child_frame_footprints=lambda frames: []).items():
        monkeypatch.setattr(moving, name, value)
    (tmp_path / "parent.npz").touch()
    args = Namespace(**{**dict(
        follow="parent", child_config=None, parent=["p"], parent_domain=None, parent_restart="latest", ratio=3,
        child_size="60,60", hours=None, output_interval_seconds=None, follow_every=180.0, point=None,
        out=tmp_path / "out", dry_run=False, physics_profile="parent", les_below_m=250.0, les_closure="tke",
        child_levels="30,1.5", i_parent_start=None, j_parent_start=None), **changes})
    if stop_in is not None:
        with pytest.raises(KeyboardInterrupt):
            moving.moving_downscale_main(args)
        return asked, ground, None
    assert moving.moving_downscale_main(args) == 0
    record = json.loads((tmp_path / "out" / moving.MOVING_CHILD_RECORD).read_text("utf-8"))
    return asked, ground, record


def test_an_ordinary_following_child_goes_on_whole_too(tmp_path, monkeypatch):
    """The seam that restarted the child from its parent lost the radiation, the PBL and the held
    tendencies: W 14 m/s off an unbroken run after two seams on the same ground (28 Dec 2026)."""
    asked, ground, record = _follow(tmp_path, monkeypatch, [(40, 40), (43, 40), (43, 41)])
    first, *later = asked
    assert first.child_config is None and first.les_below_m == 250.0 and first.child_levels == "30,1.5"
    assert not getattr(first, "carry_whole", False)
    for args in later:
        assert args.child_config == tmp_path / "out" / "child.toml" and args.child_config_sha256
        assert args.carry_whole and args.segment_seconds == 180.0 and args.warm_from.name == "last.npz"
        # The file already holds what these chose, and the door refuses them beside one.
        assert (args.point, args.child_size, args.physics_profile, args.les_below_m, args.les_closure,
                args.child_levels, args.hours) == (None,) * 7
    assert ground == [True] * 3 and record["child"]["seam"] == "whole"


def test_a_note_on_the_parent_is_said_once_and_not_at_every_place(tmp_path, monkeypatch, capsys):
    """Each place reads its own cut of the parent, and each said again that the parent ran two-way and writes unevenly."""
    import gpuwm.offline_child as oc
    folders = []

    def read(folder):
        folders.append(folder)
        frames = [SimpleNamespace(path=folder / str(n), two_way=True) for n in range(3)]
        oc._tell_two_way(frames)
        oc.tell_uneven(folder, 60.0, 120.0)

    _follow(tmp_path, monkeypatch, [(20, 20), (23, 22), (26, 24)], times=(0, 60, 180, 360, 540), read=read)
    said = capsys.readouterr().err
    assert len(set(folders)) == 3
    assert said.count("the parent ran with feedback = 1") == 1
    # Of all its frames, not of the ones one place reads.
    assert said.count("s apart") == said.count("the parent's frames lie 60 to 180 s apart") == 1
    # Another child, or the next one of this process, is told of its own parent.
    read(tmp_path / "another")
    assert capsys.readouterr().err.count("the parent") >= 2


def test_a_note_in_a_review_nobody_sees_is_left_to_the_run(tmp_path, capsys):
    import gpuwm.offline_child as oc
    with oc.parts_of_one_parent():
        with oc.parts_of_one_parent():
            oc.tell_uneven(tmp_path / "review", 60.0, 120.0)
        capsys.readouterr()
        oc.tell_uneven(tmp_path / "s00", 60.0, 120.0)
        oc.tell_uneven(tmp_path / "s01", 60.0, 60.5)
    assert capsys.readouterr().err.count("s apart") == 1


def test_a_child_that_stands_still_keeps_its_segments(tmp_path, monkeypatch):
    """Joined into one segment, a stop at 90 % left nothing finished to go on from."""
    asked, _, record = _follow(tmp_path, monkeypatch, [(40, 40)] * 3)
    assert len(asked) == len(record["segments"]) == 3
    assert [args.warm_shift for args in asked[1:]] == ["0,0"] * 2


@pytest.mark.parametrize("first, then, why", [
    ("strips", "", "the child again from its parent, this call has moves that carry the whole child"),
    ("", "strips", "carry the whole child, this call has moves that start the child again"),
    ("older", "", "the child again from its parent, this call has moves that carry")])
def test_a_chain_keeps_one_kind_of_move(tmp_path, monkeypatch, first, then, why):
    """A chain of a version before the whole move went on with whole ones, exit 0, and its record then said so."""
    import json
    if first == "strips":
        monkeypatch.setenv("GPUWM_CHILD_STRIPS", "{}")
    _follow(tmp_path, monkeypatch, PLACES, stop_in=2)
    monkeypatch.delenv("GPUWM_CHILD_STRIPS", raising=False)
    path = tmp_path / "out" / moving.MOVING_CHILD_RECORD
    if first == "older":
        record = json.loads(path.read_text("utf-8"))
        del record["child"]["seam"]
        path.write_text(json.dumps(record), "utf-8")
    if then:
        monkeypatch.setenv("GPUWM_CHILD_STRIPS", "{}")
    before = {p: p.stat().st_mtime_ns for p in (tmp_path / "out").rglob("*")}
    with pytest.raises(moving.MovingDownscaleRefusal, match=why):
        _follow(tmp_path, monkeypatch, PLACES, carry_on=True)
    assert before == {p: p.stat().st_mtime_ns for p in (tmp_path / "out").rglob("*")}


@pytest.mark.parametrize("said, noted", [(None, "True"), (False, "False")])
def test_the_record_names_the_pressure_the_childs_file_asks_for(tmp_path, said, noted):
    path = tmp_path / "own.toml"
    path.write_text('[static]\npressure = "parent"\n', "utf-8")
    assert moving._kind_of_start(Namespace(child_config=path, parent_pressure=said))["parent_pressure"] == noted
    path.write_text("[run]\nnx = 60\n", "utf-8")
    assert moving._kind_of_start(Namespace(child_config=path, parent_pressure=said))["parent_pressure"] == "False"


def test_a_strip_request_keeps_the_seam_that_starts_from_the_parent(tmp_path, monkeypatch):
    monkeypatch.setenv("GPUWM_CHILD_STRIPS", "{}")
    asked, ground, record = _follow(tmp_path, monkeypatch, [(40, 40), (43, 40)])
    assert all(args.child_config is None and not getattr(args, "carry_whole", False) for args in asked)
    assert ground == [False] * 2 and record["child"]["seam"] == "restarted"


PLACES = [(40, 40), (43, 40), (43, 41), (46, 41)]


def _payload(offset=0.0):
    """A child's checkpoint arrays: each cell says which ground it stands on."""
    jj, ii = np.meshgrid(np.arange(NY + 1.0), np.arange(NX + 1.0), indexing="ij")
    ground = (100 * jj + ii + offset).astype("f4")
    mass, u, v = ground[:NY, :NX], ground[:NY], ground[:, :NX]
    deep = lambda plane: np.stack([plane + 10000 * k for k in range(NZ)]).astype("f4")
    return {"state/tke": deep(mass), "state/u": deep(u), "state/v": deep(v),
            "scratch/mp_rainnc": mass.copy(), "scratch/up_heli_max": mass.copy(),
            "fields/tslb": deep(mass), "fields/glw": mass.copy(), "fields/xland": np.ones((NY, NX), "f4"),
            "driver/rthratenlw": deep(mass), "driver/pbl_tendencies/ru": deep(u),
            "driver/pending_rainbl": mass.copy(), "cumulus/w0avg": deep(mass),
            "scratch/a_counter": np.arange(3, dtype="i4")}


def test_a_move_keeps_shared_ground_and_starts_the_strip_from_the_parent():
    di, dj, new = 3, -2, 0.5
    old = _payload()
    live = {key: value + new if value.dtype == np.float32 and "xland" not in key else value
            for key, value in _payload(100 * dj + di).items() if key != "scratch/up_heli_max"}
    rain = np.full((NY, NX), 7.25, "f4")
    merged, filled = carry.merge_payload(dict(old), live, carry._plan(CFG, (di, dj)), CFG,
                                         strip_values={"mp_rainnc": rain})
    assert set(merged) == set(old)
    jj, ii = np.meshgrid(np.arange(NY), np.arange(NX), indexing="ij")
    shared = (jj + dj >= 0) & (jj + dj < NY) & (ii + di >= 0) & (ii + di < NX)
    interior = (jj + dj >= 1) & (jj + dj < NY - 1) & (ii + di >= 1) & (ii + di < NX - 1)
    ground = (100 * (jj + dj) + ii + di).astype("f4")
    # The air and the subgrid energy: old words on shared ground, a start's elsewhere.
    for k in range(NZ):
        np.testing.assert_array_equal(merged["state/tke"][k][shared], ground[shared] + 10000 * k)
        np.testing.assert_array_equal(merged["state/tke"][k][~shared], ground[~shared] + 10000 * k + new)
    assert merged["state/u"].shape == (NZ, NY, NX + 1) and merged["state/v"].shape == (NZ, NY + 1, NX)
    # u stands on faces: the old child's last face is shared ground too.
    assert merged["state/u"][0, 2, NX - di] == old["state/u"][0, 2 + dj, NX]
    # Land: the start's on the strip and on the old ring, where no physics ran.
    np.testing.assert_array_equal(merged["fields/tslb"][0][interior], ground[interior])
    np.testing.assert_array_equal(merged["fields/tslb"][0][~interior], ground[~interior] + new)
    # The sky and the held tendencies: the nearest column the child had.
    jn, inn = np.clip(jj + dj, 1, NY - 2), np.clip(ii + di, 1, NX - 2)
    np.testing.assert_array_equal(merged["fields/glw"], (100 * jn + inn).astype("f4"))
    assert (merged["driver/rthratenlw"][0][~shared] % 1 == 0).all()
    # Rain is the parent's where the child has none of its own; a maximum starts at 0.
    np.testing.assert_array_equal(merged["scratch/mp_rainnc"][interior], ground[interior])
    assert (merged["scratch/mp_rainnc"][~interior] == 7.25).all()
    np.testing.assert_array_equal(merged["scratch/up_heli_max"][~shared], 0)
    np.testing.assert_array_equal(merged["driver/pending_rainbl"][~shared], 0)
    np.testing.assert_array_equal(merged["cumulus/w0avg"][:, ~shared], 0)
    np.testing.assert_array_equal(merged["scratch/a_counter"], old["scratch/a_counter"])
    assert filled["state/tke"] == "start" and filled["fields/glw"] == "nearest"


def test_what_a_scheme_fills_in_its_first_step_does_not_stay_empty_on_new_ground():
    """RUC's ground vapour was 0 on the strip and stayed it: only step 1 fills it, and a move is no step 1.
    The skin there fell 7 K in a minute."""
    first = ("qvg", "qsg", "qcg", "soilt1", "tsnav", "sfcexc", "qsfc", "ust", "t2", "q2")
    old = {**_payload(), **{f"fields/{name}": np.full((NY, NX), 3.0, "f4") for name in first}}
    live = {**_payload(), **{f"fields/{name}": np.zeros((NY, NX), "f4") for name in first}}
    old["fields/isnowxy"], live["fields/isnowxy"] = np.full((NY, NX), -2, "i4"), np.full((NY, NX), -1, "i4")
    merged, filled = carry.merge_payload(old, live, carry._plan(CFG, (3, -2)), CFG)
    for name in first:
        assert (merged[f"fields/{name}"] == 3.0).all() and filled[f"fields/{name}"] == "nearest", name
    # Noah-MP's snow layers belong to the snow the parent has there.
    assert merged["fields/isnowxy"][0, 0] == -1 and filled["fields/isnowxy"] == "start"


def test_what_only_a_first_step_makes_is_not_0_on_new_ground():
    """WRF-exact mode's carried column mass was 0 on the strip. The held radiative heating is divided by it: 88 K at
    2 m a minute after the second move. diff_opt = 1 took theta less 0 there and theta less its base state beside it."""
    held = {}

    def scratch(shape, name):
        return held.setdefault(name, np.zeros(shape, "f4"))
    base = np.linspace(290.0, 400.0, NZ, dtype="f4")[:, None, None] * np.ones((NZ, NY, NX), "f4")
    mup = np.full((NY, NX), -120.0, "f4")
    child = SimpleNamespace(_scratch=held, scratch=scratch, existing_scratch=held.get, thb=base, thp=np.zeros_like(base),
                            mup=mup, total_mu=lambda: mup + np.float32(94000.0), elapsed_seconds=0.0)
    old = {"scratch/wrf_exact_muts": np.full((NY, NX), 93500.0, "f4"),
           "scratch/wrf_exact_mu_halo": np.full((NY, NX), -500.0, "f4"),
           "scratch/diff1_theta_initial": base - 300.0}
    cfg = SimpleNamespace(**{**vars(CFG), "diff_opt": 1})
    carry._what_a_first_step_makes(child, cfg, old)
    live = {f"scratch/{name}": value for name, value in held.items()}
    merged, filled = carry.merge_payload(dict(old), live, carry._plan(CFG, (3, 0)), CFG)
    assert set(filled.values()) == {"start"}
    mass, halo = merged["scratch/wrf_exact_muts"], merged["scratch/wrf_exact_mu_halo"]
    assert (mass[:, :NX - 3] == 93500.0).all() and (mass[:, NX - 3:] == 93880.0).all()
    assert (halo[:, :NX - 3] == -500.0).all() and (halo[:, NX - 3:] == -120.0).all()
    np.testing.assert_array_equal(merged["scratch/diff1_theta_initial"], base - 300.0)


def test_new_ground_has_the_albedo_of_the_sun_where_it_stands():
    """HRRR's suite works it out at a radiation call only: 0.194 beside 0.233 until the next one, 12 minutes on."""
    from gpuwm.core.solar_albedo import update_solar_albedo_host
    rng = np.random.default_rng(5)

    def ground(seed_shift):
        back = (0.15 + 0.1 * rng.random((NY, NX))).astype("f4")
        return {"albedo": back + np.float32(0.01), "albbck": back, "xland": np.ones((NY, NX), "f4"),
                "snow": np.zeros((NY, NX), "f4"), "xice": np.zeros((NY, NX), "f4"),
                "ivgtyp": np.full((NY, NX), 10 + seed_shift, "i4"), "albsol": back.copy(), "albbcksol": back.copy()}
    old, live = ground(0), ground(2)
    sun = np.full((NY, NX), 0.41, "f4")
    update_solar_albedo_host(old, sun, initialize=True)
    want = {name: value.copy() for name, value in live.items()}
    update_solar_albedo_host(want, sun, initialize=True)
    merged, _ = carry.merge_payload({**{f"fields/{k}": v.copy() for k, v in old.items()}, "fields/coszen": sun},
                                    {**{f"fields/{k}": v for k, v in live.items()}, "fields/coszen": np.zeros_like(sun)},
                                    carry._plan(CFG, (4, 0)), CFG)
    for name in ("albsol", "albbcksol"):
        got = merged[f"fields/{name}"]
        np.testing.assert_array_equal(got[:, NX - 5:], want[name][:, NX - 5:], name)          # new ground
        np.testing.assert_array_equal(got[1:-1, 1:NX - 5], old[name][1:-1, 5:NX - 1], name)   # carried word for word
        assert abs(float(got[:, NX - 4:].mean() / live[name][:, NX - 4:].mean()) - 1.0) > 0.02


@pytest.mark.parametrize("land, marked", [(2, True), (4, True), (3, False)])
def test_the_soil_under_new_water_is_marked_as_noahs_first_step_does(land, marked):
    old, live = _payload(), _payload()
    for data, value in ((old, 1.0), (live, 0.35)):
        data["fields/smois"] = np.full((2, NY, NX), value, "f4")
    live["fields/xland"][:, NX - 2:] = 2.0
    cfg = SimpleNamespace(**{**vars(CFG), "sf_surface_physics": land})
    merged, _ = carry.merge_payload(old, live, carry._plan(CFG, (4, 0)), cfg)
    soil, warm = merged["fields/smois"], merged["fields/tslb"]
    assert (soil[:, :, NX - 2:] == np.float32(1.0 if marked else 0.35)).all()
    assert bool((warm[:, :, NX - 2:] == np.float32(273.16)).all()) is marked
    assert (soil[:, :, NX - 4:NX - 2] == np.float32(0.35)).all() and (soil[:, 1:-1, 1:NX - 5] == 1.0).all()


def test_an_ordinary_run_gets_no_array_of_exact_mode():
    child = SimpleNamespace(existing_scratch=lambda name: None)      # no scratch(): a new array would fail here
    carry._what_a_first_step_makes(child, CFG, {"scratch/up_heli_max": None})


@pytest.mark.parametrize("rained, value, source", [(True, 0.4, "start"), (False, 3.0, "nearest")])
def test_leaf_water_on_new_ground_is_the_parents_where_it_has_any(rained, value, source):
    leaves = ("canwat", "canliqxy", "canicexy")
    old = {**_payload(), **{f"fields/{name}": np.full((NY, NX), 3.0, "f4") for name in leaves}}
    live = {**_payload(), **{f"fields/{name}": np.full((NY, NX), 0.4 if rained else 0.0, "f4") for name in leaves}}
    merged, filled = carry.merge_payload(old, live, carry._plan(CFG, (3, 0)), CFG)
    for name in leaves:
        assert filled[f"fields/{name}"] == source
        assert merged[f"fields/{name}"][2, NX - 2] == np.float32(value) and merged[f"fields/{name}"][2, 2] == 3.0


def test_new_water_takes_the_sky_and_fluxes_of_water():
    old = _payload()
    live = {key: value.copy() for key, value in old.items()}
    xland = np.ones((NY, NX), "f4")
    xland[:, :4] = 2.0                         # a sea along the western side
    xland[0, NX - 1] = 2.0                     # and one new cell of water in the east
    live["fields/xland"] = xland
    merged, _ = carry.merge_payload(old, live, carry._plan(CFG, (2, 0)), CFG)
    donor = merged["fields/glw"][0, NX - 1]    # (row, column) of the old child, column = new + 2
    assert int(donor) % 100 - 2 < 4 and int(donor) // 100 >= 1


def test_an_array_that_is_no_plane_of_columns_cannot_follow():
    old = {**_payload(), "radiation/flat": np.zeros((NZ, NY * NX), "f4")}
    with pytest.raises(WarmStartRefusal, match="without --follow"):
        carry.merge_payload(old, _payload(), carry._plan(CFG, (1, 0)), CFG)


def test_the_clock_goes_on_from_the_first_segments_start(monkeypatch):
    import gpuwm.io.restart as restart
    header = {"elapsed_seconds": 360.0, "domain_start_time": "2026-05-19T21:00:00"}
    monkeypatch.setattr(restart, "read_restart_header", lambda path: header)
    warm = {"checkpoint": "c.npz", "shift": (3, 0), "strip": None, "whole": True, "epoch": None}
    seam = carry.open_carry(warm, CFG, start_time=datetime(2026, 5, 19, 21, 6))
    assert (seam.steps, seam.seconds, seam.origin) == (240, 360.0, datetime(2026, 5, 19, 21))
    with pytest.raises(WarmStartRefusal, match="began at"):
        carry.open_carry(warm, CFG, start_time=datetime(2026, 5, 19, 21, 9))
    header["elapsed_seconds"] = 360.7
    with pytest.raises(WarmStartRefusal, match="no whole number"):
        carry.open_carry(warm, CFG, start_time=datetime(2026, 5, 19, 21, 6))


def test_a_carried_segment_does_not_count_the_chain_twice():
    from gpuwm.offline_child_run import _chain_seconds
    start = datetime(2026, 5, 19, 21)
    args = SimpleNamespace(simulation_start=start, warm_start={"whole": True})
    assert _chain_seconds(args, start + timedelta(minutes=45)) == 0.0


def test_a_move_onto_entirely_new_ground_takes_its_own_thermal_reference(tmp_path):
    """Breakage this prevents: with diff_opt = 1 a move longer than the child stopped the run ("restart is missing its
    original thermal reference"): the clock had run, and the child on the new ground had never stepped."""
    from gpuwm.core.dycore import initialize_coordinate_reference
    base = np.linspace(290.0, 400.0, 4, dtype="f4")[:, None, None] * np.ones((4, 9, 12), "f4")
    held = {}

    def scratch(shape, name):
        return held.setdefault(name, np.zeros(shape, "f4"))
    child = SimpleNamespace(_scratch=held, scratch=scratch, existing_scratch=held.get, thb=base, thp=np.zeros_like(base),
                            elapsed_seconds=0.0)
    cfg = SimpleNamespace(nx=12, ny=9, grid_id=2, diff_opt=1)
    seam = carry.Carry(checkpoint=tmp_path / "earlier.npz", shift=(40, 0), strip=None, steps=60, seconds=120.0,
                       origin=None, epoch=None)
    receipt = carry.apply_carry(child, cfg, None, seam)
    assert receipt["start"] == "cold" and child.domain_start_offset == 120.0
    np.testing.assert_allclose(held["diff1_theta_initial"], base - 300.0)
    child.elapsed_seconds = 120.0
    initialize_coordinate_reference(child, cfg)
