"""The release's proof set and the reader of the parts a run's own record names (tools/battery)."""
import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

BATTERY = Path(__file__).resolve().parents[1] / "tools" / "battery"
sys.path.insert(0, str(BATTERY))
import parts_ran  # noqa: E402
import release_proof  # noqa: E402
from tests.test_les_gate_reason import _storm, automatic  # noqa: E402,F401

MOIST = "advection, mixing, slow tendencies, acoustic step, scalar transport, RUC land"
LES = ("advection, slow tendencies, acoustic step, scalar transport, LES mixing (momentum, scalar stress, packed diff6), "
       "NSSL field preparation (prepared GS, direct fallout)")


def log(path, words=None, *, les=(), extra=(), on=True, finished=True, tiles=None, text=""):
    """A log as ``gpuwm downscale`` prints it: a line of text, the gate's answer, the closing record."""
    lines = [text or f"note: ArWen+ on d02, 0.3 km: {words}; ordinary kernels: longwave (ra_lw_physics = 4) (docs/arwen-plus.md)"]
    if les is not None:
        lines.append(json.dumps(dict(event="child_les", form="fast" if les else "ordinary", parts=list(les),
                                     eligible_storm_operators=list(extra), GPUWM_LES_FAST="auto")))
    if finished:
        plus = ({"on": True, "domains": [f"ArWen+ on d02, 0.3 km: {words}; ordinary kernels: longwave (ra_lw_physics = 4)"]}
                if on else {"on": False, "why": ["asked"]})
        lines.append(json.dumps(dict(event="complete", fast_numerics_defaults={"arwen_plus": plus, "taken": []},
                                     tiles={"streamed_any": bool(tiles), "domains": tiles or {}})))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return parts_ran.read(path)


def test_names_come_from_the_closing_record(tmp_path):
    ran = log(tmp_path / "a", LES, les=("DIFF6_PACK", "ROUTES"), extra=("BRICK",))
    assert {"d02 scalar transport", "d02 ROUTES", "d02 BRICK", "d02 DIFF6_PACK", "d02 LES mixing: scalar stress",
            "d02 NSSL field preparation: direct fallout"} <= ran.names
    assert not ran.refused and not any("longwave" in name for name in ran.names)


def test_a_part_the_gate_allows_and_the_nest_refuses_did_not_run(tmp_path):
    ran = log(tmp_path / "a", les=("DIFF6_PACK", "MOMENTUM", "ROUTES"), extra=("TKE_DIFFUSION",), on=False)
    assert ran.names == {"d02 DIFF6_PACK", "d02 MOMENTUM", "d02 TKE_DIFFUSION"}     # diffusion needs no ordered transport
    assert ran.refused == {"d02 ROUTES"}


def test_a_nest_that_names_its_settings_ran_nothing(tmp_path):
    ran = log(tmp_path / "a", on=False, text="note: d02 (0.3 km) runs the ordinary steps, not the fast ones, because "
              "of: use_theta_m = 0.")
    assert not ran.names and ran.finished


def test_pairs_that_prove_nothing(tmp_path):
    on, off = log(tmp_path / "on", MOIST), log(tmp_path / "off", on=False)
    assert parts_ran.judge(on, off) == []
    assert "both runs name the same parts" in parts_ran.judge(on, on)[0]
    assert "neither run names a fast part" in parts_ran.judge(off, off)[0]
    assert "neither run names a fast part" in parts_ran.judge(off, off, "tiles")[0]
    assert "only the second run" in parts_ran.judge(off, on)[0]
    assert "closing record" in parts_ran.judge(on, log(tmp_path / "cut", MOIST, finished=False))[0]
    assert "does not name d02 MYNN" in parts_ran.judge(on, off, names=["d02 MYNN"])[0]
    assert "only the first run names d02 mixing" in parts_ran.judge(
        on, log(tmp_path / "less", MOIST.replace("mixing, ", "")), "same")[0]


def tile(**more):
    return {"2": {"streamed": True, "reason": "the resident domain does not fit on this card", "ntiles": 6, **more}}


def test_tiles_against_whole(tmp_path):
    whole = log(tmp_path / "whole", MOIST)
    aligned = log(tmp_path / "a", MOIST, tiles=tile(aligned_writeback=dict(x_cuts=[240, 480], host_row_bytes=[2816])))
    assert parts_ran.judge(whole, aligned, "tiles") == []
    assert "d02 aligned write-back" in aligned.names
    assert "did not run in tiles" in parts_ran.judge(whole, whole, "tiles")[0]
    assert "is not whole" in parts_ran.judge(aligned, aligned, "tiles")[0]


@pytest.mark.parametrize("change", [dict(x_cuts=[234, 468]), dict(host_row_bytes=[2816, 2800]), dict(host_row_bytes=[])])
def test_aligned_write_back_needs_its_cuts_and_its_rows(tmp_path, change):
    ran = log(tmp_path / "a", MOIST, tiles=tile(aligned_writeback={**dict(x_cuts=[240], host_row_bytes=[64]), **change}))
    assert "d02 aligned write-back" in ran.refused and "d02 aligned write-back" not in ran.names


def test_windows_without_the_record_do_not_name_it(tmp_path):
    ran = log(tmp_path / "a", MOIST, tiles=tile())
    assert ran.tiled and not ran.refused
    assert parts_ran.judge(ran, ran, "same", ["d02 aligned write-back"]) == ["the first run does not name d02 aligned write-back"]


def test_a_run_folder_is_read_by_its_report(tmp_path):
    (tmp_path / "run").mkdir()
    (tmp_path / "launch.log").write_text("go: forecast\n", encoding="utf-8")
    (tmp_path / "run" / "report.json").write_text(json.dumps(dict(final_state_digest="x", fast_numerics_defaults=dict(
        arwen_plus=dict(on=True, domains=["ArWen+ on d01, 3 km: mixing, MYNN"]),
        whole_domain_storage=dict(planned_bytes=1)))), encoding="utf-8")
    assert parts_ran.read(tmp_path).names == {"d01 mixing", "d01 MYNN", "d01 whole-domain storage"}


def test_the_record_of_aligned_copies_is_read_from_the_store():
    """The cuts of the planner's own windows and the strides of the arrays the run holds."""
    from types import SimpleNamespace
    from gpuwm.core import streaming
    cfg = SimpleNamespace(nx=700, ny=630, open_x=True, open_y=True, specified=False, nested=False)
    for aligned, width in ((True, 704), (False, 700)):
        decision = streaming.StreamingDecision(True, "planned", 234, 315, 2, 18, "host", "ring", ntiles=6,
                                               detail={"align_writeback": aligned, "balanced_window": (260, 333)})
        store = {"th_pp": np.zeros((2, 630, width), "f4")[..., :700], "u": np.zeros((2, 630, 701), "f4"),
                 "mup": np.zeros((630, width), "f4")[..., :700], "clock": 3.0}
        found = streaming.aligned_writeback_record(cfg, decision, store)
        assert found["host_row_bytes"] == [width * 4] and len(found["x_cuts"]) == 2
        assert all(x % 16 == 0 for x in found["x_cuts"]) is aligned
        decision.detail["aligned_writeback"] = found
        entry = streaming.streaming_receipt(streaming.StreamingOptions(mode="on"), {2: decision})["domains"]["2"]
        assert entry["aligned_writeback"] == found


def test_command(tmp_path, capsys):
    log(tmp_path / "on", MOIST), log(tmp_path / "off", on=False)
    assert parts_ran.main([str(tmp_path / "on"), str(tmp_path / "off")]) == 0
    assert parts_ran.main([str(tmp_path / "on"), str(tmp_path / "on")]) == 1
    assert "REFUSED" in capsys.readouterr().out


# ---- the set itself, with a stand-in for the forecast

STAND_IN = '''#!{python}
import json, os, signal, sys, time
sys.path[:0] = {path!r}
import netCDF4, numpy as np
door = sys.argv[1]; out = sys.argv[sys.argv.index("--out" if door == "downscale" else "--outdir") + 1]
tiles = sys.argv[sys.argv.index("--tiles") + 1] == "on"
off = os.environ.get("ARWEN_PLUS") == "0"; how = {how!r}; os.makedirs(out, exist_ok=True)
if how == "too short": signal.signal(signal.SIGINT, signal.SIG_IGN)       # at its end before the stop reaches it
again = "--restart" in sys.argv; first = 0
if again:
    assert sys.argv[sys.argv.index("--restart") + 1] == "latest" and not os.path.exists(out + "/report.json")
    first = 0 if how == "from the start" else 1 + max(int(name[-5]) for name in os.listdir(out) if name.endswith(".npz"))
elif out.endswith("-stopped") and how == "no checkpoint": sys.exit(5)
values = np.arange(12, dtype="f4").reshape(3, 4)
if how == "word" and off or how == "tile word" and tiles or how == "restart word" and again:
    values[1, 2] = np.nextafter(values[1, 2], np.float32(99))
head = json.dumps(dict(config=dict({settings!r}, **(dict(mp_physics=10) if how == "other case" else {{}}))))
for step in range(first, 3 if "--keep-checkpoints" in sys.argv else 1):
    with netCDF4.Dataset(out + "/wrfout_d02_2024-05-21_18_0" + str(step) + "_00", "w") as f:
        f.createDimension("y", 3); f.createDimension("x", 4); f.createVariable("T", "f4", ("y", "x"))[:] = values
    np.savez(out + "/writing.npz", __gpuwm_restart_header__=np.frombuffer(head.encode(), "u1"), t=values)
    os.replace(out + "/writing.npz", out + "/gpuwmrst_d02_" + str(step) + ".npz")       # whole once it has its name
    if out.endswith("-stopped") and not again and how != "too short": time.sleep(60)
if how == "fails" and off: print("no card"); sys.exit(3)
named = {words!r}.replace("mixing, ", "") if how == "part missing" else {words!r}
plus = dict(on=False) if not named or off and how != "switch ignored" else dict(
    on=True, domains=["ArWen+ on d0" + str(1 + (door == "downscale")) + ", 0.3 km: " + named])
last = dict(event="complete", fast_numerics_defaults=dict(arwen_plus=plus),
            tiles=dict(domains={{"2": dict(streamed=tiles and how != "stays whole", reason="[tiles] pins the tiling",
                                           ntiles=int(sys.argv[sys.argv.index("--count") + 1]) if "--count" in sys.argv else 4)}}))
print(json.dumps(last) if door == "downscale" else "go: done")
json.dump(last, open(out + "/report.json", "w"))
'''


def stand_in(tmp_path, monkeypatch, name, how, words):
    pytest.importorskip("netCDF4")
    command, case = tmp_path / "gpuwm", next(case for case in release_proof.CASES if case.name == name)
    command.write_text(STAND_IN.format(python=sys.executable, path=[p for p in sys.path if p], how=how, words=words,
                                       settings=case.settings), encoding="utf-8")
    command.chmod(0o755)
    monkeypatch.setenv("ARWEN_PLUS", "0")       # a switch left in the shell does not reach the runs
    lists = ", ".join(f'{n} = ["--tiles", "on", "--count", "{9 if how == "other count" else n}"]' for n in case.windows)
    (tmp_path / "inputs.toml").write_text(f'[{name}]\nargs = ["start"]\n' + (f"tiles = {{{lists}}}\n" if lists else ""),
                                          encoding="utf-8")
    return [str(tmp_path / "inputs.toml"), "--out", str(tmp_path / "out"), "--gpuwm", str(command), "--case", name]


@pytest.mark.skipif(sys.platform == "win32", reason="the stand-in is a script with a first line")
def test_a_nest_as_the_program_writes_it_shows_what_a_user_gets(tmp_path, monkeypatch, capsys):
    assert release_proof.main(stand_in(tmp_path, monkeypatch, "les-as-written", "equal", "")) == 0
    table = capsys.readouterr().out.split("\n\n")[1]
    assert "les-as-written: none\n" in table and "takes the ordinary steps" in table and table.count("0 differ") == 1
    assert release_proof.main(stand_in(tmp_path, monkeypatch, "les-as-written", "equal", "acoustic step")) == 0
    assert capsys.readouterr().out.split("\n\n")[1].count("0 differ") == 2


@pytest.mark.skipif(sys.platform == "win32", reason="the stand-in is a script with a first line")
def test_a_main_domain_is_read_by_its_report(tmp_path, monkeypatch, capsys):
    words = "mixing, acoustic step, scalar transport, longwave, RUC land"
    assert release_proof.main(stand_in(tmp_path, monkeypatch, "main", "equal", words)) == 0
    assert "main: d01 RUC land, d01 acoustic step" in capsys.readouterr().out


@pytest.mark.skipif(sys.platform == "win32", reason="the stand-in is a script with a first line")
@pytest.mark.parametrize("how, said", [
    ("equal", None), ("word", "on against off: 2 of 2 arrays differ"),
    ("tile word", "whole against tiles: 2 of 2 arrays differ"), ("part missing", "does not name d02 mixing"),
    ("switch ignored", "both runs name the same parts"), ("stays whole", "did not run in tiles"),
    ("other case", "the start is another case: mp_physics = 10, not 8"), ("fails", "ended with 3: no card")])
def test_the_set_stops_where_a_proof_is_missing(tmp_path, monkeypatch, capsys, how, said):
    call = stand_in(tmp_path, monkeypatch, "mp8", how, MOIST)
    if said is None:
        assert release_proof.main(call) == 0
        assert capsys.readouterr().out.split("\n\n")[1].count("2 arrays, 0 differ") == 2
    else:
        with pytest.raises(SystemExit) as stop:
            release_proof.main(call)
        assert said in str(stop.value)


@pytest.mark.skipif(sys.platform == "win32", reason="the stand-in is a script with a first line")
@pytest.mark.parametrize("how, said", [("equal", None), ("other count", "les-hrrr-mp18 tiles-4 proves nothing: ran in 9 windows"),
                                       ("from the start", "began again from the start, not from gpuwmrst_d02_0.npz"),
                                       ("too short", "take more --hours"), ("no checkpoint", "ended with 5 before"),
                                       ("restart word", "whole from the middle against through: 4 of 6 arrays differ")])
def test_a_row_with_a_restart_goes_back_to_the_middle(tmp_path, monkeypatch, capsys, how, said):
    row = next(case for case in release_proof.CASES if case.name == "les-hrrr-mp18")
    call = stand_in(tmp_path, monkeypatch, row.name, how, LES)
    monkeypatch.setattr(release_proof, "CASES", (release_proof.Case(row.name, row.settings, ("scalar transport",),
                                                                    restart=True, windows=row.windows),))
    if said is None:
        assert release_proof.main(call) == 0
        table = capsys.readouterr().out.split("\n\n")[1]
        # on against off, 4, 9 and 6 windows against whole; the middle whole and in the last count
        assert table.count("6 arrays, 0 differ") == 6 and "tiles 6 from the middle against through" in table
        assert all(f"whole against tiles {n}" in table for n in (4, 6, 9))
    else:
        with pytest.raises(SystemExit) as stop:
            release_proof.main(call)
        assert said in str(stop.value)


@pytest.mark.skipif(sys.platform == "win32", reason="the stand-in is a script with a first line")
def test_a_proof_started_in_the_background_can_stop_its_run(tmp_path, monkeypatch, capsys):
    """A shell starts a background job with the interrupt ignored; the run in the middle was then never stopped."""
    import signal
    before = signal.signal(signal.SIGINT, signal.SIG_IGN)
    try:
        test_a_row_with_a_restart_goes_back_to_the_middle(tmp_path, monkeypatch, capsys, "equal", None)
    finally:
        signal.signal(signal.SIGINT, before)


def test_the_table(capsys):
    from gpuwm.core import arwen_plus as ap, les_fast
    assert release_proof.main(["--list"]) == 0
    assert [case.name for case in release_proof.CASES] == [
        "mp8", "mp18", "mp28", "les", "les-hrrr-mp18", "les-hrrr-mp8", "les-as-written", "main"]
    short = set(ap._SHORT.values()) | {"DIFF6_PACK", "MOMENTUM", "ROUTES", "SCALAR_STRESS", "SCALAR_TILE",
                                       *release_proof._CLOSURE}
    for case in release_proof.CASES:
        assert set(case.names) <= short, "a part the program no longer names"
    assert callable(les_fast.selection_report)


@pytest.mark.parametrize("name", ["les", "les-hrrr-mp18", "les-hrrr-mp8"])
def test_a_large_eddy_row_names_every_part_the_program_names(automatic, name):
    """A new fast part of such a nest goes on its row, or this fails: the set stops when a log does not name it."""
    from gpuwm.config import piece_of
    from gpuwm.core import arwen_plus as ap, les_fast
    case = next(case for case in release_proof.CASES if case.name == name)
    with ap.offline_child_scope():
        cfg = replace(_storm(), nx=260, ny=260, whole_nest=None, spec_bdy_width=21, **{"relax_zone": 20, **case.settings})
        ap.settle_child(cfg)
        said = les_fast.selection_report(cfg)
        named = {*said["parts"], *said["eligible_storm_operators"]} - {"STREAM_COLUMNS"}     # a question of the levels
        assert named == {part for part in case.names if part == part.upper()} | ({"ROUTES"} & named)
        for nx in (119, 48):        # the windows of 4, 6 and 9 name the same
            assert les_fast.selection_report(piece_of(cfg, nx=nx)) == said


def test_the_windows_say_what_the_steps_of_a_nest_in_tiles_ask(tmp_path):
    path = tmp_path / "log"
    tiles = {"2": dict(streamed=True, ntiles=58, reason="[tiles] pins the tiling")}
    log(path, LES, les=("ROUTES", "SCALAR_TILE"), extra=("BRICK",), tiles=tiles)
    assert {"d02 ROUTES", "d02 BRICK"} <= parts_ran.read(path).names and parts_ran.read(path).tiles == 58
    lines = path.read_text().splitlines()
    lines.insert(2, json.dumps(dict(event="child_les_windows", window=[45, 146], form="fast", parts=["SCALAR_TILE"],
                                    eligible_storm_operators=[])))
    path.write_text("\n".join(lines) + "\n")
    ran = parts_ran.read(path)
    assert "d02 SCALAR_TILE" in ran.names and not {"d02 ROUTES", "d02 BRICK"} & ran.names


def test_a_row_without_its_window_counts_is_refused(tmp_path, monkeypatch):
    call = stand_in(tmp_path, monkeypatch, "les-hrrr-mp8", "equal", LES)
    (tmp_path / "inputs.toml").write_text('[les-hrrr-mp8]\nargs = ["start"]\ntiles = {4 = ["--tiles", "on"]}\n')
    with pytest.raises(SystemExit, match="tiles has no list for 9, 6 windows"):
        release_proof.main(call)


def test_a_table_without_the_case_is_refused(tmp_path):
    (tmp_path / "inputs.toml").write_text("", encoding="utf-8")
    with pytest.raises(SystemExit):
        release_proof.main([str(tmp_path / "inputs.toml"), "--out", str(tmp_path / "o")])


def test_words_see_one_changed_bit(tmp_path):
    a = dict(x="1"), dict(x="2")
    with pytest.raises(SystemExit, match="1 of 1 arrays differ, the first x"):
        release_proof.compare("pair", *a)
    assert "0 differ" in release_proof.compare("pair", a[0], dict(a[0]))
    assert np.nextafter(np.float32(1), np.float32(2)) != np.float32(1)
