"""gpuwm hunt: which maps are drawn, where they go, what is written about a storm, and the page."""

from __future__ import annotations

import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path

import pytest

from gpuwm import hunt_maps


def at(text: str) -> datetime:
    return datetime.strptime(text, "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc)


def outputs(folder: Path, domain: int, times: list[str]) -> list[Path]:
    folder.mkdir(parents=True, exist_ok=True)
    files = [folder / f"wrfout_d{domain:02d}_2024-05-25_{time}" for time in times]
    for path in files:
        path.write_bytes(b"x")
    return files


@pytest.fixture
def renderer(monkeypatch):
    """A renderer that writes the files the real one would, with its names; ``fails`` are kinds it cannot draw."""
    calls, fails = [], set()

    def render(words, log, width, name):
        words = [str(word) for word in words]
        kinds = words[words.index("--products") + 1].split(",")
        files = [Path(word) for word in words[: words.index("--products")]]
        calls.append({"files": files, "name": name, "width": width, "words": words})
        start = min(hunt_maps._time_of(path) for path in files[0].parent.glob("wrfout*"))
        for path in files:
            valid = hunt_maps._time_of(path)
            hours, rest = divmod(int((valid - start).total_seconds()), 3600)
            clock = f"_valid_{valid:%Y%m%d_%H%M%S}z_lead_{rest}s" if rest else ""
            number = int(path.name[8:10])
            for kind in kinds:
                if kind in fails:
                    continue
                room = Path(words[words.index("--out") + 1]) / f"d{number:02d}-{ {1: 1000, 2: 333, 3: 111}[number] }m" / f"{kind}_look-next" / "2024-05-25"
                room.mkdir(parents=True, exist_ok=True)
                (room / f"arwen_wrf_{start:%Y%m%d_%H}z_f{hours:03d}_{kind}_look-next{clock}.png").write_bytes(path.name.encode())
        return 0

    monkeypatch.setattr(hunt_maps, "_render", render)
    render.calls, render.fails = calls, fails
    return render


def test_the_outer_nest_is_drawn_every_five_minutes_and_the_fine_one_every_minute():
    files = [f"wrfout_d02_2024-05-25_{h:02d}:{m:02d}:{s:02d}" for h in (22, 23) for m in range(60) for s in (0, 30)]
    assert [t.minute for t in hunt_maps._wanted("outer", files)] == [m for _ in range(2) for m in range(0, 60, 5)]
    assert len(hunt_maps._wanted("fine", files)) == 120
    # A name with colons, one with underscores, one that is no output.
    assert len(hunt_maps._wanted("fine", ["a/wrfout_d03_2024-05-25_22_45_00", "wrfout_d03_2024-05-25_22:46:00", "wrfinput_d03"])) == 2


def test_every_wanted_time_gets_its_picture_and_none_is_drawn_twice(tmp_path, renderer):
    files = outputs(tmp_path / "hunt-x" / "S1" / "fine", 3, [f"{h:02d}_{m:02d}_{s:02d}" for h, m, s in [(22, 45, 0), (22, 45, 30), (22, 46, 0), (23, 44, 0), (23, 45, 0), (23, 46, 0)]])
    storm = tmp_path / "hunt-x" / "S1"
    done = hunt_maps.draw(storm, "fine", files[:3])
    assert done == {"drawn": 2 * len(hunt_maps.PRODUCTS), "missing": 0}
    assert len(renderer.calls[-1]["files"]) == 2 and renderer.calls[-1]["name"] == "Storm S1"
    # One hour after the start the renderer's name does not have the minutes: the picture still finds its time.
    assert hunt_maps.draw(storm, "fine", files) == {"drawn": 3 * len(hunt_maps.PRODUCTS), "missing": 0}
    for time, source in [("224500", files[0]), ("224600", files[2]), ("234400", files[3]), ("234500", files[4]), ("234600", files[5])]:
        picture = storm / "maps" / "d03-111m" / "lowest_level_wind" / "2024-05-25" / f"20240525_{time}.png"
        assert picture.read_bytes() == source.name.encode()
    calls = len(renderer.calls)
    assert hunt_maps.draw(storm, "fine", files) == {"drawn": 0, "missing": 0} and len(renderer.calls) == calls
    # One picture away: only its time again.
    picture.unlink()
    hunt_maps.draw(storm, "fine", files)
    assert renderer.calls[-1]["files"] == [files[5]] and picture.is_file()
    assert not (storm / "maps" / ".fine").exists()


def test_both_nests_share_one_scale_and_what_cannot_be_drawn_is_counted(tmp_path, renderer):
    storm = tmp_path / "hunt-x" / "S1"
    renderer.fails.add("storm_uh_2to5km")
    assert hunt_maps.draw(storm, "outer", outputs(storm / "outer", 2, ["22_00_00", "22_05_00"]))["missing"] == 2
    hunt_maps.draw(storm, "fine", outputs(storm / "fine", 3, ["22_45_00"]))
    scales = {call["words"][call["words"].index("--scale-hold") + 1] for call in renderer.calls}
    assert scales == {str(storm / "maps" / ".scales")}


def test_nothing_to_draw_runs_nothing(tmp_path, renderer):
    assert hunt_maps.draw(tmp_path / "S1", "fine", []) == {"drawn": 0, "missing": 0}
    assert renderer.calls == []


def test_a_map_program_gets_no_card(tmp_path, monkeypatch):
    seen = {}
    monkeypatch.setattr(hunt_maps.subprocess, "run", lambda words, env, **more: seen.update(words=words, env=env) or type("Done", (), {"returncode": 0})())
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    hunt_maps._render(["file"], tmp_path / "log" / "maps.log", 1100, "Storm S1")
    assert seen["env"]["CUDA_VISIBLE_DEVICES"] == "" and seen["env"]["RUSTWX_LOOK_WIDTH"] == "1100" and seen["env"]["RUSTWX_LOOK_RUN"] == "Storm S1"
    assert seen["words"][-5:] == ["file", "--look", "next", "--run-stamp", "off"]
    assert Path(seen["env"]["RUSTWX_FIELD_TABLE"]).is_file()


STORMS = {
    "forecast": {"name": "case", "folder": "."},
    "storms": [
        {"id": "S1", "score": 99.5, "fit": None, "first": "2024-05-25T22:00:00Z", "last": "2024-05-25T22:20:00Z",
         "peak": {"time": "2024-05-25T22:10:00Z", "lat": 33.5, "lon": -97.8, "words": "4 km S of Bowie, Texas"},
         "path": [["2024-05-25T21:50:00Z", 33.6, -98.2], ["2024-05-25T22:00:00Z", 33.6, -98.0], ["2024-05-25T22:20:00Z", 33.6, -97.6]]},
        {"id": "S2", "score": 60, "fit": None, "first": "2024-05-25T22:00:00Z", "last": "2024-05-25T22:20:00Z",
         "peak": {"time": "2024-05-25T22:10:00Z", "lat": 34.5, "lon": -97.8}, "path": [["2024-05-25T22:00:00Z", 34.6, -98.0], ["2024-05-25T22:20:00Z", 34.6, -97.6]]},
        {"id": "S3", "score": 9, "fit": "too weak for a nest", "first": "2024-05-25T22:00:00Z", "last": "2024-05-25T22:20:00Z",
         "peak": {"time": "2024-05-25T22:10:00Z", "lat": 34.5, "lon": -96.8}, "path": []},
    ],
}
PLAN = {"nests": [{"storm": "S1", "stages": [{"name": "outer", "box_km": 114, "offset": {"east_km": 20, "north_km": 0}}, {"name": "fine", "box_km": 45}]}]}


def test_the_overview_marks_the_chosen_storm_and_the_boxes_of_its_nests():
    over = hunt_maps.overlays(STORMS, PLAN, at("2024-05-25 22:10:00"))
    assert over["in_look"] is True
    assert [label["text"] for label in over["labels"]] == ["S1", "S2"]
    assert over["labels"][0]["color"] != over["labels"][1]["color"]
    ways = [line for line in over["lines"] if not line.get("closed")]
    # The way begins when the storm does, not where its path was guessed backwards.
    assert ways[0]["points"] == [[33.6, -98.0], [33.6, -97.6]] and ways[0]["width"] > ways[1]["width"]
    outer, fine = [line["points"] for line in over["lines"] if line.get("closed")]
    assert fine[0] == pytest.approx([33.6 - 22.5 / 111.2, -97.8 - 22.5 / (111.2 * 0.8329)], abs=1e-3)
    assert outer[2][0] - outer[0][0] == pytest.approx(114 / 111.2)
    # A forecast can have a hundred storms: only the best few without a nest are drawn, as on the page.
    many = {"storms": [*STORMS["storms"], *({**STORMS["storms"][1], "id": f"S{k}"} for k in range(4, 30))]}
    assert len(hunt_maps.overlays(many, PLAN, at("2024-05-25 22:10:00"))["labels"]) == 1 + hunt_maps.NAMED
    # Two storms that end at one place: the second name goes to another end of its path, also when only the list knows the grid.
    pair = {"forecast": {**STORMS["forecast"], "nx": 320, "ny": 256, "dx_m": 1000.0},
            "storms": [STORMS["storms"][0], {**STORMS["storms"][1], "path": [["2024-05-25T22:00:00Z", 34.6, -98.0], ["2024-05-25T22:20:00Z", 33.61, -97.61]]}]}
    assert [(label["lat"], label["lon"]) for label in hunt_maps.overlays(pair, PLAN, at("2024-05-25 22:10:00"))["labels"]] == [(33.6, -97.6), (34.6, -98.0)]
    # At a time without a place there is no box, and no storm at all is no error.
    assert not [line for line in hunt_maps.overlays(STORMS, PLAN, at("2024-05-26 02:00:00"))["lines"] if line.get("closed")]
    assert hunt_maps.overlays({}, {}, at("2024-05-26 02:00:00")) == {"in_look": True, "lines": [], "labels": []}


def nest(**more) -> dict:
    return {"files": 61, "first": "2024-05-25T22:45:00Z", "last": "2024-05-26T00:15:00Z", "dx_m": 111.1, "lowest_level_m": 20.4,
            "rotation": {"raw_per_s": 0.31, "mean_1km_per_s": 0.08, "time": "2024-05-25T23:10:00Z", "lat": -33.51, "lon": 150.8, "words": "4 km S of Bowie, Texas"},
            "pressure": {"lowest_sea_level_hpa": 988.4, "below_surroundings_hpa": 14.1, "time": "2024-05-25T23:11:00Z"},
            "wind": {"lowest_level_ms": 61.0, "ten_m_ms": 50.0}, "updraft": {"ms": 71.2, "time": "2024-05-25T23:12:00Z"},
            "vortices": [{"first": "2024-05-25T23:05:00Z", "last": "2024-05-25T23:14:00Z"}], **more}


def test_the_text_of_a_storm_is_the_fine_nests_and_says_what_it_is_not():
    storm = {"storm": "S1", "forecast": "case", "turns": "cyclonic", "maps": True, "nests": {"outer": nest(dx_m=333.3, first="2024-05-25T22:00:00Z"), "fine": nest()},
             "ended": {"at": "2024-05-26T00:15:00Z", "why": "no rotation was left"}}
    text = hunt_maps.words(storm)
    assert text.startswith("S1 of case, 25 May 2024 22:00 to 26 May 00:15 UTC (2 h 15 min), turning cyclonically\n")
    assert "in the 111 m run: very strong, 0.31 /s (1 km mean 0.08) at 23:10 UTC, 4 km S of Bowie, Texas (33.51S 150.80E)." in text
    assert "lasted 5 minutes or more: 1; the longest 9 min." in text
    assert "Lowest pressure in the storm 988 mb at sea level, 14 below the 10 km around it, at 23:11 UTC." in text and "61 m/s (136 mph) at the lowest level (20 m above the ground), 50 m/s (112 mph) at 10 m." in text
    assert "The nest ended at 00:15 UTC: no rotation was left." in text
    assert text.rstrip().endswith("has other vortices.") and "not a forecast that a tornado happens" in text
    # The maps show the vortices that turn against the storm too: a stronger one is told, a weaker one is not.
    against = lambda raw, mean: hunt_maps.words({**storm, "nests": {"fine": nest(rotation_other_way={**nest()["rotation"], "raw_per_s": raw, "mean_1km_per_s": mean, "time": "2024-05-25T23:20:00Z"})}})
    assert "ground that turned with the storm in the 111 m run: very strong, 0.31 /s" in against(0.45, 0.07) and "turned the other way: very strong, 0.45 /s (1 km mean 0.07) at 23:20 UTC" in against(0.45, 0.07)
    assert "other way" not in against(0.30, 0.07) and "with the storm" not in against(0.30, 0.07)


def test_the_text_holds_with_what_is_missing():
    bare = {"storm": "S2", "forecast": "case", "nests": {"outer": nest(vortices=[], wind={}, updraft={}, pressure={}, dx_m=333.3)}}
    assert "in the 333 m run" in hunt_maps.words(bare) and "more: 0." in hunt_maps.words(bare)
    assert "no output that can be read" in hunt_maps.words({"storm": "S2", "forecast": "case", "nests": {}})


def test_the_page_stands_alone_and_shows_what_is_there(tmp_path, renderer):
    hunt = tmp_path / "hunt-case"
    storm = hunt / "S1"
    hunt.mkdir()
    (hunt / "storms.json").write_text(json.dumps({**STORMS, "forecast": {"name": "a </script><b>name"}}))
    (hunt / "plan.json").write_text(json.dumps(PLAN))
    hunt_maps.draw(storm, "outer", outputs(storm / "outer", 2, ["22_00_00", "22_05_00"]))
    hunt_maps.draw(storm, "fine", outputs(storm / "fine", 3, ["22_45_00"]))
    text = (hunt / "index.html").read_text(encoding="utf-8")
    assert "{{" not in text
    assert text.count("</script>") == 2 and "<b>name" not in text.split("<body>")[0]
    assert not re.search(r"(src|href)=[\"']?https?:|@import|fetch\(|XMLHttp", text)
    facts = json.loads(re.search(r'type="application/json">(.*)</script>\n', text)[1])
    assert facts["title"] == "Storms in Texas, 25 May 2024 (a </script><b>name)"
    shown = facts["storms"][0]
    assert shown["id"] == "S1" and shown["running"] == "running" and [n["spacing"] for n in shown["nests"]] == ["111 m", "333 m"]
    assert shown["peak"] == "2024-05-25T22:10:00Z"
    wind = next(p for p in shown["nests"][1]["products"] if p["id"] == "lowest_level_wind")
    assert wind["at"] == ["2024-05-25T22:00:00Z", "2024-05-25T22:05:00Z"]
    # Every picture the page asks for is a file.
    for one in shown["nests"]:
        for product in one["products"]:
            for time in product["at"]:
                stem = time[:-1].replace("-", "").replace(":", "").replace("T", "_")
                assert (hunt / one["folder"] / product["id"] / time[:10] / f"{stem}.png").is_file()
    (storm / "maps" / "d02-1km" / "storm_uh_2to5km" / "2024-05-25").mkdir(parents=True)
    (storm / "maps" / "d02-1km" / "storm_uh_2to5km" / "2024-05-25" / "20240525_220000.png").write_bytes(b"x")
    assert hunt_maps._shown(storm)[-1]["spacing"] == "1 km"
    # S3 is no storm for a nest: counted, not named.
    assert [s["id"] for s in facts["storms"]] == ["S1", "S2"] and facts["more"] == 1


def test_results_without_a_record_of_the_storm_are_missing_not_an_error(tmp_path):
    (tmp_path / "S1").mkdir()
    assert hunt_maps.results(tmp_path / "S1") == {"missing": 1}


def test_results_write_the_text_the_swaths_and_the_films_once(tmp_path, renderer, monkeypatch):
    storm, calls = tmp_path / "hunt-case" / "S1", []
    hunt_maps.draw(storm, "fine", outputs(storm / "fine", 3, ["22_45_00", "22_46_00", "22_47_00"]))
    (storm / "swaths-fine.nc").write_bytes(b"x")
    (storm / "storm.json").write_text(json.dumps({"storm": "S1", "forecast": "case", "maps": True, "nests": {"fine": nest(last="2024-05-25T22:47:00Z")}}))

    def program(options, log):
        options = [str(option) for option in options]
        calls.append(options)
        Path(options[options.index("--film" if "--film" in options else "--out") + 1]).write_bytes(b"x")
        return 0

    monkeypatch.setattr(hunt_maps, "_map", program)
    assert hunt_maps.results(storm) == {"missing": 0}
    assert "Maps: maps/d03-111m," in (storm / "storm.txt").read_text(encoding="utf-8")
    assert len(calls) == len(hunt_maps.SWATHS) + len(hunt_maps.PRODUCTS)
    assert (storm / "films" / "d03-111m-lowest_level_wind.gif").is_file()
    assert (storm / "maps" / "d03-111m" / "swath_wind" / "2024-05-25" / "20240525_224700.png").is_file()
    page = (storm.parent / "index.html").read_text(encoding="utf-8")
    # It opens where the nest itself rotated most.
    assert "Track of the wind" in page and '"peak": "2024-05-25T23:10:00Z"' in page
    assert (storm.parent / "README.txt").read_text(encoding="utf-8").count("\nS1/              one folder") == 1
    hunt_maps.results(storm)
    assert len(calls) == len(hunt_maps.SWATHS) + len(hunt_maps.PRODUCTS)
    # A program that fails: the count says it, and nothing half made stays.
    os.utime(storm / "swaths-fine.nc", (4e9, 4e9))
    monkeypatch.setattr(hunt_maps, "_map", lambda options, log: 1)
    assert hunt_maps.results(storm)["missing"] == len(hunt_maps.SWATHS)
    # A map drawn again makes its film anew, whichever time it is of.
    os.utime(next((storm / "maps" / "d03-111m" / "lowest_level_wind").glob("*/*_224500.png")), (4e9, 4e9))
    assert hunt_maps.results(storm)["missing"] == len(hunt_maps.SWATHS) + 1


def test_the_overview_draws_the_box_where_the_engine_keeps_it():
    grid = {"nx": 320, "ny": 256, "dx_m": 1000.0, "middle": [34.0, -100.8]}
    top = lambda box: (max(corner[0] for corner in box) - 34.0) * 111.2
    near = [34.0 + 100 / 111.2, -100.8]     # 28 km from the northern edge
    assert top(hunt_maps._box(near, 0.0, -13.0, 120.0)) == pytest.approx(147, abs=1)
    assert top(hunt_maps._box(near, 0.0, -13.0, 120.0, grid)) == pytest.approx(128 - 12, abs=1)
    for lon, middle in ((-100.8, -100.8), (-179.9, 179.8)):     # also where the grid lies across 180 degrees
        inside = hunt_maps._box([34.0, lon], 5.0, 5.0, 45.0, {**grid, "middle": [34.0, middle]})
        assert sum(inside, []) == pytest.approx(sum(hunt_maps._box([34.0, lon], 5.0, 5.0, 45.0), []))


def test_two_names_do_not_lie_on_each_other_in_the_overview():
    grid = {"nx": 360, "dx_m": 1000.0}      # names 18 km apart at least
    way = [[41.0, -95.0], [41.2, -94.5], [41.4, -94.0]]
    there = [{"lat": 41.45, "lon": -94.05}]
    assert hunt_maps._free(way, [], grid) == way[-1]
    assert hunt_maps._free(way, there, grid) == way[0]
    assert hunt_maps._free(way, there + [{"lat": 41.0, "lon": -95.1}], grid) == way[1]
    assert hunt_maps._free(way, there, {}) == way[-1]
