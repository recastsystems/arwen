"""GFS files cut for a lower model top, given to a run with a higher one (row 130).

The defect (29 Dec 2026): a plain ``gpuwm fetch --source gfs`` takes 21
pressure levels, up to 100 hPa.  ``gpuwm go X.toml --data-dir D`` with a
50 hPa top took D's files for its own, wrote a receipt that claims 24 levels,
and stopped in the preparation: "missing required GFS field GHT at 4000 Pa".

The files are now looked at when they are taken.  Only the missing records
are asked for, the files found stay as they are, and a run that cannot fetch
them says which files lack what and which command helps.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from urllib.error import URLError

import pytest

from gpuwm import fetch, record_index
from test_fetch_gfs_records import CYCLE, _host, _object
from tools import download_gfs_native_subset as gfs_transport

FIELDS = {"gfs": ("HGT", "TMP", "RH", "UGRD", "VGRD"), "gdas": ("HGT", "TMP", "SPFH", "UGRD", "VGRD")}
NAMES = [f"gfs.t06z.pgrb2.0p25.f{hour:03d}" for hour in (0, 3)]


def _levels(path, *, source="gfs"):
    """What the Rust inventory answers, for the fake host's messages."""
    held = {}
    for name, level in re.findall(rb"f\d{3}:([A-Z]+):(\d+) mb", Path(path).read_bytes()):
        held.setdefault(name.decode(), set()).add(float(level))
    return tuple(sorted(set.intersection(*(held.get(name, set()) for name in FIELDS[source]))))


@pytest.fixture
def host(tmp_path, monkeypatch):
    asked, _whole = _host(monkeypatch)
    monkeypatch.setenv("GPUWM_FETCH_LOCK_ROOT", str(tmp_path / "locks"))
    monkeypatch.delenv("GPUWM_OFFLINE", raising=False)
    monkeypatch.setattr(fetch, "archive_only_cycle", lambda *a, **k: True)
    monkeypatch.setattr(fetch, "require_published_cycle", lambda *a, **k: None)
    monkeypatch.setattr(fetch, "gfs_object_levels", _levels)
    # No program that could ask a real host.
    monkeypatch.setattr(fetch, "select_fetch_engine", lambda *_a, **_k: fetch.FetchEngineChoice(
        engine="python", binary=None, selection="python-requested"))
    return asked


def run(out, *options, note=None):
    from gpuwm.cli import build_parser

    args = build_parser().parse_args([
        "fetch", "--source", "gfs", "--cycle", f"{CYCLE:%Y-%m-%dT%H}", "--hours", "3",
        "--cadence", "3", "--area", "30,-100,40,-90", "--out", str(out), *options])
    args.folder_note = note  # as gpuwm go starts it; None is a plain fetch
    assert fetch.fetch_main(args) == 0
    return json.loads((args.out / "fetch-manifest.json").read_text()), args.out


def content(folder):
    return {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
            for path in Path(folder).iterdir() if path.is_file()}


def moved(asked):
    """The bytes asked for by range."""
    spans = [text.split("=")[1].split("-") for _method, _url, text in asked if text]
    return sum(int(last) - int(first) + 1 for first, last in spans)


def records_between(low, high):
    """The bytes of the grib-filter's records of both hours with a level of low..high hPa."""
    fresh = fetch.gfs_record_selection("gfs", (50.0, 70.0, 100.0))["select"][0][0]
    total = 0
    for hour in (0, 3):
        for message in _object(hour)[2]:
            _hour, name, level = message[16:].split(b":", 2)
            match = re.match(rb"(\d+) mb", level)
            if match and low <= int(match.group(1)) <= high and re.fullmatch(fresh, name.decode()):
                total += len(message)
    return total


@pytest.mark.parametrize("claims", ("what it holds", "24 levels it does not hold"))
def test_a_run_takes_only_the_missing_levels_and_leaves_the_folder_alone(host, tmp_path, claims, capsys):
    fresh, whole = run(tmp_path / "fresh", "--p-top-pa", "6000")
    first, given = run(tmp_path / "D")
    assert len(first["pressure_levels_hpa"]) == 21 and len(fresh["pressure_levels_hpa"]) == 23
    if claims != "what it holds":
        # The receipt an engine with the defect left there.
        receipt = json.loads((given / "fetch-manifest.json").read_text())
        for key in ("pressure_levels_hpa", "source_top_pressure_pa", "record_selection"):
            receipt[key] = fresh[key]
        (given / "fetch-manifest.json").write_text(json.dumps(receipt))
    before = content(given)
    host.clear()
    capsys.readouterr()
    second, folder = run(given, "--p-top-pa", "6000", note=tmp_path / "note.json")
    said = capsys.readouterr().out
    assert folder.parent == given and folder.name.startswith("request-")
    assert content(given) == before
    for name in NAMES:
        assert (folder / name).read_bytes() == (whole / name).read_bytes()
        assert _levels(folder / name)[:2] == (50.0, 70.0)
        assert f"{name}: it lacks the 70 and 50 hPa levels, which this run reads" in said
    assert second["pressure_levels_hpa"] == fresh["pressure_levels_hpa"]
    assert moved(host) == records_between(50, 70) < sum((whole / name).stat().st_size for name in NAMES) / 4
    assert "only the missing ones are downloaded" in said
    # And the next run of the same request finds everything there.
    host.clear()
    again, where = run(given, "--p-top-pa", "6000", note=tmp_path / "note.json")
    assert where == folder and not moved(host)


def test_a_plain_fetch_adds_the_missing_levels_in_place(host, tmp_path):
    _fresh, whole = run(tmp_path / "fresh", "--p-top-pa", "6000")
    _first, given = run(tmp_path / "D")
    host.clear()
    second, folder = run(given, "--p-top-pa", "6000")
    assert folder == given and second["source_top_pressure_pa"] == 5000.0
    for name in NAMES:
        assert (given / name).read_bytes() == (whole / name).read_bytes()
    assert moved(host) == records_between(50, 70)


def test_files_with_more_levels_than_asked_for_serve_without_a_request(host, tmp_path):
    _first, given = run(tmp_path / "D", "--p-top-pa", "6000")
    before = content(given)
    host.clear()
    second, folder = run(given, note=tmp_path / "note.json")
    assert folder == given and not moved(host)
    assert {name: content(given)[name] for name in NAMES} == {name: before[name] for name in NAMES}
    assert len(second["pressure_levels_hpa"]) == 21


@pytest.mark.parametrize("why", ("offline", "read-only", "host"))
@pytest.mark.parametrize("asker", ("go", "fetch"))
def test_a_run_that_cannot_fetch_them_stops_with_the_files_the_levels_and_the_command(
        host, tmp_path, monkeypatch, why, asker):
    _first, given = run(tmp_path / "D")
    before = content(given)
    if why == "offline":
        monkeypatch.setenv("GPUWM_OFFLINE", "1")
    elif why == "read-only":
        monkeypatch.setattr(fetch, "_may_write", lambda folder: False)
    else:
        def gone(*_args, **_kwargs):
            raise URLError("no route to host")
        monkeypatch.setattr(record_index, "paced_urlopen", gone)
        monkeypatch.setattr(gfs_transport, "_download", gone)
        monkeypatch.setattr(fetch.fetch_endpoints, "TRANSIENT_ATTEMPTS", 1)
        monkeypatch.setattr("time.sleep", lambda _seconds: None)
    host.clear()
    with pytest.raises(ValueError) as stopped:
        run(given, "--p-top-pa", "6000", note=tmp_path / "note.json" if asker == "go" else None)
    text = str(stopped.value)
    for name in NAMES:
        assert f"{name}: the 70 and 50 hPa levels" in text
    assert re.search(r"gpuwm fetch --source gfs --cycle 2026-07-28T06 --hours 3 --cadence 3 --mode idx-subset "
                     r"--p-top-pa 6000 --area=30,-100,40,-90 --out \S*D\b", text), text
    assert text.index(NAMES[0]) < text.index(NAMES[1])
    assert {"offline": "GPUWM_OFFLINE", "read-only": "cannot be written", "host": "no route to host"}[why] in text
    assert not moved(host)
    assert {name: content(given)[name] for name in NAMES} == {name: before[name] for name in NAMES}


def test_the_command_the_message_names_helps(host, tmp_path, monkeypatch):
    import shlex

    from gpuwm.cli import build_parser

    _first, given = run(tmp_path / "D")
    monkeypatch.setenv("GPUWM_OFFLINE", "1")
    with pytest.raises(ValueError) as stopped:
        run(given, "--p-top-pa", "6000", note=tmp_path / "note.json")
    monkeypatch.delenv("GPUWM_OFFLINE")
    command = next(line for line in str(stopped.value).splitlines() if "gpuwm fetch" in line)
    args = build_parser().parse_args(shlex.split(command)[1:])
    assert fetch.fetch_main(args) == 0
    host.clear()
    _second, folder = run(given, "--p-top-pa", "6000", note=tmp_path / "note.json")
    assert folder == given and not moved(host)


def test_an_object_posted_again_is_taken_whole(host, tmp_path):
    """The records here belong to the object they were cut from, not to one posted later under its name."""
    _fresh, whole = run(tmp_path / "fresh", "--p-top-pa", "6000")
    _first, given = run(tmp_path / "D")
    receipt = json.loads((given / "fetch-manifest.json").read_text())
    for entry in receipt["files"]:
        if entry["name"] in NAMES:
            entry["object_etag"] = '"v0"'
    (given / "fetch-manifest.json").write_text(json.dumps(receipt))
    host.clear()
    _second, folder = run(given, "--p-top-pa", "6000", note=tmp_path / "note.json")
    for name in NAMES:
        assert (folder / name).read_bytes() == (whole / name).read_bytes()
    assert moved(host) >= sum((whole / name).stat().st_size for name in NAMES)


def test_an_interrupted_fetch_does_not_claim_a_file_it_did_not_reach(host, tmp_path, monkeypatch):
    _first, given = run(tmp_path / "D")
    real = record_index.download_records

    def stop_at_the_second(url, *args, **kwargs):
        if url.endswith("f003"):
            raise KeyboardInterrupt
        return real(url, *args, **kwargs)

    monkeypatch.setattr(record_index, "download_records", stop_at_the_second)
    with pytest.raises((RuntimeError, ValueError, KeyboardInterrupt)):
        run(given, "--p-top-pa", "6000", "--fetch-workers", "1")
    receipt = json.loads((given / "fetch-manifest.json").read_text())
    for entry in receipt["files"]:
        if entry["name"] in NAMES:
            assert set(receipt["pressure_levels_hpa"]) <= set(_levels(given / entry["name"])), entry["name"]


def test_levels_of_an_archive_of_another_era_are_not_held_against_its_files(tmp_path, monkeypatch):
    """A 2020 object has 10, 20, 30, 50 and 70 hPa and neither 15 nor 40; a receipt of an earlier version does not
    name the ladder that was published."""
    old = (10.0, 20.0, 30.0, 50.0, 70.0) + tuple(float(level) for level in fetch.container_subset_levels("gfs"))
    monkeypatch.setattr(fetch, "gfs_object_levels", lambda path, **_k: old)
    ask = dict(source="gfs", receipt={}, published=None)
    assert fetch.gfs_lacking_levels(tmp_path / "f", top_pressure_pa=5000.0, **ask) == []
    assert fetch.gfs_lacking_levels(tmp_path / "f", all_levels=True, **ask) == []
    assert fetch.gfs_lacking_levels(tmp_path / "f", top_pressure_pa=500.0, **ask) != []
    assert fetch.gfs_lacking_levels(tmp_path / "f", source="gfs", top_pressure_pa=5000.0,
                                    published=old) == []


def test_unreadable_headers_leave_the_word_to_the_receipt(tmp_path, monkeypatch):
    monkeypatch.setattr(fetch, "gfs_object_levels", lambda path, **_k: ())
    certified = [float(level) for level in fetch.container_subset_levels("gfs")]
    receipt = {"pressure_levels_hpa": certified, "published_pressure_levels_hpa": [50.0, 70.0, *certified]}
    assert fetch.gfs_lacking_levels(tmp_path / "f", source="gfs", top_pressure_pa=6000.0,
                                    receipt=receipt) == ["70 hPa", "50 hPa"]
    assert fetch.gfs_lacking_levels(tmp_path / "f", source="gfs", receipt=receipt) == []
    assert fetch.gfs_lacking_levels(tmp_path / "f", source="gfs", top_pressure_pa=6000.0, receipt={}) == []


def test_a_receipt_written_again_over_older_files_does_not_hide_their_missing_cloud(host, tmp_path, monkeypatch):
    """The receipt claims cloud and rain; the headers of the file have none."""
    from datetime import datetime

    code = {name: key for key, name in fetch.PROFILE_IDX_NAMES.items()}

    def rows(path):
        names = {name.decode() for name in re.findall(rb"f\d{3}:([A-Z]+):", Path(path).read_bytes())}
        # The fake object has no canopy water; a real one has had every variable since March 2021.
        return tuple(dict(zip(("discipline", "category", "parameter"), map(str, code[name])))
                     for name in names | {"CNWAT"} if name in code)

    clouds = {"CLMR", "ICMR", "RWMR", "SNMR", "GRLE"}
    today = fetch.gfs_record_selection
    _whole, fresh = run(tmp_path / "fresh")

    def without_clouds(source, levels):
        answer = today(source, levels)
        return {**answer, "select": [["|".join(sorted(set(names.split("|")) - clouds - {"CLWMR"})), at]
                                     for names, at in answer["select"]]}

    monkeypatch.setattr(fetch, "gfs_record_selection", without_clouds)
    _older, given = run(tmp_path / "D")
    monkeypatch.setattr(fetch, "gfs_record_selection", today)
    receipt = json.loads((given / "fetch-manifest.json").read_text())
    receipt["record_selection"] = json.loads((fresh / "fetch-manifest.json").read_text())["record_selection"]
    (given / "fetch-manifest.json").write_text(json.dumps(receipt))
    monkeypatch.setattr(fetch, "_gfs_header_rows", rows)
    assert fetch.gfs_lacking_fields(given / NAMES[0], source="gfs", cycle=CYCLE) == sorted(clouds)
    assert fetch.gfs_lacking_fields(given / NAMES[0], source="gfs", cycle=datetime(2020, 5, 1)) == []
    host.clear()
    _second, folder = run(given, note=tmp_path / "note.json")
    for name in NAMES:
        assert (folder / name).read_bytes() == (fresh / name).read_bytes()
    assert folder != given and moved(host) < sum((fresh / name).stat().st_size for name in NAMES)


# ---------------------------------------------------------------------------
# the other sources at the same door
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("receipt", (False, True))
def test_hrrr_files_without_some_levels_are_not_taken(tmp_path, monkeypatch, receipt):
    """Every HRRR fetch takes all hybrid levels whatever the model top, so only a file cut by hand can lack one."""
    import test_fetch_folder as hrrr
    from gpuwm.fetch_examine import examine_hrrr

    source = hrrr.Host()
    monkeypatch.setattr(hrrr.transport, "_request_bytes", source.answer)
    folder = tmp_path / "D"
    folder.mkdir()
    entry = source.backbone(cycle=hrrr.CYCLE, hour=0, kind="atmosphere", mode="idx-subset", out=folder,
                            extras=hrrr.EXTRAS)
    path = folder / entry["name"]
    ask = dict(cycle=hrrr.CYCLE, hours=(0,), extras=hrrr.EXTRAS)
    assert list(examine_hrrr(folder, **ask).usable) == [path.name]
    selectors = [s for s in hrrr.transport.atmosphere_selectors(hrrr.EXTRAS, analyzed_aerosol=False)
                 if not re.search(r":(49|50) hybrid level", s)]
    body, count = source.cut(0, "wrfnat", selectors + list(hrrr.transport.optional_surface_selectors(
        hrrr.transport.OPTIONAL_SURFACE_FIELDS)))
    assert 0 < count < entry["selected_record_count"]
    path.write_bytes(body)
    if receipt:  # one that lists the file as it was before
        (folder / "fetch-manifest.json").write_text(json.dumps({
            "schema": "gpuwm-fetch-manifest-v1", "source": "hrrr", "area": None,
            "cycle": hrrr.CYCLE.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "files": [{"name": path.name, "bytes": entry["bytes"], "sha256": "0" * 64, "records": 1}]}))
    found = examine_hrrr(folder, **ask)
    assert not found.usable and list(found.refused) == [path.name]


@pytest.mark.parametrize("source", ("rap13", "rap-native-na", "hrrr-prs", "hrrr-native", "rrfs"))
def test_the_table_sources_take_every_level_whatever_the_model_top(source, tmp_path):
    """Their selection has no level of its own to leave out: ``[0-9]+ mb`` or ``\\d+ hybrid level``."""
    from gpuwm import fetch_routes

    plan = fetch_routes.resolve_request(source, cycle=CYCLE, hours=1, out=tmp_path / "D")
    clauses = [level for obj in plan.objects if obj.record_index is not None
               for _name, level in obj.record_index["select"]
               if re.search(r"mb|hybrid", level)]
    assert clauses
    for clause in clauses:
        for level in range(1, 1100, 7) if "mb" in clause else range(1, 60):
            assert re.fullmatch(clause, f"{level} mb" if "mb" in clause else f"{level} hybrid level")


def test_a_rap_file_cut_by_hand_is_not_taken(tmp_path, monkeypatch):
    from gpuwm import fetch_adoption, fetch_routes
    from gpuwm.fetch_examine import examine_route

    class Head:
        headers = {"Content-Length": "4000", "ETag": '"abc"'}

        def __enter__(self):
            return self

        def __exit__(self, *_exc):
            return False

    monkeypatch.setattr(fetch_adoption, "_request", lambda *_a, **_k: Head())
    plan = fetch_routes.resolve_request("rap13", cycle=CYCLE, hours=1, out=tmp_path / "D")
    obj = plan.objects[0]
    path = tmp_path / "D" / obj.relpath
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(_object(0)[2][0] * 3)
    found = examine_route(tmp_path / "D", plan)
    assert not found.usable and "size" in found.refused[obj.relpath]


def test_an_era5_file_without_a_level_is_not_taken(tmp_path, monkeypatch):
    from datetime import datetime
    from types import SimpleNamespace

    from gpuwm import era5_acquisition

    when = datetime(2024, 5, 21, 18)

    def records(levels):
        return [SimpleNamespace(valid_time=when, level_type=100, level=level, grid=(1, 1), parameter=parameter)
                for level in levels for parameter in fetch.ERA5_REQUIRED_PRESSURE]

    monkeypatch.setattr(fetch, "validate_era5_files", lambda *_a, **_k: SimpleNamespace(ok=True))
    monkeypatch.setattr(fetch, "read_grib1_records",
                        lambda _path: records(fetch.ERA5_PRESSURE_LEVELS_HPA[1:]))
    with pytest.raises(ValueError, match="full requested 37 pressure levels"):
        era5_acquisition._validate(tmp_path / "era5-combined.grib", times=(when,), area=None)
