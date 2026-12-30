"""An experiment TOML saved by a Windows editor or PowerShell.

Notepad and PowerShell 5.1 put a byte order mark in front of UTF-8 text.
Some readers of one configuration took it and some stopped with "Invalid
statement (at line 1, column 1)".  Every reader takes it now, through
gpuwm.config_authority, and another encoding is refused with the next step.
"""

import hashlib
import json
import pickle
import re
from pathlib import Path

import pytest

from gpuwm.config_authority import (
    ConfigEncodingError, config_text, read_config_authority,
    read_config_tables, read_config_text)

CONFIGS = Path(__file__).parents[1] / "configs"
MARK = b"\xef\xbb\xbf"
MIX = {"choices": {"microphysics": "p3-mp50"}}
COMPANIONS = (".namelist.wps", ".namelist.input", ".stock.namelist.input",
              ".d01-target.json")


def _pair(tmp_path, stem):
    """The demo ``stem`` in two folders, plain and with a byte order mark."""

    out = []
    for name, mark in (("plain", b""), ("marked", MARK)):
        folder = tmp_path / name
        folder.mkdir()
        for rest in COMPANIONS:
            if (CONFIGS / (stem + rest)).is_file():
                (folder / ("case" + rest)).write_bytes(
                    (CONFIGS / (stem + rest)).read_bytes())
        path = folder / "case.toml"
        path.write_bytes(mark + (CONFIGS / f"{stem}.toml").read_bytes())
        out.append(path)
    return out


def _detached(path):
    from gpuwm.da.forecast_heating import detach_table_from_config
    return detach_table_from_config(path)[1]


def _readers():
    from gpuwm import (
        checkpoint_routes, config, era5_direct, experiment, forecast_clock,
        go_handoff, offline_edge, output_formats, physics_catalog,
        source_availability, stream, toml_document)
    from gpuwm.core import preflight
    from gpuwm.ensemble import door
    from gpuwm.hydro import runtime as hydro
    from gpuwm.ingest import soil_downscale
    return {
        "load_experiment": lambda p: experiment.load_experiment(p).run_seconds,
        "is_experiment_toml": experiment.is_experiment_toml,
        "history": config.load_history_selection,
        "devices": config.load_device_options,
        "tiles": config.load_streaming_options,
        "case_data": preflight.config_declares_case_data,
        "forcing source": lambda p: preflight.payload_forcing_source(p.read_bytes()),
        "forcing schedule": lambda p: preflight.config_forcing_schedule(
            p, experiment.load_experiment(p)),
        "run_seconds": forecast_clock.config_run_seconds,
        "checkpoints": checkpoint_routes.config_has_case_data,
        "cadence": source_availability._config_cadence,
        "soil texture": soil_downscale.declared_soil_texture_downscale,
        "hydro line": hydro.check_line,
        "ensemble": lambda p: door.request_for_payload(p.read_bytes()),
        "radar heating": _detached,
        "unreadable": toml_document.why_unreadable,
        "mix": lambda p: physics_catalog.apply_to_experiment(
            read_config_text(p), MIX),
    }


@pytest.mark.parametrize("stem", ["hrrr_native_quick_demo", "gfs_12km_quickstart"])
def test_every_reader_takes_a_byte_order_mark(tmp_path, stem):
    plain, marked = _pair(tmp_path, stem)
    assert read_config_tables(marked) == read_config_tables(plain)
    for name, read in _readers().items():
        def ask(path):
            return repr(read(path)).replace(str(path.parent), "")
        assert ask(marked) == ask(plain), name


def test_the_go_plan_of_a_marked_configuration_is_the_plain_files(tmp_path):
    from gpuwm.go_cli import plan_from_config

    plans = []
    for path in _pair(tmp_path, "gfs_12km_quickstart"):
        plan = plan_from_config(path, outdir=path.parent / "out",
                                run_stamp=False)
        text = json.dumps(plan, default=str, sort_keys=True).replace(
            str(path.parent), "").replace(
                hashlib.sha256(path.read_bytes()).hexdigest(), "SHA")
        # The clock the plan was made at is not part of the comparison.
        plans.append(re.sub(r"\d\d:\d\d:\d\d\.\d+", "NOW", text))
    assert plans[0] == plans[1]


def test_the_run_manifest_of_a_marked_configuration_is_the_plain_files(tmp_path):
    """A plan's manifest is written before any work: it stopped the run."""
    from gpuwm.runplan import PLAN_SCHEMA, build_plan, write_manifest

    said = []
    for path in _pair(tmp_path, "hrrr_native_quick_demo"):
        plan = build_plan(
            {"schema": PLAN_SCHEMA, "name": "marked", "route": "experiment",
             "config": {"path": str(path)},
             "output_root": str(path.parent / "run")},
            source="test plan", base_dir=path.parent, sha256="a" * 64)
        written = json.loads(write_manifest(
            plan, run_dir=path.parent, events_path=path.parent / "events.jsonl",
            run_id="r", started_at_utc="2026-01-01T00:00:00Z").read_text())
        assert "unresolved" not in written["physics"]
        said.append((written["physics"], written.get("smoke_off")))
    assert said[0] == said[1]


def test_the_launchpad_opens_a_marked_configuration(tmp_path):
    from gpuwm.launchpad_api import inspect_text

    plain, marked = (inspect_text(path.read_text(encoding="utf-8"), path)
                     for path in _pair(tmp_path, "hrrr_native_quick_demo"))
    assert marked["document"] == plain["document"]


def test_the_digest_stays_the_files_own(tmp_path):
    _, marked = _pair(tmp_path, "gfs_12km_quickstart")
    authority = read_config_authority(marked)
    assert authority.payload == marked.read_bytes()
    assert authority.sha256 == hashlib.sha256(marked.read_bytes()).hexdigest()


@pytest.mark.parametrize("encoding, said", [
    ("cp1252", "line 2 holds the byte 0xE9"), ("utf-16", "UTF-16")])
def test_another_encoding_is_refused_with_the_next_step(tmp_path, encoding, said):
    from gpuwm.toml_document import why_unreadable

    path = tmp_path / "case.toml"
    path.write_text('[experiment]\nname = "M\u00e9xico"\n', encoding=encoding)
    for read in (read_config_authority, read_config_tables):
        with pytest.raises(ConfigEncodingError) as caught:
            read(path)
        text = str(caught.value)
        assert str(path) in text and said in text and "save it again as UTF-8" in text
        assert str(pickle.loads(pickle.dumps(caught.value))) == text
    assert why_unreadable(path) == text


def test_text_keeps_what_follows_the_mark():
    assert config_text(MARK + b"a = 1\r\n") == "a = 1\r\n"


def _wps_twins(tmp_path):
    """The HRRR demo with its WPS namelist, and the same with an accent in a
    comment as a Windows editor's ANSI encoding writes it."""

    plain, other = _pair(tmp_path, "hrrr_native_quick_demo")
    other.write_bytes(plain.read_bytes())
    wps = other.with_name("case.namelist.wps")
    wps.write_bytes(wps.read_bytes().replace(
        b"&share\n", b"&share\n ! M\xe9xico, 40\xb0N\n", 1))
    assert b"\xe9" in wps.read_bytes()
    return plain, other


def test_the_wps_namelist_beside_a_configuration_may_be_latin1(tmp_path):
    """WPS runs the file.  The import read it too, but the domain-ID line of
    the same file was read as UTF-8 alone, so the grids, the geography check,
    the HRRR route and the physics door stopped with a codec error."""
    from gpuwm.experiment import load_experiment
    from gpuwm.geog_assets import geography_for_run
    from gpuwm.hrrr_route_inputs import (
        beside_root_disagreement, route_input_paths, run_route_inputs)
    from gpuwm.native_wrf_contract import validate_wps_geometry
    from gpuwm.physics_catalog import write_experiment
    from gpuwm.static.projection import grids_from_wps_namelist

    answers = []
    for path in _wps_twins(tmp_path):
        exp = load_experiment(path)
        beside = route_input_paths(path)
        grids = grids_from_wps_namelist(beside["wps_namelist"])
        geography_for_run(path)
        validate_wps_geometry(exp, beside["wps_namelist"], source_name="HRRR")
        disagreeing = beside_root_disagreement(path, exp)
        written = write_experiment(path, path.with_name("mix.toml"), MIX)
        beside["namelist_input"].unlink()
        into = path.parent / "set"
        into.mkdir()
        made = run_route_inputs(path, exp, raw=read_config_tables(path), into=into)
        answers.append((
            [repr(vars(g)) for g in grids], disagreeing,
            [p.name for p in written], sorted(p.name for p in made.values()),
            made["namelist_input"].read_text(encoding="utf-8")))
    assert answers[0] == answers[1]
