"""One record of what a step moves serves every spacing, size and level count at which the same code runs."""
import dataclasses
import pathlib
import re

import pytest

import gpuwm
from tests.test_recorded_transfers import _cfg
from tilestream import step_record as sr

#: What the comparisons of a grid spacing in each file of the engine decide, and how many there are.
#: "answer": which code runs; step_record.suite_key asks it.  "column": numbers inside a column that every spacing works
#: through.  "check": a value or a shape that is refused.  "clock": a step length.  "other": not a grid spacing.
PLACES = {
    "hail.py": ("answer", 1), "les_fast.py": ("answer", 5), "kernels/mskf.cu": ("answer", 3),
    "ntiedtke.py": ("column", 1), "kernels/ntiedtke.cu": ("column", 2), "gfl_873b414.py": ("column", 5),
    "lightning.py": ("other", 1),      # the width of the domain: how storm cells are counted, from the same fields
    "adaptive_clock.py": ("answer", 2),
    "dycore.py": ("check", 1), "gsfcgce4ice.py": ("check", 1), "mynn_sfclay.py": ("check", 1), "mynn_surface.py": ("check", 1),
    "noahmp_scf.py": ("check", 1), "scalar_pack.py": ("check", 1), "sfire_coupler.py": ("check", 2), "shinhong.py": ("check", 1),
    "storm_tracking.py": ("check", 1), "kernels/nest_base.cu": ("check", 2),
    "kernels/chem_optics.cu": ("other", 2), "kernels/gfs_v17_start.cu": ("other", 1), "kernels/hail.cu": ("other", 1),
    "kernels/noahmp_groundwater_options.cuh": ("other", 2), "kernels/ntu.cu": ("other", 3), "ntu_corrections.py": ("other", 6), "kernels/sf_gfs.cu": ("other", 2),
    "kernels/wind_mav.cu": ("other", 2),
    "kernels/live_frame.cu": ("other", 1),      # a guard against dividing by zero
    "kernels/land_flux.cu": ("other", 2),      # dx is the length of a step on a line between two bounds
    "kernels/mynn_v611.cu": ("other", 1),      # an argument list, written with < and >
}
NAME = r"(?:dx|dy|dx_m|dy_m|dxkm|dx_km|DX|DY|spacing|spacing_m|deltax|deltay)"
VALUE = rf"(?:\w+\.)?{NAME}(?:\[[^\]\n]*\])?\)*"
COMPARED = re.compile(rf"(?<![\w.]){VALUE}\s*(?:<=|>=|==|!=|<|>)(?![<>])|(?:<=|>=|==|!=|(?<![-<>])[<>])\s*(?:[\w.]+\()*{VALUE}(?!\w)")


def places():
    root = pathlib.Path(gpuwm.__file__).parent / "core"
    found = {}
    for path in sorted(root.rglob("*")):
        if path.suffix not in (".py", ".cu", ".cuh", ".h", ".hpp", ".inc") or path.name in sr.NOT_A_STEP:
            continue
        for number, line in enumerate(path.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
            code = re.split(r"//|(?<!['\"])#(?!include)", line, maxsplit=1)[0]
            if COMPARED.search(code) and "ndim(" not in code and not code.lstrip().startswith(("*", '"""')):
                found.setdefault(path.relative_to(root).as_posix(), []).append(f"{number}: {line.strip()[:120]}")
    return found


def test_every_comparison_of_a_grid_spacing_is_known_to_the_key():
    """THE BREAKAGE THIS PREVENTS: a scheme that switches a part on by the spacing would run at 1 km from a record that
    was made at 12 km, where that part and its fields were off."""
    found = places()
    moved = {name: lines for name, lines in found.items() if len(lines) != PLACES.get(name, ("", 0))[1]}
    assert not moved, ("comparisons of the grid spacing came or went: answer each that chooses which code runs in "
                       f"step_record.spacing_answers, then count the file in PLACES: {moved}")
    assert found.keys() == PLACES.keys()


@pytest.mark.parametrize("change", [dict(dx=1000.0, dy=1000.0), dict(dx=2500.0, dy=2500.0), dict(nz=80), dict(nx=900, ny=700),
                                    dict(dt=5.0)])
def test_spacing_size_levels_and_step_are_not_part_of_the_key(change):
    base = _cfg(dx=3000.0, dy=3000.0)
    assert sr.suite_key(dataclasses.replace(base, **change)) == sr.suite_key(base)


def test_a_suite_on_the_storm_scale_step_can_be_recorded():
    """THE BREAKAGE THIS PREVENTS: the recording has no adaptive clock, so its small domain never took the clock's jet limit,
    and 92 of the 263 suites of the program, every nest on that step, had no record."""
    cfg = _cfg(dx=2000.0, dy=2000.0, use_adaptive_time_step=True, zadvect_implicit=1, max_time_step=24, target_hcfl=1.10, hailcast_opt=0)
    assert sr.spacing_answers(cfg)["jet_cfl"]
    small = sr.as_settled(cfg, sr.recording_config(cfg))
    assert "jet_cfl" not in sr.spacing_answers(small) and "jet_cfl" in sr.spacing_answers(cfg)


def test_the_answers_of_the_spacing_are_part_of_the_key():
    key = lambda **more: sr._digest(sr.suite_key(_cfg(**more)))
    # 24 s equals the usual 3 km cap but exceeds the 2 km cap.
    adaptive = dict(use_adaptive_time_step=True, zadvect_implicit=1,
                    max_time_step=24, target_hcfl=1.10, hailcast_opt=0)
    assert key(dx=2000.0, dy=2000.0, **adaptive) != key(dx=3000.0, dy=3000.0, **adaptive)
    assert key(dx=2000.0, dy=2000.0, **adaptive) == key(dx=2500.0, dy=2500.0, **adaptive)
    # The extra square-grid check is inside the storm-nest answer.
    from test_les_diagnostic_ccn import _storm
    moist = _storm(dx=750., dy=750., use_theta_m=1, use_adaptive_time_step=False,
                   time_step_sound=4, v_mom_adv_order=3, v_sca_adv_order=3, zadvect_implicit=0)
    assert sr.spacing_answers(moist)["large_eddy_nest_in_reach"] is True
    assert sr.spacing_answers(dataclasses.replace(moist, dy=740.))["large_eddy_nest_in_reach"] is False
    hail = dict(hailcast_opt=-1, haildt=60.0)      # its default: on from 4 km down
    assert key(dx=3000.0, dy=3000.0, **hail) != key(dx=9000.0, dy=9000.0, **hail)
    assert key(cu_physics=11, dx=30000.0, dy=30000.0) != key(cu_physics=11, dx=12000.0, dy=12000.0)
    assert key(cu_physics=11, dx=12000.0, dy=12000.0) == key(cu_physics=11, dx=5000.0, dy=5000.0)
    assert key(cu_physics=3, dx=30000.0, dy=30000.0) == key(cu_physics=3, dx=12000.0, dy=12000.0)


def test_a_record_of_other_levels_is_scaled():
    row = {"nz": 49, "carriers": {"state/thp": 4.0 * 49, "state/w": 4.0 * 50, "state/u": 4.0 * 49 * 97 / 96,
                                  "driver/smois": 36.0, "driver/tsk": 4.0}}
    deep = sr.at_levels(row, 80)["carriers"]
    assert deep["state/thp"] == 320.0 and deep["state/w"] == 324.0 and deep["driver/smois"] == 36.0 and deep["driver/tsk"] == 4.0
    assert deep["state/u"] == pytest.approx(320.0 * 97 / 96)
    assert sr.at_levels(row, 49) is row


# ------------------------------------------------------------------ the card

def _row(cfg, form, **lists):
    kinds = {k: {"unread": [], "untouched": [], "own": [], "unchanged": [], **lists} for k in sr.wanted_kinds(cfg)}
    key = sr.suite_key(cfg)
    return {"schema": sr.SCHEMA, "suite": key, "key": sr._digest(key), "program": "this", "nz": cfg.nz, "forms": [form],
            "carriers": {"state/thp": 196.0, "state/u": 196.0}, "handed": [], "kinds": kinds}


@pytest.fixture
def on(monkeypatch, tmp_path):
    from types import SimpleNamespace

    from gpuwm.core import preflight
    monkeypatch.setattr(sr, "program", lambda: "this")
    monkeypatch.setattr(sr, "PACKED", tmp_path / "packed")
    monkeypatch.setenv(sr.FOLDER_ENV, str(tmp_path / "own"))
    monkeypatch.delenv(sr.OFF_ENV, raising=False)

    def card(sm, build):
        profile = SimpleNamespace(backend="cuda", compile_platform=(sm, build))
        monkeypatch.setattr(preflight, "live_device_local_memory_profile", lambda: profile)
    return card


def test_a_card_that_runs_other_kernels_does_not_take_the_list(on):
    """THE BREAKAGE THIS PREVENTS: the fast parts open by generation and compiler, and another form of a kernel may read a
    field that the recorded one left alone."""
    cfg = _cfg()
    on("120", "13.4.92")
    sr.save(_row(cfg, sr.form(cfg)))
    assert sr.find(cfg)[0] is not None
    for card in (("89", "13.4.92"), ("86", "13.4.92"), ("120", "12.9.86")):
        on(*card)
        row, why = sr.find(cfg)
        assert row is None and "domain, cuda 120/13.4.92" in why and "/".join(card) in why
    nest = dataclasses.replace(cfg, specified=False, nested=True)
    on("120", "13.4.92")
    assert sr.find(nest)[0] is None     # a nest launches other forms of some steps than a main domain


def test_a_record_of_both_halves_serves_every_card_with_what_neither_touches(on):
    cfg = _cfg()
    for half, unread in zip(sr.EVERY_CARD, (["state/thp", "state/u"], ["state/u"])):
        sr.save(_row(cfg, f"domain, {half}", unread=unread), sr.PACKED)
        on("89", "12.9.86")
    for card in (("89", "13.4.92"), ("86", "12.9.86"), ("120", "13.4.92"), ("77", "1.2.3")):
        on(*card)
        assert sr.find(cfg)[0]["kinds"]["ordinary"]["unread"] == ["state/u"]


def test_the_small_domain_of_a_nest_is_a_nest():
    nest = _cfg(specified=False, nested=True)
    small = sr.recording_config(nest)
    assert small.nested and not small.specified and sr.recording_config(_cfg()).specified


def test_every_question_for_the_generation_of_the_card_is_one_that_a_declared_card_answers():
    """THE BREAKAGE THIS PREVENTS: tilestream.packed_records records for cards that are not there.  It answers
    ``Device().compute_capability``; an engine file that asks in another way would take the real card's launch."""
    root = pathlib.Path(gpuwm.__file__).parent / "core"
    asked = {}
    for path in root.rglob("*.py"):
        for line in path.read_text(encoding="utf-8").splitlines():
            if re.search(r"compute_capability\s*(?:==|!=|\)|$)", line) and "Device(" in line:
                asked.setdefault(path.name, []).append(line.strip())
    kinds = {name: {"Device()" in line for line in lines} for name, lines in asked.items()}
    compilers = {"mynn471_gpu.py", "mynn480_gpu.py", "device_probe.py"}      # they name the card that is there
    assert {name for name, seen in kinds.items() if False in seen} == compilers


def test_the_width_of_the_edge_zone_makes_no_suite_of_its_own():
    """``gpuwm downscale`` counts the zone in cells of the parent: 6 rows at a ratio of 3, 60 at 30."""
    wide = dict(specified=True, relax_w=True, spec_zone=1)
    narrow, other = (_cfg(relax_zone=rows, spec_bdy_width=rows + 1, relax_timescale_s=300.0 / rows, **wide) for rows in (6, 60))
    assert sr.suite_key(narrow) == sr.suite_key(other)
    assert sr.suite_key(narrow) != sr.suite_key(_cfg(relax_zone=6, spec_bdy_width=7, **wide))      # WRF's clock of the zone, in steps
    small = sr.recording_config(other)
    assert small.spec_bdy_width == small.spec_zone + small.relax_zone and 2 * small.spec_bdy_width < min(small.nx, small.ny)
    assert sr.recording_config(narrow).relax_zone == 6


def test_no_new_part_of_the_engine_asks_for_a_width_of_the_edge_zone():
    """Both that do belong to large-eddy nests, whose answers stand in the key (step_record.spacing_answers) or stop the
    recording (step_record.as_settled)."""
    root = pathlib.Path(gpuwm.__file__).parent / "core"
    asks = re.compile(r"(?:relax_zone|spec_bdy_width)\s*(?:==|!=|<=|>=|<|>)\s*\d|\d\s*(?:<=|<)\s*(?:\w+\.)?(?:relax_zone|spec_bdy_width)")
    found = {p.name for p in root.rglob("*.py") if p.name not in sr.NOT_A_STEP and asks.search(p.read_text(encoding="utf-8"))}
    assert found == {"les_fast.py", "arwen_plus.py"}


def test_a_forecast_on_a_map_and_one_without_have_lists_of_their_own():
    """A step without map factors launches other kernels; which map it is changes none."""
    keys = {n: sr._digest(sr.suite_key(_cfg(map_proj=n))) for n in (0, 1, 2, 3)}
    assert keys[1] == keys[2] == keys[3] != keys[0]
    for n in (0, 1, 3):
        assert sr.recording_config(_cfg(map_proj=n)).map_proj == n


def test_the_snow_number_of_the_edge_makes_no_suite_of_its_own():
    """THE BREAKAGE THIS PREVENTS: the records that come with the program are made with the default.  A run that names the
    other of the two, or that is carried on from a version whose default it was, found none and moved every field."""
    from gpuwm.core.nssl2_contract import SNOW_NUMBERS

    for more in ({}, dict(nssl_ccn_on=0), dict(nssl_ccn_on=0, nssl_hail_on=0)):         # 18, and what 17 and 22 are read as
        key = {word: sr.suite_key(_cfg(mp_physics=18, nssl_snow_number=word, **more)) for word in SNOW_NUMBERS}
        assert key["wrf_461"] == key["edge"]
        assert key["wrf_470"] != key["edge"]


def test_only_the_boundary_data_ask_for_the_snow_number_of_the_edge():
    """A step that asked for it would launch or read something else with "edge", and the two could not share a record."""
    root = pathlib.Path(gpuwm.__file__).parent
    asked = {(path.relative_to(root).as_posix(), place) for path in root.rglob("*.py")
             for place in re.findall(r"""snow_number_wrf470\(\w+, ["'](\w+)["']\)""", path.read_text(encoding="utf-8"))}
    assert {path for path, place in asked if place == "edge"} == {"ingest/edge_numbers.py"}
    assert {place for _, place in asked} == {"start", "edge", "nest"}
