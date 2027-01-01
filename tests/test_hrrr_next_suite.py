"""physics_suite = "hrrr_next": what the name stands for, how a user reaches it and what refuses it by name.  No card."""
from __future__ import annotations

import re
import tomllib
import warnings
from dataclasses import replace
from pathlib import Path

import sys

import pytest

from gpuwm import named_suite
from gpuwm.config import RunConfig
from gpuwm.experiment import load_experiment
from gpuwm.named_suite import MODULE_SWITCHES, PER_DOMAIN, SUITE_KEY, SUITES, named_in_text, with_named_suite
from test_aerosol_child_price import numerics_choice_given_back  # noqa: F401
from test_child_workspace import FREE, mapped
from test_opened_nest_memory import price
from test_whole_nssl_pricing import measured_mode  # noqa: F401

ROOT = Path(__file__).resolve().parents[1]
DEMO = ROOT / "configs" / "hrrr_next_3km_demo.toml"
ORDINARY = ROOT / "configs" / "hrrr_native_3km_demo.toml"
ROWS = SUITES["hrrr_next"]


PLAIN = RunConfig(nx=60, ny=60, nz=40, dx=3000.0, dy=3000.0, ztop=20000.0, dt=15.0, run_seconds=3600.0)


def _run(path):
    return load_experiment(path).domains[0].run


def test_the_demo_file_runs_the_suite():
    run = _run(DEMO)
    assert {key: getattr(run, key) for key in ROWS} == ROWS
    assert named_suite.quick_shared_kernels(run)


def test_one_line_turns_an_ordinary_file_into_the_suite(tmp_path):
    text = ORDINARY.read_text(encoding="utf-8")
    path = tmp_path / "named.toml"
    path.write_text(text.replace("[shared]\n", f'[shared]\n{SUITE_KEY} = "hrrr_next"\n', 1), encoding="utf-8")
    with pytest.warns(UserWarning, match="mp_physics = 900 .the file: "):
        run = _run(path)
    assert {key: getattr(run, key) for key in ROWS} == ROWS


def test_the_written_file_says_one_set():
    text = named_in_text(ORDINARY.read_text(encoding="utf-8"), "hrrr_next")
    shared = tomllib.loads(text)["shared"]
    assert {key: shared[key] for key in ROWS if key not in PER_DOMAIN} == {k: v for k, v in ROWS.items() if k not in PER_DOMAIN}
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        raw = with_named_suite(tomllib.loads(text))
    assert SUITE_KEY not in raw["shared"]


def test_a_stage_the_file_switches_off_stays_off():
    raw = with_named_suite({"shared": {SUITE_KEY: "hrrr_next", "rad_shade": False}, "domain": [{"cu_physics": 3}, {}]})
    assert raw["shared"]["rad_shade"] is False and raw["shared"]["wet_hail"] is True
    assert raw["domain"] == [{"cu_physics": 3}, {"cu_physics": 0}]


def test_an_unknown_name_is_refused():
    with pytest.raises(ValueError, match="hrrr_next"):
        with_named_suite({"shared": {SUITE_KEY: "hrrr_nxt"}})


def test_ordinary_runs_carry_no_word_of_the_suite():
    """A checkpoint header and a run identity stay the ones written before the suite existed."""
    from dataclasses import asdict

    from gpuwm.core.model import restart_identity_payload
    from gpuwm.io.restart import _drop_default_off_run_keys

    values = asdict(PLAIN)
    _drop_default_off_run_keys(values)
    words = ("wet_hail", "winter_pbl", "land_flux", "rad_shade")
    assert not [key for key in values if key.startswith(words)]
    assert not [word for word in words if word in repr(restart_identity_payload(load_experiment(ORDINARY)))]


@pytest.mark.parametrize("stage", MODULE_SWITCHES)
def test_exact_numerics_refuse_the_stages_by_name(stage, monkeypatch):
    from types import SimpleNamespace

    import gpuwm.wrf_exact
    cfg = SimpleNamespace(**{stage: True})
    named_suite.refuse_exact_numerics(cfg, starting=False)
    monkeypatch.setattr("gpuwm.numerics.strict_promised", lambda: False)
    named_suite.refuse_exact_numerics(cfg)
    monkeypatch.setattr("gpuwm.numerics.strict_promised", lambda: True)
    with pytest.raises(ValueError, match=f"{stage}.*hrrr_next.*GPUWM_NUMERICS=strict"):
        named_suite.refuse_exact_numerics(cfg)
    monkeypatch.setattr(gpuwm.wrf_exact, "ENABLED", True)
    with pytest.raises(ValueError, match=f"{stage}.*hrrr_next.*GPUWM_WRF_EXACT"):
        named_suite.refuse_exact_numerics(cfg)


def test_tiles_are_refused_by_name(tmp_path):
    from gpuwm.core.streaming import StreamingRefused, cannot_run_in_tiles
    assert "physics_suite = \"hrrr_next\"" in cannot_run_in_tiles(_run(DEMO))
    assert "ruc_version" in named_suite.whole_only(replace(PLAIN, ruc_version="ruc_8c9f1a8"))
    assert cannot_run_in_tiles(PLAIN) is None and named_suite.whole_only(_run(ORDINARY)) is None
    path = tmp_path / "tiles.toml"
    text = DEMO.read_text(encoding="utf-8")
    assert "[tiles]" not in text
    path.write_text(text + "\n[tiles]\nmode = \"on\"\n", encoding="utf-8")
    with pytest.raises(StreamingRefused, match="hrrr_next.*not in tiles"):
        load_experiment(path)


@pytest.mark.parametrize("own", ({}, {"wet_hail_refl_blend": 0.5, "rad_shade_anvil_hops": 2, "winter_pbl": False}))
def test_a_namelist_alone_carries_the_whole_suite(tmp_path, own):
    """`gpuwm run --wrfinput FOLDER` has the namelist and no TOML."""
    from dataclasses import fields
    from gpuwm.experiment import build_experiment
    from gpuwm.core.preflight import radiation_scheme_ids
    from gpuwm.hrrr_route_inputs import render_namelist_input
    from gpuwm.namelist_import import import_namelists
    from gpuwm.physics_source_defaults import SUITE_RUN_FIELDS
    exp = load_experiment(DEMO)
    exp = replace(exp, domains=tuple(replace(d, run=replace(d.run, **own)) for d in exp.domains))
    path = tmp_path / "namelist.input"
    path.write_text(render_namelist_input(exp), encoding="utf-8")
    text, _ = import_namelists(DEMO.with_name("hrrr_next_3km_demo.namelist.wps"), path, request_source="hrrr")
    run, back = exp.domains[0].run, build_experiment(tomllib.loads(text), source="namelist").domains[0].run
    names = {f.name for f in fields(RunConfig) if f.name.startswith(MODULE_SWITCHES)} | set(ROWS) | set(SUITE_RUN_FIELDS)
    names -= {"ra_lw_physics", "ra_sw_physics"}     # a namelist's equal pair comes back as ra_physics
    assert radiation_scheme_ids(back) == radiation_scheme_ids(run)
    assert {key: getattr(back, key) for key in names} == {key: getattr(run, key) for key in names}


def test_the_adjoint_refuses_the_stages_by_name():
    from types import SimpleNamespace

    from gpuwm.ad.regional.suite import RefusedOption, refuse_hrrr_next_stages
    refuse_hrrr_next_stages(PLAIN)
    with pytest.raises(RefusedOption, match="winter_pbl.*no adjoint"):
        refuse_hrrr_next_stages(SimpleNamespace(winter_pbl=True))


def test_the_catalog_lists_it():
    from gpuwm.physics_catalog import catalog
    row, = catalog()["named_suites"]
    assert row["id"] == "hrrr_next" and row["experimental"] and row["settings"] == ROWS


def test_the_domain_command_refuses_two_physics_sets():
    from gpuwm.domain_wizard import physics_mix_request
    with pytest.raises(ValueError, match="one of the two"):
        physics_mix_request("{}", source="hrrr", profile=None, named_suite="hrrr_next")


def test_only_the_suite_takes_the_quick_forms():
    """The shared radiation and microphysics sources of every other run keep their text."""
    from gpuwm.core import rrtmg_lw
    from dataclasses import replace
    assert not named_suite.quick_shared_kernels(PLAIN)
    assert not named_suite.quick_shared_kernels(replace(PLAIN, mp_physics=900))
    assert named_suite.quick_shared_kernels(replace(_run(DEMO), rad_shade=False))
    assert rrtmg_lw._gpu_source(True) != rrtmg_lw._gpu_source(False)


@pytest.mark.parametrize("generation", ["almanac", "wrf_480", "wrf_461"])
def test_the_shading_has_the_sun_of_the_radiation(generation):
    """Height of the sun by the shading kernel's formula against the radiation's, over the year and the day."""
    import datetime as dt
    import math

    from gpuwm.core import rad_shade
    from gpuwm.core.rrtmg_legacy import radconst
    from gpuwm.core.solar import SOLAR_GENERATIONS, almanac_words, radiation_calendar

    row, start = SOLAR_GENERATIONS[generation], dt.datetime(2024, 1, 1, 6)

    def series(day, phase, two):
        d = 2.0 * math.pi * (day - phase) / 365.0
        return 229.18 * (0.000075 + 0.001868 * math.cos(d) - 0.032077 * math.sin(d)
                         - 0.014615 * math.cos(2.0 * d) - two * math.sin(2.0 * d))

    def height(day, xtime, gmt, declination, phase, two, lat=math.radians(35.), lon=-97.5):
        hour = float(gmt) + (xtime % 1440.0 + series(day, phase, two)) / 60.0 + lon / 15.0
        angle = math.radians(15.0 * (hour - 12.0))
        return math.degrees(math.asin(math.sin(lat) * math.sin(declination)
                                      + math.cos(lat) * math.cos(declination) * math.cos(angle)))

    worst = 0.0
    for hours in range(0, 24 * 360, 77):
        elapsed = 3600.0 * hours
        julian, xtime, gmt = radiation_calendar(start, elapsed, generation=generation)
        day, minutes = float(julian), 0.0
        if generation == "almanac":
            day, minutes = (float(v) for v in almanac_words(julian, (start + dt.timedelta(seconds=elapsed)).year))
        radiation = height(day, float(xtime) + minutes, gmt, float(radconst(day)[0]),
                           row["phase_days"], row["sin_two_coefficient"])
        words = rad_shade._sun_words(float(julian), float(xtime), start, elapsed, generation)
        shading = height(words[0], words[1], gmt, words[2], 1.0, 0.04089)
        worst = max(worst, abs(radiation - shading))
    assert worst < 1.0e-3


def test_the_check_counts_the_work_memory_of_the_suite(monkeypatch):
    """The breakage: `gpuwm check` admitted 320 x 320 x 49 on 13.4 GiB, and the run ended after three steps: the work blocks
    of TEMPO and of the suite's schemes were in no sum."""
    from types import SimpleNamespace

    from gpuwm.core import arwen_plus, mynn_v611_gpu, preflight, ruc_8c9f1a8_gpu, wet_hail
    from gpuwm.core.mynn_pbl_scratch import SLOT_STAGE_DX, SLOT_STAGE_LAYER, SLOT_ZERO_COLUMN, mynn_pbl_scratch_shapes

    def experiment(**words):
        run = dict(nx=400, ny=320, nz=49, bl_pbl_physics=5, bl_mynn_version="mynn_v611", sf_surface_physics=3,
                   ruc_version="ruc_8c9f1a8", num_soil_layers=9, wet_hail=True)
        domain = SimpleNamespace(run=SimpleNamespace(**{**run, **words}))
        return SimpleNamespace(domains=[domain, domain])

    columns, gib = 400 * 320, 1 << 30
    schemes = max(mynn_v611_gpu.least_arena_bytes(49, columns), ruc_8c9f1a8_gpu.arena_bytes(9, columns),
                  wet_hail.held_bytes(49, columns))
    assert preflight.column_suite_work_bytes(experiment().domains[0].run) == schemes > 300 << 20
    # The domains of a nest share one arena, and TEMPO's block is in it.
    monkeypatch.setattr(arwen_plus, "on", lambda part, cfg=None: part == "ARWEN_PLUS_TEMPO")
    assert preflight.column_suite_workspace_bytes(experiment(), card_free_bytes=12 * gib) == gib
    assert preflight.column_suite_workspace_bytes(experiment(), card_free_bytes=15 * gib) == 2 * gib
    assert preflight.column_suite_workspace_bytes(experiment()) > 4 * gib
    assert preflight.column_suite_workspace_bytes(
        experiment(bl_mynn_version="gsd_41", ruc_version="wrf_461", wet_hail=False)) == 0
    # The split solver's work arrays, about 6 GB on a 24 GB card, are not the 6.1.1 kernel's.
    assert set(mynn_pbl_scratch_shapes(1024, 49, bl_mynn_version="mynn_v611")) == {
        SLOT_STAGE_LAYER, SLOT_STAGE_DX, SLOT_ZERO_COLUMN}


@pytest.mark.parametrize("ladder", [("--root-dx", "3"), ("--root-dx", "1"), ("--ladder", "12-3", "--source", "gfs")])
def test_a_file_sized_for_a_card_passes_its_own_check(tmp_path, ladder):
    """The breakage: `gpuwm domain` wrote 498 x 398 x 49 for a 16 GB card and its own `gpuwm check` refused the file, for the
    allocation gate read TEMPO's work block at its widest and the run takes the block of that card."""
    import os
    import subprocess

    env = {**os.environ, "GPUWM_NUMERICS": "fast", "CUDA_VISIBLE_DEVICES": "", "GPUWM_NO_LOCAL_GPU": "1"}

    def gpuwm(*words):
        ran = subprocess.run([sys.executable, "-m", "gpuwm", *words], cwd=tmp_path, env=env, text=True, capture_output=True)
        assert ran.returncode == 0, ran.stdout[-2000:] + ran.stderr[-2000:]
        assert "REFUSED" not in ran.stdout and "GPU fit estimate: fits" in ran.stdout

    gpuwm("domain", "--point=41.4,-94.8", "--source", "hrrr", *ladder, "--cycle", "2024-05-21T18", "--hours", "6",
          "--physics-suite", "hrrr_next", "--card", "16gb", "--out", "area.toml")
    gpuwm("check", "area.toml", "--free-gib", "15.04", "--vram-gib", "16")


@pytest.mark.parametrize("nx, ny", [(528, 420), (480, 384)])
def test_a_child_on_a_16_gb_card_keeps_the_fast_steps(nx, ny, monkeypatch, capsys, measured_mode, numerics_choice_given_back):
    """The breakage: a 1 km child of 528 x 420 x 49 was priced with the work block of a 24 GB card, 20.6 GiB, and took the
    ordinary steps on a 16 GB card: 503 ms each where the fast ones take 321 and the run holds 13.7 GiB."""
    from gpuwm.core import arwen_plus

    monkeypatch.setenv("GPUWM_FAST_DEFAULTS", "1")
    monkeypatch.setenv("GPUWM_NUMERICS", "fast")
    monkeypatch.setattr(arwen_plus, "_SAID", set())
    cfg = mapped(nx=nx, ny=ny, nz=49, dx=1000., dy=1000., dt=5., use_theta_m=0, diff_opt=2, **SUITES["hrrr_next"])
    with arwen_plus.offline_child_scope():
        answer, machine = price(cfg, FREE, "off")
        assert arwen_plus.on("ARWEN_PLUS_ADVECTION", cfg) and arwen_plus.on("ARWEN_PLUS_TEMPO", cfg)
        assert "no room for their work array" not in capsys.readouterr().err
        assert (nx * ny * 49 * 1200 < answer.peak_envelope_bytes <= FREE), answer.peak_envelope_bytes


def _finished(**own):
    """The settings a finished run's checkpoint hands to gpuwm downscale."""
    from test_downscale_cli import _HRRR_SUITE, _suite_parent

    return _suite_parent(_HRRR_SUITE, **own)


NEXT = SUITES["hrrr_next"]
OTHERS = ("thompson-mp28-mynn-gsd41-mynn-ruc-rrtmg-legacy-v1", "thompson-mp8-mynn-mynn-ruc-rte-rrtmgp-v1",
          "morrison-mp10-ysu-mm5-noah-kf-rte-rrtmgp-v1", "wsm6-ysu-mm5-noah-no-radiation-v1")


@pytest.mark.parametrize("dx", [3000.0, 1000.0, 500.0, 1000.0 / 3.0])
@pytest.mark.parametrize("own", [{}, {"rad_shade": False}, {"cu_physics": 3}], ids=["whole", "a stage off", "cumulus"])
def test_the_child_of_a_run_of_the_suite_runs_the_suite(dx, own):
    """The breakage: without --physics-profile it ran Thompson and MYNN GSD 4.1 under its parent's TEMPO and MYNN 6.1.1."""
    from gpuwm.config import validate_run_config
    from gpuwm.downscale import child_physics_config

    parent = _finished(**{**NEXT, **own})
    merged, profile, basis = child_physics_config(parent, child_dx_m=dx, requested=None)
    assert profile is None and "the parent's suite hrrr_next" in basis
    assert merged == {**parent, "cu_physics": 0}
    assert ("without the parent's cu_physics = 3" in basis) == ("cu_physics" in own)
    validate_run_config(RunConfig(**merged))


@pytest.mark.parametrize("named", OTHERS)
@pytest.mark.parametrize("own", [{}, {"rad_shade": False}], ids=["whole", "a stage off"])
def test_the_child_of_a_run_of_the_suite_runs_another_profile_by_name(named, own):
    """The breakage: the child kept the suite's bl_mynn_version, ruc_version and shadows; the second profile was refused."""
    from gpuwm.config import validate_run_config
    from gpuwm.downscale import child_physics_config
    from gpuwm.named_suite import suite_run
    from gpuwm.physics_source_defaults import authored_ruc_defaults

    merged, profile, basis = child_physics_config(_finished(**{**NEXT, **own}), child_dx_m=1000.0, requested=named)
    validate_run_config(RunConfig(**merged))
    assert profile == named and "named by --physics-profile" in basis and suite_run(merged) is None
    assert not any(merged.get(stage) for stage in MODULE_SWITCHES)
    recipe = _finished(**authored_ruc_defaults(NEXT["sf_surface_physics"]))
    under_the_recipe = child_physics_config(recipe, child_dx_m=1000.0, requested=named)[0]
    assert RunConfig(**merged) == RunConfig(**under_the_recipe)      # as a run of the HRRR recipes hands it down


def test_a_large_eddy_child_of_the_suite_says_what_it_runs_without():
    from gpuwm.config import validate_run_config
    from gpuwm.downscale import child_physics_config

    merged, _, basis = child_physics_config(_finished(**NEXT), child_dx_m=200.0, requested=None, les_below_m=250.0)
    assert merged["mp_physics"] == 900 and merged["bl_pbl_physics"] == 0
    assert "the parent's suite hrrr_next" in basis and "LES closure (PBL off" in basis
    validate_run_config(RunConfig(**merged))


@pytest.mark.parametrize("dx", [1000.0, 4000.0])
def test_the_child_of_the_hrrr_recipe_is_what_it_was(dx):
    from gpuwm.downscale import child_physics_config

    parent = _finished()
    merged, profile, basis = child_physics_config(parent, child_dx_m=dx, requested=None)
    assert "hrrr_next" not in basis
    assert (profile, "the default for a child finer than 4 km" in basis) == ((OTHERS[0], True) if dx < 4000 else (None, False))
    assert all(merged.get(key) == parent.get(key) for key in ("mp_physics", "bl_mynn_version", "ruc_version"))


def test_the_schemes_of_a_domain_work_in_one_block(monkeypatch):
    """The breakage: MYNN 6.1.1 kept 40 % of the memory that was free at the first step, beside TEMPO's block."""
    from types import SimpleNamespace

    import numpy as np

    from gpuwm.core import transient_block
    from gpuwm.core.transient_block import TransientBlock, lent

    stream = SimpleNamespace(is_capturing=lambda: False)
    monkeypatch.setitem(sys.modules, "cupy", SimpleNamespace(cuda=SimpleNamespace(get_current_stream=lambda: stream)))
    block = TransientBlock(np)
    state = SimpleNamespace(transient_block=lambda: block)
    with lent(state, "ruc_8c9f1a8", 3 << 20) as (array, size):
        assert size == 3 << 20 and array((4, 5), np.float32).shape == (4, 5)
    with lent(state, "mynn_v611", 1 << 20, 64 << 20) as (array, size):      # what is there, and no more
        assert size == 3 << 20 and array((size,), np.uint8).size == size
    assert block.capacity == 3 << 20 and block.overflow_bytes == 0 and block.active is None
    # The domains of a nest: the arena of the card.
    from gpuwm.core import column_scratch
    held = np.empty(2 << 20, np.uint8)
    monkeypatch.setattr(column_scratch, "held_bytes", lambda: held.nbytes)
    monkeypatch.setattr(column_scratch, "borrow", lambda need: held[:need])
    state._scratch_arena = object()
    with lent(state, "mynn_v611", 1 << 20, 64 << 20) as (array, size):
        first, second = array((3,), np.float32), array((3,), np.float32)
        assert size == 2 << 20 and second.ctypes.data - first.ctypes.data == transient_block.ALIGN
        with pytest.raises(ValueError, match="need more"):
            array((size,), np.uint8)


def test_every_unit_of_the_suite_is_compiled_ahead(tmp_path):
    """THE BREAKAGE THIS PREVENTS (31 Dec 2026): 'kernel pre-warm failed: child exited 1' at the start of every run of the
    suite, whose units have no source file of the name the plan gives them."""
    from gpuwm import kernel_prewarm

    def units(path):
        jobs = {label: (factory, args) for label, factory, args in kernel_prewarm.static_jobs(load_experiment(path))}
        return {label: args for label, (factory, args) in jobs.items()
                if factory is kernel_prewarm._warm_device_loader and args[0].startswith("named_suite")}

    suite = {"named_suite_mynn", "named_suite_land"}
    assert set(units(DEMO)) == suite | set(MODULE_SWITCHES)
    text = DEMO.read_text(encoding="utf-8")
    less = tmp_path / "less.toml"
    less.write_text(re.sub(r"(?m)^rad_shade\s*=\s*true", "rad_shade = false", text), encoding="utf-8")
    assert set(units(less)) == (suite | set(MODULE_SWITCHES)) - {"rad_shade"}
    assert units(ORDINARY) == {}
