"""A run that is carried on keeps the settings it began with (gpuwm.io.restart_continuation.keep_settings, nest_settings).

THE BREAKAGE: 3.1.4 took WRF 4.8.1's form of eight settings as its default.  A forecast begun with 3.1.2 went on with
them from its checkpoint, two halves of one forecast by two rules nobody had chosen; a chain of ``gpuwm downscale
--follow --carry-on`` ended there ("mu_relax_version: restart='wrf_480' run='wrf_481'").
"""
import copy
import dataclasses
import tomllib
from types import SimpleNamespace

import pytest

from gpuwm.config import validate_run_config
from gpuwm.core.wrf_later import MOVED_IN_3_1_4
from gpuwm.experiment import build_experiment
from gpuwm.experiment_document import render_experiment_document
from gpuwm.io import restart, restart_continuation as continuation
from test_wrf_scalar_pblmix import _tree

#: Each of the eight with a run that reads it.
READ = {"ntu_version": dict(mp_physics=56), "udm_version": dict(mp_physics=27), "wdm7_version": dict(mp_physics=26),
        "shinhong_version": dict(bl_pbl_physics=11, sf_sfclay_physics=1), "fogdes_version": dict(grav_settling=2),
        "km5_version": dict(km_opt=5, bl_pbl_physics=0), "diff_opt1_version": dict(km_opt=4, diff_opt=1), "mu_relax_version": dict(nested=True)}


@pytest.fixture(autouse=True)
def _fast(monkeypatch):
    import gpuwm.numerics
    monkeypatch.setattr(gpuwm.numerics, "is_strict", lambda: False)     # strict numerics never changes its release


def _text(nests=0, **shared):
    raw = _tree((shared.pop("bl_pbl_physics", 5),) * (1 + nests))
    raw["shared"].update({"mp_physics": 6, "scalar_pblmix": 1, **shared})
    return render_experiment_document(raw)


def _experiment(text):
    return build_experiment(tomllib.loads(text), source="case.toml")


def _named(text):
    return continuation.named_settings(tomllib.loads(text))


def _checkpoint(monkeypatch, runs, version="3.1.2", without=()):
    """A checkpoint set of ``runs`` ({grid id: RunConfig}) as ``version`` wrote it, without the keys it did not have."""
    headers = {}
    for grid_id, run in runs.items():
        config = {key: value for key, value in restart.configuration_echo(run).items() if key not in without}
        headers[f"d{grid_id:02d}.npz"] = {"producer": {"version": version}, "config": config, "domain_ids": sorted(runs)}
    monkeypatch.setattr(restart, "read_restart_header", lambda path: copy.deepcopy(headers[str(path)]))
    monkeypatch.setattr(restart, "tree_restart_members", lambda path: {grid_id: f"d{grid_id:02d}.npz" for grid_id in runs})
    return headers


def _runs(experiment, **values):
    return {domain.grid_id: dataclasses.replace(domain.run, **values) for domain in experiment.domains}


def _written(header, run):
    header = copy.deepcopy(header)
    restart._require_config_match(header["config"], run, "d01.npz", header=header)
    return header


# --- what the configuration does not name is the checkpoint's, what it names binds ---------------

def test_what_nobody_named_stays_and_a_named_setting_binds(monkeypatch):
    text = _text(cu_physics=3, cu_gf_version="gfl_873b414")
    now = _experiment(text)
    headers = _checkpoint(monkeypatch, _runs(now, mu_relax_version="wrf_480", cu_gf_version="wrf_461", ysu_version="wrf_461"))
    kept = continuation.keep_settings(now, "d01.npz", _named(text)).root.run
    assert (kept.mu_relax_version, kept.cu_gf_version) == ("wrf_480", "gfl_873b414")
    with pytest.raises(restart.RestartMismatchError, match="cu_gf_version: restart='wrf_461' run='gfl_873b414'"):
        _written(headers["d01.npz"], kept)
    # The same file without that line: the convection of the first part goes on.
    free = _text(cu_physics=3)
    kept = continuation.keep_settings(_experiment(free), "d01.npz", _named(free)).root.run
    assert kept.cu_gf_version == "wrf_461"
    _written(headers["d01.npz"], kept)


def test_a_moved_default_that_the_user_writes_is_taken_and_said(monkeypatch):
    text = _text(mu_relax_version="wrf_481")
    now = _experiment(text)
    headers = _checkpoint(monkeypatch, _runs(now, mu_relax_version="wrf_480"))
    kept = continuation.keep_settings(now, "d01.npz", _named(text))
    assert kept.root.run.mu_relax_version == "wrf_481"
    said = "\n".join(continuation.said({1: _written(headers["d01.npz"], kept.root.run)}, SimpleNamespace(
        root=SimpleNamespace(cfg=SimpleNamespace(run=kept.root.run)))))
    assert "goes on with the settings it began with (3.1.2), but for what is named below" in said
    assert "Another value from here on: mu_relax_version 'wrf_480' -> 'wrf_481'" in said


def test_auto_names_nothing_and_wrf_reference_names_its_versions():
    from gpuwm.wrf_reference import reference_generations
    named = continuation.named_settings({"shared": {"wrf_reference": "4.7.1", "time_step_sound": "auto", "km_opt": 4},
                                         "dynamics": {"epssm": {"auto": 0.1}, "diff_6th_factor": 0.1},
                                         "domain": [{"grid_id": 1}, {"grid_id": 2, "sf_urban_physics": 1}]})
    assert {"km_opt", "diff_6th_factor", *reference_generations("4.7.1")} <= named[1] and not {"epssm", "time_step_sound"} & named[1]
    assert named[2] - named[1] == {"grid_id", "sf_urban_physics"} - named[1]


@pytest.mark.parametrize("key", sorted(MOVED_IN_3_1_4))
def test_a_run_of_3_1_2_goes_on_as_it_ran_with_each_of_the_eight(monkeypatch, key):
    """The key was not there, or stood at the older form: both are the older form, and this release still runs it."""
    now = _experiment(_text(nests=1, **{k: v for k, v in READ[key].items() if k != "nested"}))
    run = now.domains[-1].run
    assert getattr(run, key) == "wrf_481"
    older = restart.ECHO_ABSENT_RUN_VALUES[key]
    validate_run_config(dataclasses.replace(run, **{key: older}))
    for without in ((), (key,)):
        _checkpoint(monkeypatch, _runs(now, **{key: older}), without=without)
        kept = continuation.keep_settings(now, "d01.npz", {1: frozenset(), 2: frozenset()})
        assert [getattr(domain.run, key) for domain in kept.domains] == [older, older]


@pytest.mark.parametrize("key, before", [("ntu_version", "wrf_471"), ("udm_version", "wrf_471"), ("shinhong_version", "wrf_461")])
def test_a_missing_key_is_an_older_checkpoint_only_where_its_scheme_ran(monkeypatch, key, before):
    """3.1.2 writes wrf_480 while the scheme runs and leaves the key out while it is off.  Missing although the scheme
    runs is an older checkpoint, of the form before that one."""
    on = _experiment(_text(**READ[key]))
    _checkpoint(monkeypatch, _runs(on, **{key: "wrf_480"}))
    assert getattr(continuation.keep_settings(on, "d01.npz", {1: frozenset()}).root.run, key) == "wrf_480"
    _checkpoint(monkeypatch, _runs(on, **{key: "wrf_480"}), "3.0.19", without=(key,))
    assert getattr(continuation.keep_settings(on, "d01.npz", {1: frozenset()}).root.run, key) == before
    off = _experiment(_text())
    _checkpoint(monkeypatch, _runs(off, **{key: "wrf_480"}), without=(key,))
    assert getattr(continuation.keep_settings(off, "d01.npz", {1: frozenset()}).root.run, key) == getattr(off.root.run, key)


def test_every_value_that_a_missing_key_stands_for_still_runs(monkeypatch):
    """A setting whose earlier form is no longer in the program would end the run at its checkpoint."""
    from gpuwm.explain import muted_warnings
    run = _experiment(_text(nests=1)).domains[-1].run
    with muted_warnings():
        for key, value in restart.ECHO_ABSENT_RUN_VALUES.items():
            if value != "auto":
                validate_run_config(dataclasses.replace(run, **{key: value}))


# --- nests ---------------------------------------------------------------------------------------

def test_a_nest_that_has_not_begun_follows_the_domain_it_stands_in(monkeypatch):
    now = _experiment(_text(nests=1))
    _checkpoint(monkeypatch, {1: dataclasses.replace(now.root.run, mu_relax_version="wrf_480")})
    kept = continuation.keep_settings(now, "d01.npz", {1: frozenset(), 2: frozenset()})
    assert [domain.run.mu_relax_version for domain in kept.domains] == ["wrf_480", "wrf_480"]


@pytest.mark.parametrize("began", [False, True])
def test_a_nest_keeps_the_rain_totals_it_began_with(monkeypatch, began):
    """No value of the forecast reads this one, so no difference in it is refused; it was a default until 3.1.3."""
    text = _text(nests=1)
    now = _experiment(text)
    runs = _runs(now, nest_accumulation_archive=not began)
    now = dataclasses.replace(now, domains=tuple(
        dataclasses.replace(domain, run=runs[domain.grid_id]) for domain in now.domains))
    _checkpoint(monkeypatch, _runs(now, nest_accumulation_archive=began))
    kept = continuation.keep_settings(now, "d01.npz", _named(text))
    assert kept.domains[-1].run.nest_accumulation_archive is began
    named = {1: frozenset(), 2: frozenset({"nest_accumulation_archive"})}
    assert continuation.keep_settings(now, "d01.npz", named).domains[-1].run.nest_accumulation_archive is not began


# --- a nest computed by itself -------------------------------------------------------------------

def test_a_nest_computed_by_itself_takes_what_neither_its_file_nor_an_option_sets(monkeypatch, tmp_path):
    run = _experiment(_text(nests=1)).domains[-1].run
    file = tmp_path / "child.toml"
    file.write_text("[grid]\nnx = 30\n\n[run]\nkm_opt = 4\n", encoding="utf-8")
    before = dataclasses.replace(run, mu_relax_version="wrf_480", diff_6th_factor=0.07)
    _checkpoint(monkeypatch, {1: before})
    values = continuation.nest_settings("d01.npz", run, file)
    assert values == {"mu_relax_version": "wrf_480", "diff_6th_factor": 0.07}
    assert continuation.nest_settings("d01.npz", run, file, leave=("diff_6th_factor",)) == {"mu_relax_version": "wrf_480"}
    # An option has set it: not at the default, and so it binds.
    given = dataclasses.replace(run, diff_6th_factor=0.09)
    assert "diff_6th_factor" not in continuation.nest_settings("d01.npz", given, file)
    file.write_text(file.read_text("utf-8") + 'mu_relax_version = "wrf_481"\n', encoding="utf-8")
    assert "mu_relax_version" not in continuation.nest_settings("d01.npz", run, file)


# --- the sentence on a prepared start ------------------------------------------------------------

def test_a_run_that_goes_on_says_nothing_of_the_newer_forms(monkeypatch, capsys):
    from gpuwm.ingest import prepared_cache
    monkeypatch.setattr(prepared_cache, "_FORMS_SAID", set())
    now = _experiment(_text())
    header = {prepared_cache.CACHE_WRITER_KEY: {"gpuwm_version": "3.1.2"}, "identity": {"domain_config": {"run": {}}}}
    _checkpoint(monkeypatch, _runs(now, mu_relax_version="wrf_480"))
    kept = continuation.keep_settings(now, "d01.npz", {1: frozenset()})
    prepared_cache.say_forms_moved_since([(header, kept.root.run)])
    assert capsys.readouterr().err == ""
    prepared_cache.say_forms_moved_since([(header, now.root.run)])      # the same folder without a checkpoint
    assert 'before mu_relax_version = "wrf_481" was the default' in capsys.readouterr().err


# --- the mixing of the aerosol numbers, a mended fault with mp_physics 28 and 29 and a setting with every other scheme ---

@pytest.mark.parametrize("mp, goes_on_with", [(8, 0), (28, 1), (29, 1)])
@pytest.mark.parametrize("door", ["configuration", "namelist", "nest by itself"])
def test_the_mixing_of_the_numbers_moves_with_input_aerosol_alone(monkeypatch, tmp_path, door, mp, goes_on_with):
    """``configuration``: go, resume, run, the nests of a run, tiles.  ``namelist``: run --wrfinput and --met-em.
    ``nest by itself``: downscale --restart and --follow --carry-on."""
    text = _text(mp_physics=mp)
    now = _experiment(text)
    assert now.root.run.scalar_pblmix == 1
    headers = _checkpoint(monkeypatch, _runs(now, scalar_pblmix=0))
    if door == "configuration":
        kept = continuation.keep_settings(now, "d01.npz", {1: _named(text)[1] - {"scalar_pblmix"}}).root.run
    elif door == "namelist":
        from gpuwm.wrfinput_door import WrfinputRun, keep_checkpoint_settings
        namelist = tmp_path / "namelist.input"
        namelist.write_text(f"&physics\n mp_physics = {mp},\n/\n&domains\n max_dom = 1,\n/\n", encoding="utf-8")
        report = SimpleNamespace(defaults_applied=(SimpleNamespace(key="scalar_pblmix"),), namelist_defaults=())
        kept = keep_checkpoint_settings(WrfinputRun(
            directory=tmp_path, namelist_input=namelist, wrfinput_paths={}, wrfbdy_path=None, metadata={}, coverage=None,
            experiment=now, toml_text=text, substitution_report=report, wps_namelist_text=""), "d01.npz").experiment.root.run
    else:
        file = tmp_path / "child.toml"
        # The file of a child begun before says 0, and reading it settles it as WRF does.
        file.write_text(f"[grid]\nnx = 30\n\n[run]\nmp_physics = {mp}\nscalar_pblmix = 0\n", encoding="utf-8")
        from gpuwm.scheme_settings import wrf_scalar_pblmix
        run = now.root.run
        run = dataclasses.replace(run, scalar_pblmix=wrf_scalar_pblmix({**dataclasses.asdict(run), "scalar_pblmix": 0})[0])
        kept = dataclasses.replace(run, **continuation.nest_settings("d01.npz", run, file))
    assert kept.scalar_pblmix == goes_on_with
    header = _written(headers["d01.npz"], kept)      # taken, never refused, and said where it moved
    said = header.get(continuation.SETTLED_KEY, [])
    assert len(said) == goes_on_with and all("scalar_pblmix runs as 1 (the checkpoint ran 0)" in line for line in said)
    assert not header.get(continuation.MOVED_DEFAULTS_KEY)
