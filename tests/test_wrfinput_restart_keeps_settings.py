"""``gpuwm run --wrfinput DIR --restart`` goes on with what its checkpoint ran where namelist.input names nothing.

THE BREAKAGE: 3.1.2 read the files gpuwm itself exports as WRF 4.6.1's and ran that release's schemes; 3.1.4 runs its own
on them, and every such run was refused at its checkpoint over four settings that its user had written nowhere and, with
a namelist and no TOML, could not go and set.
"""
import copy
import dataclasses
from types import SimpleNamespace

import pytest

from gpuwm.experiment import build_experiment
from gpuwm.experiment_document import render_experiment_document
from gpuwm.io import restart, restart_continuation
from gpuwm.wrfinput_door import WrfinputRun, keep_checkpoint_settings
from test_wrf_scalar_pblmix import CLIMATOLOGY, _tree

#: What 3.1.2 ran on such files, beside what this release runs.
BEFORE = {"cu_gf_version": "wrf_461", "ruc_soilprop": "wrf_461", "solar_generation": "wrf_461", "bl_mynn_mixaerosols": 0}
NAMELIST = "&physics\n mp_physics = 28,\n bl_pbl_physics = 5,\n{more}/\n&domains\n max_dom = 1,\n/\n"


@pytest.fixture(autouse=True)
def _fast(monkeypatch):
    import gpuwm.numerics
    monkeypatch.setattr(gpuwm.numerics, "is_strict", lambda: False)


def _run(tmp_path, *, more="", nests=0, **shared):
    raw = _tree((shared.pop("bl_pbl_physics", 5),) * (1 + nests), scalar_pblmix=0)
    raw["shared"].update({**dict(mp_physics=28, sf_sfclay_physics=5, sf_surface_physics=3, num_soil_layers=9, cu_physics=3,
                                 bl_mynn_mixaerosols=1), **shared})
    raw["shared"] = {key: value for key, value in raw["shared"].items() if value is not None}
    text = render_experiment_document(raw)
    path = tmp_path / "namelist.input"
    path.write_text(NAMELIST.format(more=more), encoding="utf-8")
    applied = tuple(SimpleNamespace(key=key) for key in ("bl_mynn_mixaerosols", "mp28 aerosol initial state", "diff_6th_factor"))
    import tomllib
    return WrfinputRun(directory=tmp_path, namelist_input=path, wrfinput_paths={1: tmp_path / "wrfinput_d01"},
                       wrfbdy_path=tmp_path / "wrfbdy_d01", metadata={}, coverage=None,
                       experiment=build_experiment(tomllib.loads(text), source="wrfinput"), toml_text=text,
                       substitution_report=SimpleNamespace(defaults_applied=applied, namelist_defaults=()), wps_namelist_text="")


def _checkpoint(monkeypatch, runs, version):
    """A checkpoint set of ``runs`` ({grid id: RunConfig}), as its headers say it."""
    headers = {f"d{gid:02d}.npz": {"producer": {"version": version}, "domain_ids": sorted(runs),
                                   "config": restart.configuration_echo(run)} for gid, run in runs.items()}
    monkeypatch.setattr(restart, "read_restart_header", lambda path: copy.deepcopy(headers[str(path)]))
    monkeypatch.setattr(restart, "tree_restart_members", lambda path: {gid: f"d{gid:02d}.npz" for gid in runs})
    return headers


def _reads(headers, run):
    for number, domain in enumerate(run.experiment.domains, 1):
        header = copy.deepcopy(headers[f"d{number:02d}.npz"])
        restart._require_config_match(header["config"], domain.run, "checkpoint", header=header)


def test_what_the_namelist_does_not_name_stays(tmp_path, monkeypatch, capsys):
    run = _run(tmp_path)
    now = run.experiment.root.run
    assert all(getattr(now, key) != value for key, value in BEFORE.items())
    headers = _checkpoint(monkeypatch, {1: dataclasses.replace(now, **BEFORE, mu_relax_version="wrf_480", scalar_pblmix=1)}, "3.1.2")
    with pytest.raises(restart.RestartMismatchError, match="cu_gf_version"):
        _reads(headers, run)
    capsys.readouterr()
    kept = keep_checkpoint_settings(run, "d01.npz")
    for key, value in {**BEFORE, "mu_relax_version": "wrf_480"}.items():
        assert getattr(kept.experiment.root.run, key) == value
    assert "goes on with" not in "".join(capsys.readouterr())      # said once, where the checkpoint is read
    _reads(headers, kept)

    # Its own next checkpoint is this release's, and goes on the same way, to the same configuration.
    headers = _checkpoint(monkeypatch, {1: kept.experiment.root.run}, restart_continuation._this_version())
    again = keep_checkpoint_settings(run, "d01.npz")
    assert again.toml_text == kept.toml_text and again.experiment == kept.experiment
    _reads(headers, again)


@pytest.mark.parametrize("more, stated", [(" cu_gf_version = 'gfl_873b414',\n", ()), ("", ("cu_gf_version",))])
def test_what_the_user_names_is_refused_by_name_with_the_way_out(tmp_path, monkeypatch, more, stated):
    run = _run(tmp_path, more=more)
    headers = _checkpoint(monkeypatch, {1: dataclasses.replace(run.experiment.root.run, **BEFORE, scalar_pblmix=1)}, "3.1.2")
    kept = keep_checkpoint_settings(run, "d01.npz", stated=stated)
    assert kept.experiment.root.run.solar_generation == "wrf_461"
    with pytest.raises(restart.RestartMismatchError) as refused:
        _reads(headers, kept)
    assert refused.value.differing == {"cu_gf_version": "wrf_461"}
    restart_continuation.add_way_out(refused.value, headers["d01.npz"])
    assert "Set what is named above back" in str(refused.value) and "finish the run with gpuwm 3.1.2" in str(refused.value)


def test_a_setting_of_one_nest_stays_on_that_nest(tmp_path, monkeypatch):
    run = _run(tmp_path, nests=1)
    one, two = (domain.run for domain in run.experiment.domains)
    headers = _checkpoint(monkeypatch, {1: dataclasses.replace(one, **BEFORE, scalar_pblmix=1),
                                        2: dataclasses.replace(two, **BEFORE, scalar_pblmix=1, diff_6th_factor=0.07)}, "3.1.2")
    kept = keep_checkpoint_settings(run, "d01.npz")
    assert [domain.run.diff_6th_factor for domain in kept.experiment.domains] == [one.diff_6th_factor, 0.07]
    assert [domain.run.bl_mynn_mixaerosols for domain in kept.experiment.domains] == [0, 0]
    _reads(headers, kept)


def test_an_equal_checkpoint_changes_nothing(tmp_path, monkeypatch):
    run = _run(tmp_path)
    _checkpoint(monkeypatch, {1: run.experiment.root.run}, "3.1.3")
    assert keep_checkpoint_settings(run, "d01.npz") is run
    monkeypatch.setattr(restart, "tree_restart_members", lambda path: (_ for _ in ()).throw(OSError("gone")))
    assert keep_checkpoint_settings(run, "gone.npz") is run       # the restore names what is wrong with it


def test_a_run_from_met_em_files_keeps_them_too(tmp_path, monkeypatch):
    """It has no report of what the door filled in; what its written configuration does not name is this release's default."""
    run = dataclasses.replace(_run(tmp_path), substitution_report=None)
    now = run.experiment.root.run
    headers = _checkpoint(monkeypatch, {1: dataclasses.replace(now, mu_relax_version="wrf_480", scalar_pblmix=1)}, "3.1.3")
    kept = keep_checkpoint_settings(run, "d01.npz")
    assert kept.experiment.root.run.mu_relax_version == "wrf_480"
    _reads(headers, kept)


@pytest.mark.parametrize("mp_physics, runs", [(28, 1), (29, 1), (8, 0), (10, 0), (16, 0)])
def test_the_numbers_are_mixed_as_wrf_does_with_aerosol_from_the_input_only(tmp_path, monkeypatch, mp_physics, runs):
    """scalar_pblmix 0 becomes 1 for mp_physics 28 and 29, a mended fault; any other scheme keeps the 0 it ran."""
    run = _run(tmp_path, mp_physics=mp_physics, bl_pbl_physics=1, sf_sfclay_physics=1, bl_mynn_mixaerosols=0,
               **({} if runs else dict.fromkeys(CLIMATOLOGY)))
    now = run.experiment.root.run
    assert now.scalar_pblmix == runs
    headers = _checkpoint(monkeypatch, {1: dataclasses.replace(now, mu_relax_version="wrf_480", scalar_pblmix=0)}, "3.1.2")
    kept = keep_checkpoint_settings(run, "d01.npz")
    assert (kept.experiment.root.run.scalar_pblmix, kept.experiment.root.run.mu_relax_version) == (runs, "wrf_480")
    header = copy.deepcopy(headers["d01.npz"])
    restart._require_config_match(header["config"], kept.experiment.root.run, "checkpoint", header=header)
    said = header.get(restart_continuation.SETTLED_KEY, [])
    assert len(said) == runs and all("scalar_pblmix runs as 1 (the checkpoint ran 0)" in line for line in said)
