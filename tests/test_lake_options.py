"""WRF lake selectors retain defaults, domain scope and restart identity."""
import re
from dataclasses import asdict, replace

import pytest

from gpuwm.config import validate_run_config
from gpuwm.io.restart import (RestartMismatchError, _require_config_match,
                               configuration_echo)
from test_namelist_import import _import_with, _load
from test_ruc_mosaic_options import _config, _ruc_namelist


def test_lake_default_off_preserves_older_checkpoint_config():
    cfg = _config()
    old = asdict(cfg)
    for name in ("sf_lake_physics", "use_lakedepth", "lakedepth_default", "lake_min_elev"):
        old.pop(name)
    _require_config_match(old, cfg, "older-checkpoint")
    assert configuration_echo(cfg) == configuration_echo(
        replace(cfg, use_lakedepth=0, lakedepth_default=20.0))
    with pytest.raises(RestartMismatchError, match="sf_lake_physics"):
        _require_config_match(old, replace(cfg, sf_lake_physics=1), "older-checkpoint")


def test_lake_active_depth_changes_are_bound_to_restart():
    cfg = _config(sf_lake_physics=1)
    for changes in ({"use_lakedepth": 0}, {"lakedepth_default": 20.0},
                    {"lake_min_elev": 10.0}):
        with pytest.raises(RestartMismatchError, match=next(iter(changes))):
            _require_config_match(configuration_echo(cfg), replace(cfg, **changes),
                                  "lake-checkpoint")


def test_lake_namelist_scope_and_missing_tail(tmp_path):
    text, _ = _import_with(
        tmp_path, inp_filter=_ruc_namelist,
        extra_physics="sf_lake_physics = 1,\n use_lakedepth = 0, 1,\n"
                      " lakedepth_default = 20., 80.,\n")
    root, child = _load(tmp_path, text).domains
    assert (root.run.sf_lake_physics, child.run.sf_lake_physics) == (1, 0)
    assert (root.run.use_lakedepth, child.run.use_lakedepth) == (0, 1)
    assert (root.run.lakedepth_default, child.run.lakedepth_default) == (20., 80.)


def test_explicit_lake_defaults_do_not_change_imported_bytes(tmp_path):
    baseline, _ = _import_with(tmp_path, inp_filter=_ruc_namelist)
    defaults, _ = _import_with(
        tmp_path, inp_filter=_ruc_namelist,
        extra_physics="sf_lake_physics = 0, 0,\n use_lakedepth = 1, 1,\n"
                      " lakedepth_default = 50., 50.,\n")
    assert defaults == baseline


@pytest.mark.parametrize("name,value", [
    ("sf_lake_physics", True), ("sf_lake_physics", 2),
    ("use_lakedepth", True), ("use_lakedepth", -1),
    ("lakedepth_default", True), ("lakedepth_default", float("inf")),
    ("lakedepth_default", float("nan")), ("lakedepth_default", "50"),
])
def test_invalid_lake_options_are_refused(name, value):
    with pytest.raises(ValueError, match=name):
        validate_run_config(_config(**{name: value}))


@pytest.mark.parametrize("value", [0.0, -1.0])
def test_nonpositive_default_depth_selects_wrfs_reference_geometry(value):
    validate_run_config(_config(sf_lake_physics=1, use_lakedepth=0,
                                lakedepth_default=value))


def test_a_moving_nest_keeps_the_lake_model_its_file_gives_it(tmp_path, capsys):
    """Stated in its own table it was refused, and from [shared] it was put back to 0: a move brings the lake columns
    along now (gpuwm.ingest.moved_lakes)."""
    from test_noah_mosaic_doors import _RELOCATION_TABLES
    text, _ = _import_with(tmp_path, inp_filter=_ruc_namelist,
                          extra_physics="sf_lake_physics = 0, 1,\n")
    lakes = lambda exp: [d.run.sf_lake_physics for d in exp.domains]
    assert lakes(_load(tmp_path, text)) == [0, 1]
    assert lakes(_load(tmp_path, text + _RELOCATION_TABLES, name="moving-lake.toml")) == [0, 1]
    # Set for the whole tree.
    shared, tables = text.split("[[domain]]", 1)
    kept = [line for line in ("[[domain]]" + tables).splitlines()
            if not line.startswith("sf_lake_physics")]
    text = (shared.replace("sf_lake_physics = 0\n", "").replace("[shared]\n", "[shared]\nsf_lake_physics = 1\n")
            + "\n".join(kept) + "\n")
    assert lakes(_load(tmp_path, text + _RELOCATION_TABLES, name="tree-lake.toml")) == [1, 1]
    assert "lake" not in capsys.readouterr().err


def _with_a_nest_inside(text):
    """``text``'s two domains and a third one inside the second."""
    head, second = text.rsplit("[[domain]]", 1)
    inner = second
    for name, value in (("grid_id", 3), ("parent_id", 2), ("i_parent_start", 12), ("j_parent_start", 12),
                        ("nx", 30), ("ny", 30)):
        inner, count = re.subn(rf"(?m)^{name}\s*=.*$", f"{name} = {value}", inner)
        assert count == 1, name
    return f"{head}[[domain]]{second.rstrip()}\n\n[[domain]]{inner}"


def test_a_nest_inside_a_moving_nest_keeps_its_lake_model(tmp_path, capsys):
    """d03 rides along with d02 and is rebuilt on new ground at every move, with the lake model of [shared]
    (`gpuwm cyclone-setup --source hrrr --inner-nest` writes such a file)."""
    from test_noah_mosaic_doors import _RELOCATION_TABLES
    text, _ = _import_with(tmp_path, inp_filter=_ruc_namelist)
    text = _with_a_nest_inside(text)
    shared, tables = text.split("[[domain]]", 1)
    kept = "\n".join(line for line in ("[[domain]]" + tables).splitlines() if not line.startswith("sf_lake_physics"))
    shared = re.sub(r"(?m)^sf_lake_physics = \d\n", "", shared).replace("[shared]\n", "[shared]\nsf_lake_physics = 1\n")
    lakes = lambda exp: [d.run.sf_lake_physics for d in exp.domains]
    assert lakes(_load(tmp_path, shared + kept + "\n", name="still.toml")) == [1, 1, 1]
    assert lakes(_load(tmp_path, shared + kept + "\n" + _RELOCATION_TABLES, name="moving.toml")) == [1, 1, 1]
    assert "lakes" not in capsys.readouterr().err


@pytest.mark.parametrize("contained", [False, True])
def test_noah_mosaic_is_refused_in_every_nest_a_move_rebuilds(contained):
    """d03 inside the moving d02, and the d02 [relocation.containment] slides under the moving d03, are rebuilt
    without land-use tiles: both loaded, and stopped at the first Noah step after a move."""
    from types import SimpleNamespace as NS
    from gpuwm.experiment import _refuse_rebuilt_nest_noah_mosaic
    mosaic, mover = (2, 3) if contained else (3, 2)
    domains = [NS(grid_id=g, parent_id=g - 1, follow=None, spawn=None, run=NS(sf_surface_mosaic=int(g == mosaic)))
               for g in (1, 2, 3)]
    relocation = NS(enabled=True, grid_id=mover, moves=(object(),), follow=None,
                    containment=NS(grid_id=2) if contained else None)
    with pytest.raises(ValueError, match=f"grid_id = {mosaic} of .* moves.* runs Noah mosaic"):
        _refuse_rebuilt_nest_noah_mosaic(domains, relocation, "t.toml")
    relocation.enabled = False
    _refuse_rebuilt_nest_noah_mosaic(domains, relocation, "t.toml")


def _run_of_an_earlier_version(tmp_path, born=True):
    """A tree with the lake model everywhere, and the same tree as gpuwm ran it up to 3.1.3."""
    from test_noah_mosaic_doors import _RELOCATION_TABLES
    text, _ = _import_with(tmp_path, inp_filter=_ruc_namelist, extra_physics="sf_lake_physics = 1, 1,\n")
    if born:
        text += _RELOCATION_TABLES
    else:
        text = re.sub(r"(?m)^(grid_id = 2)$", r'\1\nspawn = { trigger = "time", at_s = 1800.0 }', text)
    exp = _load(tmp_path, text, name="earlier.toml")
    assert [d.run.sf_lake_physics for d in exp.domains] == [1, 1] and born is (exp.domains[1].spawn is None)
    return exp, replace(exp, domains=tuple(
        replace(d, run=replace(d.run, sf_lake_physics=0)) if d.grid_id == 2 else d for d in exp.domains))


@pytest.mark.parametrize("born", (False, True), ids=("a nest not born yet", "a moving nest"))
def test_a_run_of_an_earlier_version_goes_on_without_the_lake_model(tmp_path, monkeypatch, capsys, born):
    """Up to 3.1.3 such a nest ran without it; its checkpoint was refused under its own unchanged configuration."""
    import json
    from gpuwm.io import restart
    from gpuwm.core.model import restart_identity_payload
    from gpuwm.core.tempo import adopt_checkpoint_generation

    exp, before = _run_of_an_earlier_version(tmp_path, born)
    for ran in (before, exp):
        echo = {d.grid_id: json.loads(json.dumps(restart.configuration_echo(d.run), default=str)) for d in ran.domains}
        ids = [1, 2] if born else [1]
        identity = json.loads(json.dumps(restart_identity_payload(ran), default=str))
        monkeypatch.setattr(restart, "tree_restart_members", lambda path: {i: tmp_path / f"d{i}" for i in ids})
        monkeypatch.setattr(restart, "read_restart_header", lambda path: {
            "config": echo[2 if path.name == "d2" else 1], "domain_ids": ids,
            "experiment_fingerprint_components": {"experiment_identity": identity}})
        resumed = adopt_checkpoint_generation(exp, tmp_path / "d1")
        for d in resumed.domains:
            restart._require_config_match(echo[d.grid_id], d.run, tmp_path / f"d{d.grid_id}")
        assert restart_identity_payload(resumed) == restart_identity_payload(ran)
        assert ("NO LAKE MODEL ON d02" in capsys.readouterr().err) is (ran is before)
    assert adopt_checkpoint_generation(exp, None) is exp


def test_a_start_of_an_earlier_version_runs_without_the_lake_model(tmp_path, capsys):
    import json
    from gpuwm.ingest.moved_lakes import lakes_as_prepared

    exp, before = _run_of_an_earlier_version(tmp_path)
    for made in (before, exp):
        for d in made.domains:
            cache = tmp_path / "domains" / f"d{d.grid_id:02d}" / "prepared-cache"
            cache.mkdir(parents=True, exist_ok=True)
            (cache / "header.json").write_text(json.dumps(
                {"identity": {"domain_config": {"run": {"sf_lake_physics": d.run.sf_lake_physics}}}}), encoding="utf-8")
        assert lakes_as_prepared(exp, tmp_path) == made
        assert ("NO LAKE MODEL ON d02" in capsys.readouterr().err) is (made is before)
    assert lakes_as_prepared(exp, tmp_path / "nothing here") is exp
