"""The random patterns of one ordinary run (gpuwm.ensemble.run_patterns): it is one run, not an ensemble of one."""
from types import SimpleNamespace

import pytest

from gpuwm.ensemble import run_patterns, runtime_context
from gpuwm.ensemble.runtime_context import MemberOutputCapture, ensemble_scope, member_output_scope

SPPT = ("[shared]\nnz = 49\n[ensemble]\nmembers = 1\nkeep_member_files = true\n[ensemble.stochastic]\nsppt = true\n"
        "[ensemble.stochastic.skebs.psi]\nstddev = 0.4\n")


def run(**on):
    return SimpleNamespace(**{"spp_conv": 0, "spp_pbl": 0, "spp_lsm": 0, **on})


class Provider:
    sppt = skebs_psi = None

    def __init__(self):
        self.bound = []

    def bind_model(self, **given):
        self.bound.append(("model", given["member_id"], given["seed"], given["say"]))

    def bind_state(self, **given):
        self.bound.append(("state", given["member_id"], given["seed"], given["say"]))


@pytest.fixture
def config(tmp_path):
    def write(text):
        path = tmp_path / "experiment.toml"
        path.write_text(text, encoding="utf-8")
        return path
    return write


def test_a_run_without_patterns_takes_none(config):
    assert run_patterns.patterns_of([run(), None]) is None
    with run_patterns.patterns_of_the_namelist(None, config("[shared]\nnz = 49\n")) as own:
        assert own is None and run_patterns.patterns_of([run()]) is None


def test_the_switches_of_the_run_are_enough():
    """spp_conv = 1 without an ensemble table stopped at the first step: requires a member pattern before physics.compute."""
    own = run_patterns.patterns_of([run(), run(spp_conv=1, spp_lsm=1)])
    assert own.provider.sppt is None and own.sentence([run(spp_conv=1, spp_lsm=1)]).startswith(
        "note: random patterns: Grell-Freitas (spp_conv), RUC (spp_lsm). ")


def test_an_input_directory_run_takes_what_its_namelist_became(config):
    from gpuwm.ensemble.door import request_for_payload
    path = config(SPPT)
    with run_patterns.patterns_of_the_namelist(None, path) as own:
        assert run_patterns.patterns_of([run()]) is own
        assert own.provider.sppt is not None and own.provider.skebs_psi.stddev == 0.4
        assert own.sentence([run()]).startswith("note: random patterns: SPPT, SKEBS. ")
    assert run_patterns.patterns_of([run()]) is None
    # --members 1 asks for an ensemble; its session owns the patterns.
    with run_patterns.patterns_of_the_namelist(request_for_payload(path.read_bytes()), path) as own:
        assert own is None


@pytest.mark.parametrize("header, goes_on_without", [({}, True), ({"ensemble_stochastic": {"schema": 1}}, False)])
def test_a_run_begun_without_them_goes_on_as_it_began(config, monkeypatch, capsys, header, goes_on_without):
    from gpuwm.io import restart
    monkeypatch.setattr(restart, "read_restart_header", lambda path: header)
    with run_patterns.patterns_of_the_namelist(None, config(SPPT), restart="gpuwmrst_d01") as own:
        assert (own is None) is goes_on_without
    said = capsys.readouterr().out
    assert said == ("note: this run began without sppt = 1 and skebs = 1 of &stoch and goes on as it began; a new start takes "
                    "them.\n" if goes_on_without else "")


def test_the_run_binds_its_patterns_where_a_member_does(monkeypatch, capsys):
    provider = Provider()
    monkeypatch.setattr(run_patterns, "patterns_of", lambda runs: run_patterns.RunPatterns(provider)
                        if any(getattr(one, "spp_conv", 0) for one in runs) else None)
    node = SimpleNamespace(cfg=SimpleNamespace(run=run(spp_conv=1)), state=SimpleNamespace(), grid=None, clock=None)
    model = SimpleNamespace(walk_parent_first=lambda: iter([node]))
    runtime_context.bind_current_member_model(model)
    assert capsys.readouterr().out.count("random patterns") == 1
    # A nest born or moved later binds in silence, and a node without patterns is asked nothing.
    runtime_context.bind_reconstructed_member_node(node)
    runtime_context.bind_reconstructed_member_node(object())
    assert capsys.readouterr().out == ""
    from gpuwm.ensemble.seeds import member_seed
    assert provider.bound == [("model", 0, member_seed(0, 0), False), ("state", 0, member_seed(0, 0), False)]


def test_a_member_keeps_the_patterns_of_its_ensemble(monkeypatch):
    monkeypatch.setattr(run_patterns, "patterns_of", lambda runs: pytest.fail("a member asked for the patterns of a run"))
    model = SimpleNamespace(walk_parent_first=lambda: iter(()))
    with member_output_scope(MemberOutputCapture(lambda **given: None, 3)):
        runtime_context.bind_current_member_model(model)
    with ensemble_scope(object()):
        runtime_context.bind_current_member_model(model)


def test_the_tropical_cyclone_observer_leaves_the_patterns_to_the_run(monkeypatch):
    seen = []
    monkeypatch.setattr(run_patterns, "patterns_of", lambda runs: seen.append("asked"))
    with member_output_scope(MemberOutputCapture(lambda **given: None, 0, ordinary_run=True)):
        runtime_context.bind_current_member_model(SimpleNamespace(walk_parent_first=lambda: iter(())))
    assert seen == ["asked"]


@pytest.mark.parametrize("door", ["metem_forecast", "wrfinput_forecast"])
def test_both_input_doors_name_the_patterns_before_the_run_opens(door):
    import importlib
    import inspect
    text = inspect.getsource(importlib.import_module("gpuwm." + door))
    names, opens = text.index("patterns_of_the_namelist(request, written, restart=restart)"), text.rindex("run_door_tree(")
    assert text.index("with (production_run_scope(request") < names < opens
