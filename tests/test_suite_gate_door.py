"""The suite gate steps what a forecast steps: every suite goes through the door that gpuwm go, run and sim go through."""
import os

import pytest

DYNAMICS = {"ARWEN_PLUS_ADVECTION", "ARWEN_PLUS_MIXING", "ARWEN_PLUS_RK3_SLOW", "ARWEN_PLUS_ACOUSTIC", "ARWEN_PLUS_SCALARS"}


@pytest.fixture(autouse=True)
def _no_words_of_the_shell(monkeypatch):
    from gpuwm import numerics
    for name in list(os.environ):
        if name.startswith(("ARWEN_PLUS", "GPUWM_FAST_DEFAULTS", "GPUWM_FWD_SPEED", "GPUWM_WRF_EXACT")):
            monkeypatch.delenv(name)
    monkeypatch.setenv("GPUWM_NUMERICS", "fast")
    monkeypatch.setattr(numerics, "_mode", "fast")


def test_a_suite_is_the_wizards_forecast_with_its_own_words():
    from gpuwm import domain_wizard
    from tilestream import suite_gate

    for name in ("mp8", "les3", "cu1", "pbl0"):
        cfg, own = suite_gate.suite_config(name), suite_gate.settings(name)
        written = {**suite_gate.forecast_settings(), **own}
        assert {k: getattr(cfg, k) for k in written} == written
        assert (cfg.map_proj, cfg.terrain_opt, cfg.specified) == (1, 1, True)
    grid = domain_wizard._SHARED_GRID_AND_DYNAMICS
    cfg = suite_gate.suite_config("mp8")
    for key in ("h_sca_adv_order", "damp_opt", "w_damping", "zdamp", "dampcoef", "smdiv", "emdiv", "hybrid_opt"):
        assert getattr(cfg, key) == grid[key]


def test_the_door_gives_each_suite_parts_or_says_why_not():
    from tilestream import suite_gate

    before = dict(os.environ)
    for name in suite_gate.SUITES:
        with suite_gate.through_the_door(suite_gate.suite_config(name)) as door:
            assert bool(door["parts"]) != bool(door["why_not"]), (name, door)
            if name == "mp8":
                assert DYNAMICS <= set(door["parts"])
        after = {k: v for k, v in os.environ.items() if k in before or k != "KMP_DUPLICATE_LIB_OK"}
        assert after == before, name            # threadpoolctl sets that one when a suite's tables bring SciPy in
    slow = suite_gate.suite_config("mp8", dfi_opt=1)
    with suite_gate.through_the_door(slow) as door:
        assert door["parts"] == [] and "dfi_opt" in door["why_not"]


def test_the_door_says_that_strict_numerics_take_no_fused_parts(monkeypatch):
    from gpuwm import numerics
    from tilestream import suite_gate

    monkeypatch.setenv("GPUWM_NUMERICS", "strict")
    monkeypatch.setattr(numerics, "_mode", "strict")
    with suite_gate.through_the_door(suite_gate.suite_config("mp8")) as door:
        assert door["parts"] == [] and "strict numerics" in door["why_not"]


@pytest.mark.parametrize("whole, tiles", [([], []), (["ARWEN_PLUS_ACOUSTIC"], []), ([], ["ARWEN_PLUS_ACOUSTIC"])])
def test_a_suite_that_ran_without_the_parts_it_was_given_fails(monkeypatch, whole, tiles):
    from tilestream import suite_gate

    monkeypatch.setattr(suite_gate, "_run_forced", lambda name, **kw: {
        "suite": name, "equal": True, "fused": {"whole": whole, "tiles": tiles}})
    row = suite_gate.run_forced("mp8", ledger=False)
    assert not row["equal"]
    assert "ran without any of them" in row["error"]
    monkeypatch.setattr(suite_gate, "_run_forced", lambda name, **kw: {
        "suite": name, "equal": True, "fused": {"whole": ["ARWEN_PLUS_ACOUSTIC"], "tiles": ["ARWEN_PLUS_ACOUSTIC"]}})
    assert suite_gate.run_forced("mp8", ledger=False)["equal"]


@pytest.mark.gpu
def test_the_steps_of_a_suite_take_the_fused_kernels_whole_and_in_tiles(monkeypatch):
    from gpuwm.core import arwen_plus
    from tilestream import suite_gate

    row = suite_gate.run_forced("mp8")
    assert row["equal"], row
    assert DYNAMICS <= set(row["fused"]["whole"]) and DYNAMICS <= set(row["fused"]["tiles"]), row
    # The gate as it was: the parts are off where the steps ask for them, and the words are equal all the same.
    gives = suite_gate.through_the_door

    def door_without_effect(cfg):
        from contextlib import contextmanager

        @contextmanager
        def scope():
            with gives(cfg) as door:
                monkeypatch.setenv("ARWEN_PLUS", "0")
                yield door
        return scope()
    monkeypatch.setattr(suite_gate, "through_the_door", door_without_effect)
    row = suite_gate.run_forced("mp8")
    assert not row["differing"] and not row["equal"], row
    assert "ran without any of them" in row["error"]
    assert not arwen_plus.requested()


def test_a_sum_of_the_chemistrys_mass_is_judged_by_its_own_size():
    """Red before: any difference up to 1e-6 passed, so a small sum could be wrong as a whole."""
    import numpy as np

    from tilestream.suite_gate import _same
    whole = np.array([4.0e9, 3.0e-7, 0.0])
    assert _same("state/chemdiag_ledger_settled", whole, whole * (1.0 + 4e-9))
    assert not _same("state/chemdiag_ledger_settled", whole, whole * np.array([1.0, 2.0, 1.0]))
    assert not _same("state/chem_dust", whole, whole * (1.0 + 4e-9))


def test_cams_tables_are_judged_in_one_layout():
    """Red before: the two ways write the same tables by column and as planes, and the layout was called a difference."""
    import numpy as np

    from tilestream.suite_gate import _cam_as_planes, _differing
    rng, cam = np.random.default_rng(3), "checkpoint after step 5/radiation/owned/0/"
    planes = {name: rng.random((levels, 4, 6)).astype(np.float32)
              for name, levels in (("abstot_3d", 9), ("absnxt_3d", 5), ("emstot_3d", 3))}
    tiles = {**{cam + name: value for name, value in planes.items()},
             cam + "absorption_clock": np.stack([np.full((4, 6), 30.0), np.full((4, 6), 2.0)])}
    whole = {**{cam + name: value.transpose(1, 2, 0).reshape(24, -1) for name, value in planes.items()},
             cam + "absorption_clock": np.array([30.0, 2.0])}
    same, other = dict(whole), dict(whole)
    _cam_as_planes(same, tiles)
    assert not _differing(same, tiles)
    other[cam + "emstot_3d"] = other[cam + "emstot_3d"] * 2
    other[cam + "absorption_clock"] = np.array([30.0, 3.0])
    _cam_as_planes(other, tiles)
    assert _differing(other, tiles) == [cam + "absorption_clock", cam + "emstot_3d"]


@pytest.mark.parametrize("diff_opt, slope, filtered, lost", [
    (1, 0, True, False), (1, 0, False, True),       # the filter's fused form ran; it did not, and nothing says why
    (1, 1, False, False),                           # a slope limit has none along the coordinate surfaces
    (2, 0, False, True), (2, 1, False, True)])      # in real space the mixing has one either way
def test_a_recording_finds_the_mixing_that_a_forecast_would_not_lose(monkeypatch, diff_opt, slope, filtered, lost):
    """Red before: every recording with diff_opt = 1 ended with "ARWEN_PLUS_MIXING: no launch, and no reason given"."""
    from gpuwm.core import arwen_plus, coordinate_filter
    from tilestream import step_record, suite_gate

    monkeypatch.setattr(coordinate_filter, "launch", lambda *_: None)
    cfg = suite_gate.suite_config("mp8", use_theta_m=1, diff_opt=diff_opt, diff_6th_opt=2, diff_6th_slopeopt=slope)
    with suite_gate.through_the_door(cfg):
        assert arwen_plus.on("ARWEN_PLUS_MIXING", cfg)
        with step_record.ordinary_steps(cfg) as ordinary:
            if filtered:
                coordinate_filter.launch(None, cfg)
    assert any(said.startswith("ARWEN_PLUS_MIXING") for said in ordinary) is lost, ordinary
