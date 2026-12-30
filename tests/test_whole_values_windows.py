"""The settings that take a value over the whole domain, whole and in windows: the same words.

Each used to keep its domain on the card whole, and stopped it by name where it did not fit. tilestream/whole_values.py
puts the value together over all windows; here a made-up domain with prescribed sides runs sixteen steps whole and in
four and six windows, and every array is compared."""
from types import SimpleNamespace

import pytest

FARMS = ("farm-fitch", "farm-fitch480", "farm-mav", "farm-mav-jensen", "farm-legacy")


@pytest.mark.gpu
@pytest.mark.parametrize("tile", [(48, 40), (32, 40)], ids=["4 windows", "6 windows"])
@pytest.mark.parametrize("suite", ["flash1", "flash2", "flash2-dt", "shadow", "points", "together", "pbl900", "pbl900-held", *FARMS])
def test_windows_and_whole_have_the_same_words(suite, tile):
    pytest.importorskip("cupy")
    if suite == "together" or suite.startswith("farm-") and suite != "farm-legacy":
        from gpuwm.wind_inputs import table_binary
        try:
            table_binary()
        except Exception as missing:
            pytest.skip(f"no reader of turbine tables: {missing}")
    from tilestream import suite_gate
    row = suite_gate.run_forced(suite, tile=tile)
    assert row["windows"] == (4 if tile[0] == 48 else 6)
    assert row["equal"], row["differing"]


@pytest.mark.gpu
@pytest.mark.parametrize("cards", [(0, 0), (0, 1)], ids=["one card twice", "two cards"])
@pytest.mark.parametrize("suite", ["flash1", "flash2", "shadow", "points", "together", *FARMS,
                                   "smoke", "smoke-cumulus", "dust", "gocart", "cams-aq"])
def test_several_cards_share_the_windows_with_the_same_words(suite, cards):
    """Such a domain could be streamed on one card only: the value was put together out of that card's own windows."""
    cp = pytest.importorskip("cupy")
    if max(cards) >= cp.cuda.runtime.getDeviceCount():
        pytest.skip("needs two cards")
    if suite == "together" or suite.startswith("farm-") and suite != "farm-legacy":
        from gpuwm.wind_inputs import table_binary
        try:
            table_binary()
        except Exception as missing:
            pytest.skip(f"no reader of turbine tables: {missing}")
    from tilestream import suite_gate
    row = suite_gate.run_forced(suite, tile=(32, 40), cards=cards)
    assert row["windows"] == 6 and row["cards"] == list(cards)
    assert row["equal"], row["differing"]


@pytest.mark.parametrize("settings, cards", [
    (dict(lightning_option=1), (0, 1)), (dict(lightning_option=2), (0, 1)), (dict(cloud_shadow_3d=1), (0, 1)),
    (dict(wind_farm_scheme="fitch"), (0, 1)), (dict(traj_opt=1, trajectory_input="points"), (0, 1)),
    (dict(obs_nudge_opt=1), (0,))])
def test_which_settings_let_several_cards_share_the_windows(monkeypatch, settings, cards):
    from gpuwm.core import trajectory_contract
    from tilestream.cards import cards_that_share
    monkeypatch.setattr(trajectory_contract, "follows_points", lambda cfg: bool(getattr(cfg, "traj_opt", 0)))
    assert cards_that_share(SimpleNamespace(**settings), (0, 1)) == cards


def test_cards_meet_with_what_each_of_them_brought():
    """A card that fails lets the others go: they would wait 15 minutes for its part."""
    from concurrent.futures import ThreadPoolExecutor

    from tilestream.meeting import Meeting
    from tilestream.nudging_windows import MeetingAborted
    met = Meeting(3)
    with ThreadPoolExecutor(3) as cards:
        for step in range(20):
            got = [cards.submit(met.share, card, (step, card)) for card in range(3)]
            assert [each.result(10) for each in got] == [[(step, card) for card in range(3)]] * 3
        waiting = [cards.submit(met.share, card, card) for card in range(2)]
        cards.submit(met.abort).result(10)
        for each in waiting:
            with pytest.raises(MeetingAborted, match="did not come"):
                each.result(10)
        met.reset()
        assert [each.result(10) for each in [cards.submit(met.share, card, card) for card in range(3)]] == [[0, 1, 2]] * 3


def test_every_farm_of_the_gate_is_one_this_version_runs():
    """The breakage this prevents: the gate and its card tests named schemes that the program refuses by name."""
    from gpuwm.wind_table import CLOSED_SCHEMES
    from tilestream import suite_gate
    assert set(FARMS) <= set(suite_gate.SUITES)
    assert not {s.get("wind_farm_scheme") for s in suite_gate.SUITES.values()} & set(CLOSED_SCHEMES)


def test_the_plan_prices_what_the_windows_put_together():
    from gpuwm.config import RunConfig
    from tilestream import autoplan
    cfg = dict(nx=400, ny=300, nz=49, dx=3000.0, dy=3000.0, ztop=16000.0, dt=12.0, run_seconds=60.0, mp_physics=8)
    plain, shadow = (autoplan.footprint_for(RunConfig(**cfg, **more)).domain_fixed_bytes
                     for more in ({}, dict(lightning_option=1)))
    from gpuwm.core.lightning import WindowFlashes
    assert shadow - plain == WindowFlashes.card_bytes(RunConfig(**cfg, lightning_option=1), 64)


def test_windows_that_do_not_know_the_points_stop():
    """A domain built straight into host memory gave its windows no state: the run ended well and no point had moved."""
    from tilestream.whole_values import Points
    spec = SimpleNamespace(periodic_x=False, periodic_y=False)
    run = SimpleNamespace(domain_state=None)
    owner = Points(None, [spec], run)
    with pytest.raises(ValueError, match="do not know the domain's points"):
        with owner.window(0, spec, SimpleNamespace()):
            pass
    run.domain_state = SimpleNamespace()    # a domain without points
    with owner.window(0, spec, SimpleNamespace()):
        pass


@pytest.mark.parametrize("name", ("spp_conv", "spp_pbl", "spp_lsm"))
def test_a_run_with_random_patterns_records_no_list(name):
    """The breakage this prevents: such a run recorded a list, 100 to 250 s, and no step of it ever took one."""
    from gpuwm.config import RunConfig
    from tilestream.nudging_windows import leased
    from tilestream.whole_values import without_lists

    plain = RunConfig(nx=16, ny=16, nz=10, dx=3000.0, dy=3000.0, ztop=10000.0, dt=3.0, run_seconds=9.0)
    assert without_lists(plain) is None and not leased(SimpleNamespace())
    assert leased(SimpleNamespace(_ensemble_stochastic_lease=object()))
    object.__setattr__(plain, name, 1)
    assert "random patterns" in without_lists(plain)
