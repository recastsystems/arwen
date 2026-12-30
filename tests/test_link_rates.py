"""The rates a plan weighs with are the best readings of the card in its slot, kept from run to run."""
import json

import pytest

from tilestream import autoplan, link_rates

READING = dict(h2d=24.6, d2h=15.8, h2d_pitch=23.9, d2h_pitch=17.3, h2d_seam=12., d2h_seam=4.4, duplex=24.8, device_copy=806.)


def test_a_busy_start_weighs_with_the_rates_of_a_quiet_one(tmp_path):
    path = tmp_path / "gpuwm" / "link-rates.json"
    assert link_rates.best("card", READING, path) == READING
    assert link_rates.best("card", {key: .6 * value for key, value in READING.items()}, path) == READING
    # Readings a little faster change nothing, so the plan of the same command stays the same.
    assert link_rates.best("card", {key: 1.02 * value for key, value in READING.items()}, path) == READING
    faster = dict(READING, d2h_pitch=21.)
    assert link_rates.best("card", faster, path) == faster
    assert json.loads(path.read_text()) == {"card": faster}


def test_another_card_driver_or_slot_has_its_own_readings(tmp_path):
    path = tmp_path / "link-rates.json"
    link_rates.best("card | driver 1 | slot x16", READING, path)
    slower = {key: .5 * value for key, value in READING.items()}
    assert link_rates.best("card | driver 1 | slot x8", slower, path) == slower
    assert link_rates.best("card | driver 1 | slot x16", slower, path) == READING


@pytest.mark.parametrize("text", ["", "[]", "{", '{"card": 3}', '{"card": {"h2d": "fast"}}'])
def test_a_damaged_file_costs_nothing(tmp_path, text):
    path = tmp_path / "link-rates.json"
    path.write_text(text)
    assert link_rates.best("card", READING, path) == READING
    assert json.loads(path.read_text())["card"] == READING


def test_a_folder_that_cannot_be_written_does_not_stop_a_run(tmp_path):
    (tmp_path / "file").write_text("")
    assert link_rates.best("card", READING, tmp_path / "file" / "link-rates.json") == READING


def test_the_start_line_names_the_rates(monkeypatch):
    from gpuwm.core.streaming import StreamingDecision

    decision = StreamingDecision(True, "why", store="host", tile_nx=100, tile_ny=100, nbuffers=2, halo=16,
                                 detail=dict(transfer_rates=READING), ntiles=4)
    assert "planned with 23.9 GB/s up and 17.3 GB/s down" in decision.explain()


def test_the_plan_takes_the_kept_rates(monkeypatch):
    read = autoplan.TransferRates(**{key: .5 * value for key, value in READING.items()})
    monkeypatch.setattr(autoplan, "_read_rates", lambda device, nx, halo, padded=False: read)
    monkeypatch.setattr(link_rates, "name_of", lambda device, *shape: "card")
    monkeypatch.setattr(link_rates, "best", lambda name, reading: READING)
    autoplan._probe_rates.cache_clear()
    try:
        assert autoplan._probe_rates(0, 700, 18) == autoplan.TransferRates(**READING)
    finally:
        autoplan._probe_rates.cache_clear()
