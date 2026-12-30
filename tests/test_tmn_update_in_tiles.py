"""The deep-soil update (tmn_update = 1) in tiles.

It keeps two counters of the whole domain, one word each: the seconds since the last
midnight and the days since the new year.  Every run in tiles stopped before its first step
on "array of shape (1,) has no horizontal extent".  Counted per window instead, the day
would have as many times its seconds as the buffer steps windows, and the mean soil
temperature of the day would come out that much too cold.
"""
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from gpuwm.wrf_namelist_registry import TMN_UPDATE_STATE
from tilestream import seam_carriers
from tilestream.domain_words import CLOCKS, DomainWords
from tilestream.global_inventory import global_keys

DT = 15.0
COUNTERS = ("fields/nday", "fields/nyear")


def test_only_the_two_counters_belong_to_the_whole_domain():
    names = ["fields/" + name for name in (*TMN_UPDATE_STATE, "tmn", "tsk")]
    assert global_keys(names) == COUNTERS
    assert set(COUNTERS) <= set(CLOCKS)


def _count(fields, midnight):
    """What the kernel tmn_counters does in one call."""
    fields["nday"][0] += np.float32(DT)
    if midnight:
        fields["nday"][0] = 0
        fields["nyear"][0] += 1


def _buffer():
    fields = {"nday": np.zeros(1, np.float32), "nyear": np.ones(1, np.int32)}
    return SimpleNamespace(physics=SimpleNamespace(fields=fields), existing_scratch=lambda name: None)


@pytest.mark.parametrize("stop_after", [None, 3, 6])
@pytest.mark.parametrize("windows", [1, 2, 5])
def test_every_window_counts_from_the_domains_word(monkeypatch, windows, stop_after):
    """Windows of a step share two buffers; a run that is carried on starts with new ones."""
    monkeypatch.setitem(sys.modules, "cupy", SimpleNamespace(asarray=np.asarray))
    whole = _buffer().physics.fields
    home = {"fields/nday": np.zeros(1, np.float32), "fields/nyear": np.ones(1, np.int32)}
    tiles = [_buffer(), _buffer()]
    words = DomainWords.of(home, tiles)
    assert set(words.keys) == set(COUNTERS)
    for step in range(8):
        if step == stop_after:
            words.write_back()
            assert home["fields/nday"][0] == whole["nday"][0] and home["fields/nyear"][0] == whole["nyear"][0]
            tiles = [_buffer(), _buffer()]
            words = DomainWords.of(home, tiles)
        started = {name: word.copy() for name, word in whole.items()}
        midnight = step == 4
        _count(whole, midnight)
        words.begin()
        for window in range(windows):
            buffer = window % 2
            words.before(buffer)
            fields = tiles[buffer].physics.fields
            assert all(fields[name][0] == started[name][0] for name in started)
            _count(fields, midnight)
    words.write_back()
    assert home["fields/nday"][0] == whole["nday"][0] == 3 * DT
    assert home["fields/nyear"][0] == whole["nyear"][0] == 2


def test_the_soil_temperature_goes_with_the_seam_when_it_is_written():
    cfg = dict(cu_physics=0, bldt=0.0, sf_ocean_physics=0)
    names = ["fields/tmn", "fields/ivgtyp"]
    assert "fields/tmn" in seam_carriers.off_seam(SimpleNamespace(**cfg), names)
    assert seam_carriers.seam_carriers(SimpleNamespace(**cfg, tmn_update=1), names) == ["fields/tmn"]
