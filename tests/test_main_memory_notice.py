"""The startup line reports physical memory, including the normal margin."""
from dataclasses import replace
from types import SimpleNamespace

import pytest

from gpuwm.core import preflight, streaming as st
from test_resident_main import door, quote, root  # noqa: F401


@pytest.mark.parametrize("mp", (8, 18))
def test_one_line_when_a_main_just_misses(mp):
    e = root(mp)
    z = quote(e)
    options = replace(e, tiles=st.StreamingOptions(mode="auto")).tiles
    need = z.peak_envelope_bytes + preflight.EXTERNAL_MARGIN_BYTES
    gib = 1 << 30

    def line(free, opts=options, stream=True):
        admission = st._resident_admission(opts, SimpleNamespace(vram_bytes=free), z)
        d = st.StreamingDecision(stream, "test", tile_nx=300, tile_ny=270,
                                 nbuffers=1, halo=18, ntiles=4, store="host",
                                 detail={"resident_admission": admission})
        return st.tiles_in_plain_words({1: d})

    for shortfall in (1, gib // 4, gib):
        free = need - shortfall
        words = line(free)
        assert words.count("GiB") == 2 and "\n" not in words
        assert f"{(100*free//gib)/100:.2f} GiB free" in words
        assert st._gib_up(need) in words and "Close other programs" in words
    assert line(need, stream=False) is None
    assert "Close other" not in line(need - gib - 1)
    assert "Close other" not in line(need - 1, replace(options, mode="on"))
    assert "Close other" not in line(need - 1, replace(options, vram_budget_bytes=need-gib))
