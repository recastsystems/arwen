"""A first start without a ready image of the Noah unit builds the entries the run starts, not all six.

THE BREAKAGE THIS PREVENTS: NVRTC builds every entry of a text.  Each entry of noah.cu holds the whole land model by
inlining, so a run that starts two of them waited 47 to 73 s for one text.
"""
import re
from types import SimpleNamespace

import pytest

from gpuwm.core import kernels
from gpuwm.core.noah import started_entries

HEAD = re.compile(r'(?m)^extern "C" __global__[^{]*\{')


def _names(source):
    """The entries a text holds; the sea ice's head names two, and a preprocessor line chooses."""
    return [re.findall(r"\bvoid (\w+)", head[0]) for head in HEAD.finditer(source)]


UNITS = [(name, entry) for name, entries in kernels.ENTRY_UNITS.items() for entry in entries]


def test_the_list_names_every_entry_of_the_unit():
    assert tuple(names[-1] for names in _names(kernels.module_source("noah"))) == kernels.ENTRY_UNITS["noah"]
    for name, entries in kernels.ENTRY_UNITS.items():
        held = {entry for names in _names(kernels.module_source(name)) for entry in names}
        assert set(entries) <= held, name


@pytest.mark.parametrize("name, entry", UNITS)
def test_an_entry_alone_is_the_unit_without_the_others(name, entry):
    from gpuwm.fp32 import source_for
    options = kernels.module_options(name)
    whole, alone = source_for(kernels.module_source(name), options), kernels.entry_source(name, entry)
    assert len(_names(alone)) == 1 and entry in _names(alone)[0]
    # the compile routes ask for the binary32 form once more: it is that text already
    assert source_for(alone, options) == alone
    # what is left is the unit's own text, in its order: the bodies cut out are the only difference
    at = 0
    for piece in re.split(r"(?<=\n)(?=\n|// |extern )", alone):
        found = whole.find(piece, at)
        assert found >= 0, piece[:80]
        at = found + len(piece)
    body = whole[whole.index(HEAD.search(alone)[0]):]
    assert body[:body.index("\n}\n") + 3] in alone
    with pytest.raises(ValueError, match="no entry"):
        kernels.entry_source(name, "noah_mosaic_column")


def test_a_ready_image_of_the_whole_unit_is_taken(monkeypatch):
    from gpuwm import kernel_aot
    monkeypatch.setattr(kernels, "_chip", lambda: "120")
    for ready in (True, False):
        monkeypatch.setattr(kernel_aot, "unit_ready", lambda source, options=(), answer=ready: answer)
        assert kernels.started_alone("noah", "noah_column") is not ready
        assert not kernels.started_alone("ysu", "ysu_column")
        assert kernels.started_alone("noah_init", "noah_initialize_sh2o") is not ready
        assert not kernels.started_alone("noah", "noah_initialize_sh2o")


@pytest.mark.parametrize("chip, land", [("75", False), ("80", False), ("86", False), ("89", True), ("90", False),
                                        ("100", False), ("120", True), ("121", False)])
def test_a_land_column_is_built_alone_only_where_a_card_gave_the_same_words(monkeypatch, chip, land):
    """THE BREAKAGE THIS PREVENTS: a land entry alone is other code than in the whole unit, and the same words on one
    chip say nothing for the next.  A chip no card compared keeps the whole unit."""
    from gpuwm import kernel_aot
    monkeypatch.setattr(kernel_aot, "unit_ready", lambda source, options=(): False)
    monkeypatch.setattr(kernels, "_chip", lambda: chip)
    assert kernels.started_alone("noah", "noah_column") is land
    for entry in kernels.ENTRY_UNITS["noah"]:
        if entry not in ("noah_column", "noah_seaice_column"):
            assert not kernels.started_alone("noah", entry), entry      # no card compared these land columns
    for name, entry in (("noah", "noah_seaice_column"), ("noah_init", "noah_initialize_sh2o"),
                        ("pxlsm_init", "pxlsm_initialize_sh2o"), ("noah_seaice_options", "noah_seaice_options_column")):
        assert kernels.started_alone(name, entry), entry                # the same PTX either way on every chip


def test_every_entry_that_is_other_code_alone_is_one_of_a_unit():
    assert set(kernels.ENTRY_CHIPS) == set(kernels.ENTRY_UNITS["noah"]) - {"noah_seaice_column"}


@pytest.mark.parametrize("settings, entries", [
    ({}, ("noah_column", "noah_seaice_column")),
    ({"sf_urban_physics": 1}, ("noah_column_urban", "noah_seaice_column")),
    ({"sf_surf_irr_scheme": 1}, ("noah_column_irrigation", "noah_seaice_column")),
    ({"grid_sfdda": 2}, ("noah_column_fasdas", "noah_seaice_column")),
    ({"seaice_albedo_opt": 1}, ("noah_column",)),
    ({"sf_surface_physics": 4}, ("noah_seaice_column",)),
])
def test_the_entries_a_configuration_starts(settings, entries):
    assert started_entries([SimpleNamespace(**{"sf_surface_physics": 2, **settings})]) == entries


def test_the_pack_list_finds_the_call_of_every_entry():
    """A recording made where no image holds the whole unit has the entries' own texts: without these calls
    ``tools/kernel_pack_sources.py --write`` names no call for them and ``--prune`` drops their images."""
    from tools.kernel_pack_sources import candidates
    asked = {tuple(call[3:]) for call in candidates() if call[:3] == ["call", "core.kernels", "entry_source"]}
    assert asked == {(unit, entry) for unit, entries in kernels.ENTRY_UNITS.items() for entry in entries}
