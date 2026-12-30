"""Every kernel image the wheels ship is one this tree can still ask for (tools/kernel_pack_sources.py)."""
from __future__ import annotations

import json

import pytest

from conftest import requires_cupy

# CuPy must import (its compiler door is replaced by a recorder); no device is opened, so the CPU legs run this file.
pytestmark = requires_cupy


@pytest.fixture(scope="module")
def tool():
    from tools import kernel_pack_sources
    return kernel_pack_sources


def test_every_shipped_kernel_row_is_composed_by_this_tree(tool):
    """THE BREAKAGE (3.0.17 and 3.0.18, counted 19 Dec 2026): 522 shipped rows matched no module source, so UDM, RCON,
    ISHMAEL, Deng, GRIMS and several Noah forms had images in the wheel and compiled at every first run.  A kernel edit
    that moves a shipped source rebuilds or drops its rows in the same change:

        python tools/kernel_pack_sources.py --prune    # drop them
        python tools/kernel_pack_sources.py --write    # after a rebuild: name each new source's call
    """
    packs = tool.shipped_packs()
    assert {path.name.split("-")[0] for path in packs} >= {"compiler", "firstrun", "gfdleta", "mskf", "kernel"}
    stale, changed = tool.stale_rows()
    assert set(stale) == set(packs)
    assert not changed and not any(stale.values()), "\n".join([*changed, *tool.describe(stale)])


def test_a_pack_that_no_recording_asks_for_keeps_its_proofs(tool, tmp_path, monkeypatch):
    """THE BREAKAGE (3.0.20): MSKF without aerosol has a pack of its own.  ``--write`` tried a ledger call only when some
    recorded first run carried its defines, so those sources lost their proof and ``--prune`` would have dropped their
    rows."""
    pack = next(path for path in tool.shipped_packs() if path.name.startswith("mskf-"))
    held = {row["source_sha256"] for row in tool.read_rows(pack)[1]}
    before = json.loads(tool.LEDGER.read_text(encoding="utf-8"))["sources"]
    assert held <= set(before) and any(len(before[source]["call"]) > 2 for source in held)
    ledger = tmp_path / "ledger.json"
    ledger.write_text(json.dumps({"schema": tool.SCHEMA, "sources": {source: before[source] for source in held}}))
    monkeypatch.setattr(tool, "LEDGER", ledger)
    monkeypatch.setattr(tool, "shipped_packs", lambda: [pack])
    monkeypatch.setattr(tool, "MODES", {mode: tool.MODES[mode] for mode in {before[source]["mode"] for source in held}})
    assert tool.write_ledger([])["without_a_call"] == []
    assert json.loads(ledger.read_text(encoding="utf-8"))["sources"] == {source: before[source] for source in held}


def test_a_row_whose_source_moved_is_named(tool, monkeypatch):
    """The same check on a ledger whose call composes another source: the rows of that source are reported, no others."""
    ledger = json.loads(tool.LEDGER.read_text(encoding="utf-8"))
    source, proof = next((key, value) for key, value in ledger["sources"].items() if value["call"] == ["module", "mynn_pbl"])
    other = next(value for value in ledger["sources"].values() if value["call"] == ["module", "mynn_surface"])
    ledger["sources"] = {source: {**proof, "call": other["call"]}}
    good, changed = tool.proven(ledger)
    assert good == set() and len(changed) == 1 and source[:12] in changed[0]
    pack = next(path for path in tool.shipped_packs()
                if any(row["source_sha256"] == source for row in tool.read_rows(path)[1]))
    monkeypatch.setattr(tool, "proven", lambda _ledger: (
        {row["source_sha256"] for row in tool.read_rows(pack)[1]} - {source}, []))
    monkeypatch.setattr(tool, "shipped_packs", lambda: [pack])
    stale, _ = tool.stale_rows(ledger)
    assert {row["source_sha256"] for row in stale[pack]} == {source}


def test_a_request_of_a_default_door_that_no_row_answers_is_an_error(tool, monkeypatch, capsys):
    """THE BREAKAGE (3.1.4, caught before the release): 57 texts that recorded default starts ask for had no call the tool
    knew.  ``--prune`` dropped their rows, and ``--check`` passed over what was left."""
    from tools.build_firstrun_pack import DOOR_MANIFEST, request_key
    assert tool.unserved_doors() == []
    doors = {request_key(request) for compiler in json.loads(DOOR_MANIFEST.read_text(encoding="utf-8"))["compilers"].values()
             for request in compiler["requests"]}
    pack = next(path for path in tool.shipped_packs() if path.name.startswith("firstrun-"))
    lost = next(row for row in tool.read_rows(pack)[1] if request_key(row) in doors)
    read_rows = tool.read_rows

    def without(path):
        identity, rows = read_rows(path)
        return identity, [row for row in rows if path != pack or request_key(row) != request_key(lost)]
    monkeypatch.setattr(tool, "read_rows", without)
    monkeypatch.setattr(tool, "stale_rows", lambda: ({}, []))
    line, = tool.unserved_doors()
    assert lost["module_key"] in line and "a default start asks for it" in line
    assert tool.main(["--check"]) == 1 and lost["module_key"] in capsys.readouterr().out


def test_a_whole_pack_holds_what_the_wheels_leave_to_it_or_is_not_pinned(tool, monkeypatch):
    """The images of sm_90 and sm_100 that the wheels leave out are looked up in the page file, each of them, before the pin
    names those cards: a start there would else fetch the file and compile."""
    from tools import build_kernel_image_bundles as bundles
    path = next(path for path in tool.shipped_packs() if path.name.startswith("gfdleta-"))
    identity, rows = tool.read_rows(path)
    others = [arch for arch in ("sm_90", "sm_100") if arch not in {row["arch"] for row in rows}]
    assert others
    whole = [dict(row, arch=arch) for row in rows for arch in others]
    assert sorted(bundles.unit_families(identity, whole)["gfdleta"]) == sorted(others)
    lost = whole[0]
    with pytest.raises(SystemExit, match=lost["module_key"]):
        bundles.unit_families(identity, [row for row in whole if (row["module_key"], row["options"], row["arch"])
                                         != (lost["module_key"], lost["options"], lost["arch"])])


def test_every_shipped_row_s_image_is_in_a_pack_loaded_beside_it(tool):
    """THE BREAKAGE (19 Dec 2026, caught before a release): dropping 506 stale rows of the 13.4.92 compiler pack took the
    only copy of the images 12 live rows of its first-run pack name by digest (YSU and the joined acoustic step), and
    those kernels would have compiled at every first run."""
    unheld = tool.unheld_rows({path: tool.read_rows(path)[1] for path in tool.shipped_packs()})
    assert {path.name: len(rows) for path, rows in unheld.items() if rows} == {}


def test_dropping_a_row_hands_its_image_to_the_row_that_names_it(tool, tmp_path, monkeypatch):
    """A first-run row that names a compiler-pack row's image keeps it when that row is dropped."""
    from gpuwm.kernel_pack import SHARED_IMAGE, _IMAGE_FIELDS, alone, image, write
    source = next(path for path in tool.shipped_packs() if path.name.startswith("compiler-"))
    identity, rows = tool.read_rows(source)
    holder = alone(rows[0])
    stays = alone(next(row for row in rows if row["source_sha256"] != holder["source_sha256"]
                       and row["cubin_sha256"] != holder["cubin_sha256"]))
    shared = {key: value for key, value in holder.items() if key not in _IMAGE_FIELDS}
    shared.update(source_sha256="f" * 64, **{SHARED_IMAGE: True})
    compiler, firstrun = tmp_path / "compiler-x.json.xz", tmp_path / "firstrun-x.json.xz"
    write(compiler, identity, [holder, stays], grouped=True)
    write(firstrun, identity, [shared], grouped=True)
    packs = [compiler, firstrun]
    assert not any(tool.unheld_rows({path: tool.read_rows(path)[1] for path in packs}).values())
    write(compiler, identity, [stays], grouped=True)
    assert len(tool.unheld_rows({path: tool.read_rows(path)[1] for path in packs})[firstrun]) == 1
    write(compiler, identity, [holder, stays], grouped=True)
    assert tool.prune({compiler: [holder], firstrun: []}) == {compiler: 1, firstrun: 0}
    assert len(tool.read_rows(compiler)[1]) == 1
    row, = tool.read_rows(firstrun)[1]
    assert SHARED_IMAGE not in row and tool.digest(image(row)) == row["cubin_sha256"] == holder["cubin_sha256"]


def test_a_whole_pack_with_a_row_without_its_image_is_not_pinned(tool, tmp_path, monkeypatch):
    """The whole 13.4.92 pack of 3.0.18 names 18 images that only dropped compiler-pack rows held: pinned for a release
    beside the pruned compiler pack, those kernels would compile at every first run."""
    from gpuwm.kernel_pack import SHARED_IMAGE, _IMAGE_FIELDS, read, write
    from tools import build_kernel_image_bundles as bundles
    source = next(path for path in tool.shipped_packs() if path.name.startswith("compiler-"))
    identity, rows = tool.read_rows(source)
    shared = {key: value for key, value in rows[0].items() if key not in _IMAGE_FIELDS} | {SHARED_IMAGE: True}
    whole, pins = tmp_path / "full.json.xz", tmp_path / "pins.json"
    monkeypatch.setattr("sys.argv", ["x", str(whole), "--out", str(tmp_path / "out"), "--pins", str(pins)])
    monkeypatch.setattr(bundles, "unit_families", lambda identity, rows: {})     # what this pack of one row lacks besides
    write(whole, identity, [shared], grouped=True)
    bundles.main()
    assert pins.is_file() and len(read(next((tmp_path / "out").iterdir()), identity)) == 1
    pins.unlink()
    write(whole, identity, [{**shared, "cubin_sha256": "0" * 64}], grouped=True)
    with pytest.raises(SystemExit, match="1 rows name an image"):
        bundles.main()
    assert not pins.exists()


def test_the_list_holds_every_form_a_default_run_takes_from_wrf_481(tool):
    """THE BREAKAGE (3.1.4, caught before the packs were made): the list held UDM as WRF 4.7.1 has it, while a run takes WRF
    4.8.1's form unless it names another, so every mp_physics = 27 run compiled; the other schemes moved with it were not
    listed at all."""
    from gpuwm.config import RunConfig
    from gpuwm.core.wrf_later import MOVED_IN_3_1_4
    assert set(tool.LATER_FORMS) == set(MOVED_IN_3_1_4)
    fields = RunConfig.__dataclass_fields__
    assert {fields[key].default for key in MOVED_IN_3_1_4} == {"wrf_481"}
    sources = json.loads(tool.LEDGER.read_text(encoding="utf-8"))["sources"]
    calls = [call for listed in tool.LATER_FORMS.values() for call in listed]
    lost = [json.dumps(call) for call, source in zip(calls, tool.in_mode("door", "--evaluate", calls)) if source not in sources]
    assert not lost, "these run by default and are not in the list: " + "; ".join(lost)


def test_the_kernels_of_the_usual_nest_sizes_keep_their_calls(tool):
    """THE BREAKAGE (3.1.4, caught before the packs were made): no grid the tool tries had 64 levels, so ``--write`` found no
    call for a storm nest's rows and ``--prune`` would have dropped them again."""
    assert {(64, 270, 270), (64, 360, 360)} <= set(tool.NESTS) and not set(tool.NESTS) & set(tool.GRIDS)
    tried = {json.dumps(call) for call in tool.candidates()}
    for grid in map(list, tool.NESTS):
        for call in (["call", "core.rk_stage_fused", "source", grid, True, False],
                     ["call", "core.rk_increments", "_mapped_kernel", 0, grid, True],
                     ["call", "core.arwen_plus_rk3_slow", "_moist_unit", 0, grid, False, True, True]):
            assert json.dumps(call) in tried, call


def test_no_row_and_no_request_names_a_folder_of_the_machine_that_made_it(tool):
    """A header folder outside ``@SITE@`` matches on no user's machine, and it would put our paths into a public file."""
    from tools.build_firstrun_pack import DOOR_MANIFEST
    rows = [row for path in tool.shipped_packs() for row in tool.read_rows(path)[1]]
    rows += [request for compiler in json.loads(DOOR_MANIFEST.read_text(encoding="utf-8"))["compilers"].values()
             for request in compiler["requests"]]
    own = sorted({option for row in rows for option in map(str, row["options"])
                  if option.startswith("-I") and not option.startswith("-I@SITE@/")})
    assert not own, own[:4]
