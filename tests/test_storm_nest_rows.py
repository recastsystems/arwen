"""tools/add_storm_nest_rows.py: which kernels of a recorded storm nest go into the first-run packs, and that they stay served."""
import json
from pathlib import Path

import pytest

from tools import add_storm_nest_rows as step


def _request(text, filename="k.cu", cases=("fine167",)):
    row = {"module_key": "cupy.cache." + text, "source": text, "source_sha256": "s-" + text, "options": ["-O3"],
           "compile_request": {"filename": filename}}
    return ("cupy.cache." + text, ("-O3",), json.dumps(row["compile_request"], sort_keys=True)), (row, {"source": text}, set(cases))


def test_a_text_that_carries_the_nests_own_size_is_told_from_the_others():
    def sized(text, filename="k.cu"):
        return step.own_size(_request(text, filename)[1][0])
    assert sized("constexpr int nx = 270;") and sized("constexpr int ncol = 128;") and sized("#define GPUWM_SHAPE_NY 252")
    assert sized("void k();", "rk_stage_uv_270_270_64_stage1")
    # The orders of advection stand behind the size where they are not 3 and 3.
    assert sized("void k();", "rk_stage_r3_wide_64_270_252_v53_stage_b")
    assert step.nest_size(_request("void k();", "rk_stage_r3_wide_64_270_252_v53_stage_b")[1][0]) == (64, 270, 252)
    # The number of levels is shared by every nest of a parent, whatever its size.
    assert not sized("constexpr int nz = 64;") and not sized("#define GPUWM_SHAPE_NZ 64") and not sized("extern int nx;")


def test_the_nest_recorded_in_two_sizes_shows_a_size_that_is_spelled_another_way():
    both = dict([_request("a", cases=step.TWINS)])
    step.compare_twins(both, "here")
    known = dict([_request("constexpr int nx = 270;", cases=step.TWINS[:1]), _request("constexpr int nx = 240;", cases=step.TWINS[1:])])
    step.compare_twins({**both, **known}, "here")
    unknown = dict([_request("width 270", "wide.cu", cases=step.TWINS[:1]), _request("width 240", "wide.cu", cases=step.TWINS[1:])])
    with pytest.raises(SystemExit, match="1 kernel texts differ .*wide.cu"):
        step.compare_twins({**both, **unknown}, "here")


def test_a_request_is_listed_with_the_cards_that_make_it():
    (key, asked), (known, everywhere) = _request("new"), _request("default")
    default = {"module_key": known[0], "options": ["-O3"], "compile_request": {"filename": "k.cu"}}
    document = {"compilers": {"c": {"requests": [default], "doors": ["gpuwm go"]}}}
    for card in step.CARDS:
        step.list_requests(document, "c", {key: asked, known: everywhere}, card)
    entry = document["compilers"]["c"]
    assert entry["doors"] == ["gpuwm go", step.DOOR]
    listed = {request["module_key"]: request.get("architectures") for request in entry["requests"]}
    # A default start's request stays one for every card.
    assert listed == {"cupy.cache.new": ["sm_120", "sm_89"], "cupy.cache.default": None}


@pytest.mark.parametrize("over", [True, False])
def test_a_file_over_the_limit_stops_the_step_before_anything_changes(tmp_path, monkeypatch, over):
    from gpuwm import kernel_aot, kernel_aot_build, kernel_pack
    from tools import build_firstrun_pack
    packs = tmp_path / "wheel" / "data" / "kernel-packs"
    packs.mkdir(parents=True)
    wheel, manifest, ledger = packs / "firstrun-c.json.xz", tmp_path / "doors.json", tmp_path / "ledger.json"
    wheel.write_bytes(b"0" * 100)
    (tmp_path / "wheel" / "other.bin").write_bytes(b"0" * 500)
    manifest.write_text(json.dumps({"compilers": {"c": {"requests": [], "doors": []}}}))
    ledger.write_text(json.dumps({"schema": step.SCHEMA, "compilers": {}}))
    key, value = _request("new")
    monkeypatch.setattr(kernel_aot, "compiler_identity", lambda: {})
    monkeypatch.setattr(kernel_aot, "unit_pack_path", lambda name, identity: wheel)
    monkeypatch.setattr(kernel_pack, "binding", lambda identity: {"nvrtc_package": "nvidia-cuda-nvrtc==1.2.3"})
    monkeypatch.setattr(kernel_pack, "binding_digest", lambda identity: "c")
    monkeypatch.setattr(kernel_pack, "compiler_of", lambda path: {})
    monkeypatch.setattr(kernel_pack, "read", lambda path, identity: [] if path == wheel else [
        {**value[0], "arch": "sm_120", "cubin_sha256": "i", "compile_seconds": 1.5}])
    monkeypatch.setattr(kernel_pack, "write", lambda path, identity, rows, **k: Path(path).write_bytes(b"1" * 300))
    monkeypatch.setattr(kernel_aot_build, "build", lambda *a, **k: None)
    monkeypatch.setattr(build_firstrun_pack, "DOOR_MANIFEST", manifest)
    monkeypatch.setattr(step, "LEDGER", ledger)
    monkeypatch.setattr(step, "shipped", lambda identity: [])
    monkeypatch.setattr(step, "asked", lambda folder, version, card: {key: value} if card != step.PLAIN else {})
    before = {path: path.read_bytes() for path in (wheel, manifest, ledger)}
    arguments = ["--recordings", str(tmp_path), "--work", str(tmp_path / "work"), "--limit", "799" if over else "800"]
    if over:
        with pytest.raises(SystemExit, match="800 bytes .* nothing was changed"):
            step.main(arguments)
        assert before == {path: path.read_bytes() for path in before}
        return
    assert step.main(arguments) == 0
    assert wheel.stat().st_size == 300
    assert [request["architectures"] for request in json.loads(manifest.read_text())["compilers"]["c"]["requests"]] == [["sm_120", "sm_89"]]
    told = json.loads(ledger.read_text())["compilers"]["c"]
    assert told["bytes_before_and_after"] == {wheel.name: [100, 300]} and told["cards"]["sm_89"]["rows_added"] == 1


def _row(source="void k();", options=("-O3",), filename="k.cu"):
    return {"module_key": "m." + source, "source": source, "options": list(options), "compile_request": {"filename": filename}}


def test_tempo_at_49_levels_serves_no_other_level_count():
    """THE BREAKAGE (3.1.4, caught before the packs were made): TEMPO's level count stands in its options, not in its text."""
    def place(levels):
        return step.group_of(_row("extern int tempo;", ("-O3", f"-DTEMPO_NZ_MAX={levels}")), {"scheme-tempo"})
    names = [name for name, _holds in step.GROUPS]
    assert names[place(49)].startswith("TEMPO") and place(50) is None and place(64) is None
    assert place(49) == step.group_of(_row("void tempo_arwen_prep_f32();"), {"scheme-tempo"})


def test_the_wheel_takes_nest_sizes_then_the_default_forms_then_tempo_then_30_and_nothing_else(monkeypatch):
    """A form that runs by default does not wait behind TEMPO: every user of its scheme would compile it at the first start."""
    from tools.kernel_pack_sources import LATER_FORMS, NESTS
    assert len(step.later_forms()) == sum(len(calls) for calls in LATER_FORMS.values())
    monkeypatch.setattr(step, "_LATER", {step.hashlib.sha256(b"udm 4.8.1").hexdigest()})
    nz, ny, nx = NESTS[0]
    sized = f"constexpr int nx = {nx}; constexpr int ny = {ny}; constexpr int nz = {nz};"
    places = [step.group_of(row, {"scheme-x"}) for row in (
        _row(sized), _row("t", ("-DTEMPO_NZ_MAX=49",)), _row("udm 4.8.1"),
        _row("void fsbm_columns_f32();"), _row("another kernel of that start"), _row(sized.replace(str(nx), "271")))]
    assert places == [1, 3, 2, 4, None, None]
    assert step.group_of(_row("another kernel"), {"scheme-x", "fine167"}) == 0
    assert step.nest_size(_row(filename=f"rk_stage_r3_wide_{nz}_{ny}_{nx}_stage_a.cu")) == NESTS[0]


@pytest.mark.parametrize("folder, said", [
    ("/work/tree/gpuwm/core/kernels/tempo325", "record it from an installed engine"),
    ("/env/lib/python3.12/site-packages/gpuwm/core/kernels/no-such-folder", "install the engine of this tree")])
def test_a_request_that_names_a_folder_no_user_has_stops_the_step(tmp_path, monkeypatch, folder, said):
    """THE BREAKAGE (3.1.4, caught before the packs were made): TEMPO recorded from a source tree keeps that tree's path in its
    options, so its rows match on no other machine, and the path would stand in a public file.  Where the folder is missing,
    192 of 243 requests of a recording were left out without a word."""
    from gpuwm import kernel_aot, kernel_pack
    catalog = tmp_path / "nvrtc-1.2.3" / "sm_120" / "scheme-tempo49-1.json"
    catalog.parent.mkdir(parents=True)
    catalog.write_text("{}")
    monkeypatch.setattr(kernel_pack, "compiler_of", lambda path: {})
    monkeypatch.setattr(kernel_pack, "read", lambda path, identity: [_row("t", (f"-I{folder}", "-DTEMPO_NZ_MAX=49"))])
    monkeypatch.setattr(kernel_aot, "recipe", lambda entry: entry)
    with pytest.raises(SystemExit, match=said):
        step.asked(tmp_path, "1.2.3", "sm_120")


@pytest.mark.parametrize("plain", [False, True])
def test_what_does_not_fit_in_the_wheel_goes_into_the_whole_pack_alone(tmp_path, monkeypatch, plain):
    """The groups fill the wheel in their order; the one that would pass the limit is in the fetched file only, and so is
    every row for sm_90 and sm_100, which ask for the plain texts."""
    from gpuwm import kernel_aot, kernel_aot_build, kernel_pack
    from tools import build_firstrun_pack
    packs = tmp_path / "wheel" / "data" / "kernel-packs"
    packs.mkdir(parents=True)
    wheel, whole = packs / "firstrun-c.json.xz", tmp_path / "whole.json.xz"
    manifest, ledger = tmp_path / "doors.json", tmp_path / "ledger.json"
    wheel.write_bytes(b"")
    whole.write_bytes(b"")
    manifest.write_text(json.dumps({"compilers": {"c": {"requests": [], "doors": []}}}))
    ledger.write_text(json.dumps({"schema": step.SCHEMA, "compilers": {}}))
    asked = {}
    for name, options, case in (("nest", (), "fine167"), ("tempo", ("-DTEMPO_NZ_MAX=49",), "scheme-tempo49"),
                                ("void fsbm_columns_f32();", (), "scheme-mp30"), ("other", (), "scheme-mp30")):
        row = {**_row(name, options), "source_sha256": "s-" + name}
        asked[build_firstrun_pack.request_key(row)] = (row, {"source": name}, {case})
    held, cards = {}, {}
    monkeypatch.setattr(kernel_aot, "Pack", lambda path, identity: type("Empty", (), {"select": lambda *a, **k: (None, "")})())
    monkeypatch.setattr(kernel_aot, "compiler_identity", lambda: {})
    monkeypatch.setattr(kernel_aot, "unit_pack_path", lambda name, identity: wheel)
    monkeypatch.setattr(kernel_pack, "binding", lambda identity: {"nvrtc_package": "nvidia-cuda-nvrtc==1.2.3"})
    monkeypatch.setattr(kernel_pack, "binding_digest", lambda identity: "c")
    monkeypatch.setattr(kernel_pack, "compiler_of", lambda path: {})
    monkeypatch.setattr(kernel_pack, "read", lambda path, identity: [] if path in (wheel, whole) else [
        {**row, "arch": path.stem.rpartition("-")[2], "cubin_sha256": name[0], "compile_seconds": 1.0}
        for name, (row, _entry, _cases) in asked.items()])

    def write(path, identity, rows, **_):
        rows = list(rows)
        held[Path(path).name] = sorted({row.get("source") for row in rows})
        cards[Path(path).name] = sorted({row["arch"] for row in rows if "arch" in row})
        Path(path).write_bytes(b"1" * 100 * len(rows))
    monkeypatch.setattr(kernel_pack, "write", write)
    monkeypatch.setattr(kernel_aot_build, "build", lambda *a, **k: None)
    monkeypatch.setattr(build_firstrun_pack, "DOOR_MANIFEST", manifest)
    monkeypatch.setattr(step, "LEDGER", ledger)
    monkeypatch.setattr(step, "shipped", lambda identity: [])
    monkeypatch.setattr(step, "asked", lambda folder, version, card: asked if plain or card != step.PLAIN else {})
    arguments = ["--recordings", str(tmp_path), "--work", str(tmp_path / "work"), "--limit", "400"]
    with pytest.raises(SystemExit, match="go into the --also files only" if plain else "name the whole first-run pack with --also"):
        step.main(arguments)
    assert wheel.stat().st_size == whole.stat().st_size == 0
    assert step.main([*arguments, "--also", str(whole)]) == 0
    assert held[wheel.name] == ["nest", "tempo"] and held[whole.name] == ["nest", "other", "tempo", "void fsbm_columns_f32();"]
    assert cards[wheel.name] == ["sm_120", "sm_89"]
    assert cards[whole.name] == (["sm_100", "sm_120", "sm_89", "sm_90"] if plain else ["sm_120", "sm_89"])
    told = json.loads(ledger.read_text())["compilers"]["c"]
    assert sorted(told["cards"]) == cards[whole.name] and not told["cards"].get("sm_100", {}).get("sources")
    assert told["left_to_the_page_file"] == ["mp_physics 30"]
    assert told["cards"]["sm_89"]["sources"] == ["s-nest", "s-tempo"]
    assert told["cards"]["sm_89"]["page_file_only"] == ["s-other", "s-void fsbm_columns_f32();"]
    assert len(json.loads(manifest.read_text())["compilers"]["c"]["requests"]) == 2
    assert told["no_room_for"] == []
    if plain:                       # no room for all: sm_100 stays out first, and the check knows; sm_120 and sm_89 always go in
        assert step.main([*arguments, "--also", str(whole), "--also-limit", "1300"]) == 0
        assert cards[whole.name] == ["sm_120", "sm_89", "sm_90"]
        told = json.loads(ledger.read_text())["compilers"]["c"]
        assert told["no_room_for"] == ["sm_100"] and "sm_100" not in told["cards"]
        before = whole.read_bytes()
        with pytest.raises(SystemExit, match="over 700; nothing was changed"):
            step.main([*arguments, "--also", str(whole), "--also-limit", "700"])
        assert whole.read_bytes() == before


def test_what_the_ledger_says_was_added_is_still_in_the_packs():
    from tools.kernel_pack_sources import read_rows, shipped_packs
    from gpuwm.kernel_pack import binding_digest
    ledger = json.loads(step.LEDGER.read_text(encoding="utf-8"))
    assert ledger["schema"] == step.SCHEMA
    if not ledger["compilers"]:
        return                          # the step has not run on this tree yet
    held = {}
    for path in shipped_packs():
        identity, rows = read_rows(path)
        held.setdefault(binding_digest(identity), set()).update((row["source_sha256"], row["arch"]) for row in rows)
    missing = [f"{told['compiler']} {card} {source[:12]}" for key, told in ledger["compilers"].items()
               for card, row in told["cards"].items() for source in row["sources"] if (source, card) not in held.get(key, ())]
    assert not missing, "a storm nest's first start builds these kernels again: " + ", ".join(missing[:12])
