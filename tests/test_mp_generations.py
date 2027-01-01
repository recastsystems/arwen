"""WRF v4.8.0 generations of NTU (mp 56) and UDM (mp 27): the breakages
these tests prevent are (1) the v4.8.0 selection compiling the v4.7.1
arithmetic because a source anchor moved, (2) the v4.7.1 selection no longer
compiling today's frozen source, and (3) a checkpoint continuing across a
generation change.  CPU only; the word replays live in tools/*_oracle."""
from __future__ import annotations

import sys

import pytest

from gpuwm import mp_generations as g
from gpuwm.config import ConfigurationRefused, RunConfig


def _cfg(**kw) -> RunConfig:
    return RunConfig(nx=6, ny=4, nz=5, dx=2000, dy=2000, ztop=8000, dt=1,
                     run_seconds=0, moist=True, **kw)


def _expected_by_wrf(monkeypatch):
    from pathlib import Path
    tool = Path(__file__).resolve().parents[1] / "tools" / "ntu_wrf471_oracle"
    monkeypatch.syspath_prepend(str(tool))
    for name in ("build", "generate"):      # the packaging tool of the same name, imported by another test, is not this one
        monkeypatch.delitem(sys.modules, name, raising=False)
    import generate
    return generate.EXPECTED_BY_WRF


def _transcription(source: str) -> list[str]:
    """The f2cu.py block inside the composed ntu.cu, as lines."""
    begin = "// ---- BEGIN transcription (f2cu.py) ----\n"
    rest = source.split(begin, 1)[1]
    return rest.split("// ---- END transcription ----\n", 1)[0].splitlines(True)


#: f2cu.py's v4.7.1 -> v4.8.0 transcription diff (generate.py --wrf 4.8.0,
#: pinned in EXPECTED_BY_WRF) is one statement moved six lines down, after
#: the riming density clamp.  The shipped block differs from f2cu's output
#: only in A146's __fdiv_rn spelling of literal divisions, so the same move
#: applied to it must give the v4.8.0 composition.
F2CU_480_RATIO_DISPLACEMENT = 6


def test_ntu_480_moves_the_statement_f2cu_moves(monkeypatch):
    from gpuwm.core.ntu import module_source
    expected = _expected_by_wrf(monkeypatch)
    assert set(expected) == {"4.7.1", "4.8.0", "4.8.1"} and all(expected.values())
    old = _transcription(module_source(64, version="wrf_471"))
    new = _transcription(module_source(64, version="wrf_480"))
    assert old.count(g._NTU_RATIO) == 1
    at = old.index(g._NTU_RATIO)
    moved = old[:at] + old[at + 1:]
    moved.insert(at + F2CU_480_RATIO_DISPLACEMENT, g._NTU_RATIO)
    assert moved == new
    # Outside the moved statement the two compositions are the same text.
    whole_old = module_source(64, version="wrf_471")
    whole_new = module_source(64, version="wrf_480")
    assert whole_old.replace(g._NTU_RATIO, "") == whole_new.replace(g._NTU_RATIO, "")


def _divisions_as_written(text: str) -> str:
    """A146's ``__fdiv_rn(a, C)`` as f2cu.py writes it: ``a / C``."""
    name, out, at = "__fdiv_rn(", [], 0
    while (start := text.find(name, at)) >= 0:
        depth, comma, end = 0, None, start + len(name)
        while depth or text[end] != ")":
            depth += (text[end] == "(") - (text[end] == ")")
            comma = end if text[end] == "," and not depth else comma
            end += 1
        out += [text[at:start], _divisions_as_written(text[start + len(name):comma]), " / ", text[comma + 1:end].strip()]
        at = end + 1
    return "".join(out) + text[at:]


@pytest.mark.parametrize("version, release", [("wrf_480", "4.8.0"), ("wrf_481", "4.8.1")])
def test_ntu_is_the_statements_of_the_release_it_names(monkeypatch, version, release):
    """The composition, statement for statement, is f2cu.py's transcription of that release's module_mp_ntu.F."""
    import hashlib
    from gpuwm import numerics
    from gpuwm.core.ntu import module_source
    _expected_by_wrf(monkeypatch)
    import generate
    monkeypatch.setattr(numerics, "mode", lambda: "strict")
    # The ends of four searches are written anew after the composition, with the same values.
    monkeypatch.setattr("gpuwm.core.ntu_corrections.loops_end_by_their_condition", lambda source: source)
    block = _divisions_as_written("".join(_transcription(module_source(64, version=version)))).rstrip("\n") + "\n"
    assert hashlib.sha256(generate.statements(block).encode()).hexdigest() == generate.STATEMENTS_BY_WRF[release]


def test_ntu_481_hands_the_reflectivity_what_it_needs(monkeypatch):
    """The stages a forecast runs, not only the column form the digest covers."""
    from gpuwm import numerics
    from gpuwm.core import ntu
    from gpuwm.core.ntu_corrections import ECHO_CORRECTIONS
    monkeypatch.setattr(numerics, "mode", lambda: "fast")
    old, new = (ntu.module_source(64, version=version) for version in ("wrf_480", "wrf_481"))
    assert "ntu_gamln(" in old and "ntu_gamln(" not in new
    stages = lambda text: text[text.index("void ntu_level_pre_kernel("):]
    assert "SMLF" not in stages(old)
    for volume, name in enumerate(("SMLF", "GMLF", "HMLF"), start=28):
        assert f"work[{volume}*count+at] = {name}[0];" in stages(new)
        assert f"{name}[0] = look ? 0.0f : work[{volume}*count+at];" in stages(new)
    assert (ntu.work_volumes("wrf_480"), ntu.work_volumes("wrf_481")) == (28, 31)
    assert "#define NTU_WORK_VOLUMES 31" in new and "#define NTU_WORK_VOLUMES 28" in old
    assert "if (refl) refl[at] = ntu_fmax(-60.0f, DBZM3D[0]);" in stages(new)
    # What a default run corrects of WRF's reflectivity is in both forms, and only at wrf_481.
    for name, (_, edits) in ECHO_CORRECTIONS.items():
        for _, text, *often in edits:
            assert new.count(text) == often[0], name
            assert text not in old, name
    assert ntu.module_key(64, "wrf_481") != ntu.module_key(64, "wrf_480") != ntu.module_key(64, "wrf_471")


def test_ntu_471_is_todays_source_byte_for_byte():
    from gpuwm.core.kernels import module_source_int_defines
    base = module_source_int_defines("ntu", (("NTU_KMAX", 64),))
    assert g.ntu_source(base, "wrf_471") is base


def test_udm_480_adds_hail_deposition_and_zeroed_fall_densities():
    from gpuwm.core.udm import module_source
    old = module_source(64, "wrf_471")
    new = module_source(128, "wrf_480")
    assert "-phdep[0+(k-(kts))*(1)]);" not in old
    assert new.count("-phdep[0+(k-(kts))*(1)]);\n") == 1
    for name in ("denqh", "denqg"):
        zero = f"{name}[0+(udmslice0-(kts))*(1)] = 0.f;"
        assert zero not in old and new.count(zero) == 1
    assert "#define UDM_COLUMN_KMAX 128" in new


def test_udm_481_lets_every_trace_of_rain_fall_and_stay():
    from gpuwm.core.udm import module_source
    old, new = module_source(64, "wrf_480"), module_source(64, "wrf_481")
    assert old.count("if((denqr[0+(k-(kts))*(1)]>qrmin)) {") == 1 and "if((denqr[0+(k-(kts))*(1)]>qrmin)) {" not in new
    assert len(old.splitlines()) - len(new.splitlines()) == 10
    rain = "qrs[0+(k-(kts))*(1)+(i-(its))*(1*((kte)-(kts)+1))+(1-(1))*(1*((kte)-(kts)+1)*((ite)-(its)+1))]"
    assert new.count(f"if(({rain}>0.f)) {{") == old.count(f"if(({rain}>0.f)) {{") + 1
    assert new.count(f"if(({rain}>qrmin)) {{") == old.count(f"if(({rain}>qrmin)) {{") - 1


def test_udm_471_is_the_loaders_source():
    from gpuwm.core import column_workspace, kernels
    from gpuwm.core.udm import module_source
    assert module_source(64, "wrf_471") == kernels.module_source("udm")
    assert module_source(256, "wrf_471") == kernels.module_source_int_defines(
        "udm", column_workspace.unit_defines("udm", 256))


@pytest.mark.parametrize("compose", [
    lambda text: g.ntu_source(text, "wrf_480"),
    lambda text: g.udm_header(text, "wrf_480"),
    lambda text: g.wdm7_source(text, "wrf_481")])
def test_a_moved_anchor_refuses_rather_than_compiles_old_arithmetic(compose):
    with pytest.raises(RuntimeError, match="anchor"):
        compose("// no WRF statements here\n")


def test_unknown_generation_is_refused_by_name():
    with pytest.raises(ValueError, match="ntu_version"):
        g.ntu_source("", "wrf_461")
    with pytest.raises(ConfigurationRefused, match="udm_version"):
        from gpuwm.config import validate_run_config
        validate_run_config(_cfg(mp_physics=27, udm_version="wrf_461"))


@pytest.mark.parametrize("mp_physics,selector", [(56, "ntu_version"), (27, "udm_version")])
def test_selector_binds_only_its_scheme_at_the_new_generation(mp_physics, selector):
    values = {"mp_physics": mp_physics, "ntu_version": "wrf_480", "udm_version": "wrf_480"}
    g.drop_inactive(values)
    assert values == {"mp_physics": mp_physics, selector: "wrf_480"}
    values = {"mp_physics": mp_physics, selector: "wrf_471"}
    g.drop_inactive(values)
    assert values == {"mp_physics": mp_physics}


def test_restart_identity_follows_the_generation():
    from gpuwm.checkpoint_identity import MICROPHYSICS_ALGORITHM_IDENTITIES as table
    for mp_physics, selector in ((56, "ntu_version"), (27, "udm_version")):
        old = _cfg(mp_physics=mp_physics, **{selector: "wrf_471"})
        new = _cfg(mp_physics=mp_physics, **{selector: "wrf_480"})
        assert g.microphysics_algorithm_identity(old, table[mp_physics]) == table[mp_physics]
        assert "wrf480" in g.microphysics_algorithm_identity(
            new, table[mp_physics]).replace("v4.8.0", "wrf480")
    other = _cfg(mp_physics=8)
    assert g.microphysics_algorithm_identity(other, table[8]) == table[8]


def test_a_wrf_47_namelist_imports_the_previous_generation():
    from gpuwm.namelist_import import wrf_release_generations
    selected = wrf_release_generations("4.7.1")
    assert selected["ntu_version"] == selected["udm_version"] == "wrf_471"
    selected = wrf_release_generations("4.8.0")
    assert selected["ntu_version"] == selected["udm_version"] == selected["wdm7_version"] == "wrf_480"


def test_a_wrf_481_namelist_imports_its_own_ntu():
    from gpuwm.config import validate_run_config
    from gpuwm.namelist_import import wrf_release_generations
    assert wrf_release_generations("4.8.1")["ntu_version"] == "wrf_481"
    assert RunConfig.__dataclass_fields__["ntu_version"].default == "wrf_481"
    validate_run_config(_cfg(mp_physics=56))
    identities = {row["restart_algorithm_identity"] for row in g.GENERATIONS["ntu_version"].values()}
    assert len(identities) == 3


def test_wdm7_481_adds_wet_growth_and_leaves_the_forecasts_rain_fall():
    from gpuwm.core.wdm6 import _wdm7_module_source
    tier = (("WDM6_KMAX", 64), ("WDM_HAIL", 1))
    old, new = (_wdm7_module_source(tier, v) for v in ("wrf_480", "wrf_481"))
    from gpuwm.core import kernels
    assert old == kernels.module_source_int_defines("wdm7", tier)
    assert "phacw + phacr < 0.95f" in new and "phacw + phacr < 0.95f" not in old
    # Every old statement of the fall is still there, behind the forecast's define.
    kept = new.index("#ifdef WDM7_POSITIVE_RAIN_TRANSPORT\n" + g._WDM7_FALL)
    assert kept < new.index("float out_mass") < new.index("pgaci = 0.0f; pgacs = 0.0f;")


def test_wdm7_selector_is_silent_at_the_code_every_older_run_had():
    from gpuwm.checkpoint_identity import MICROPHYSICS_ALGORITHM_IDENTITIES as table
    values = {"mp_physics": 26, "wdm7_version": "wrf_480"}
    g.drop_inactive(values)
    assert values == {"mp_physics": 26}
    values = {"mp_physics": 26, "wdm7_version": "wrf_481"}
    g.drop_inactive(values)
    assert values["wdm7_version"] == "wrf_481"
    old, new = _cfg(mp_physics=26, wdm7_version="wrf_480"), _cfg(mp_physics=26)
    assert g.microphysics_algorithm_identity(old, table[26]) == table[26]
    assert g.microphysics_algorithm_identity(new, table[26]) != table[26]


@pytest.mark.parametrize("arithmetic", ["strict", "fast"])
@pytest.mark.parametrize("version", ["wrf_471", "wrf_480", "wrf_481"])
def test_no_search_of_ntu_is_left_from_inside_its_loop(monkeypatch, version, arithmetic):
    from gpuwm import numerics
    from gpuwm.core.ntu import module_source
    monkeypatch.setattr(numerics, "mode", lambda: arithmetic)
    source = module_source(64, version=version)
    def body(head):
        return source[source.index(head):].split("\n}\n", 1)[0]
    for head in ("double ntu_guess_rc(double XAFRC, double* TBLXA, double* TBLRC) {",
                 "void ntu_cfg(float& GAMMCF, float A, float X, float& GLN) {",
                 "void ntu_gser(float& GAMSER, float A, float X, float& GLN) {"):
        assert "goto" not in body(head), head
    search = body("void ntu_find_rc0(double XAFRC, float* CMODE, float* CSTDV, float* WMAS, float& RC, double* TBLXA, double* TBLRC) {")
    loop = search[search.index("ntu_hi_i = ITERMAX"):]
    assert "return;" not in loop and "!(flat | found)" in loop
