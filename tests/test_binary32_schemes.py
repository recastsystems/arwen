"""The schemes a default run computes in binary32, and the name that keeps one in binary64 (gpuwm.fp32_named.SCHEMES).

THE BREAKAGE THIS PREVENTS: up to 3.1.4 these schemes ran in binary64 on every default run, and on a card that does 64-bit
arithmetic at 1/64 of the 32-bit rate a user waited two to six times as long for them.  One that drops off the list, or whose
unit gains a kernel nobody listed, goes back to that without a word.
"""
from pathlib import Path
from types import SimpleNamespace

import pytest

from gpuwm import fp32, fp32_source
from gpuwm.core import kernels, regional_speed as rs
from gpuwm.fp32_named import SCHEMES
from gpuwm.io import restart_continuation as going_on

UNITS = sorted(name for name, scheme in SCHEMES.items() if scheme.kernels)


@pytest.fixture(autouse=True)
def a_default_run(monkeypatch):
    for name in ("GPUWM_NUMERICS", "GPUWM_WRF_EXACT", fp32.ENV, fp32.KEEP_ENV):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv(rs.FAST_DEFAULTS_ENV, "1")
    monkeypatch.setattr(fp32, "_HELD", [])
    monkeypatch.setattr(rs, "_adjoint_attached", lambda: False)
    monkeypatch.setattr("gpuwm.numerics._mode", None)
    assert fp32.active()


def _as_written(source):
    return fp32_source.MARKER not in fp32.source_for(source)


def _unit(name):
    return (Path(kernels.__file__).parent / f"{name}.cu").read_text(encoding="utf-8")


@pytest.mark.parametrize("name", UNITS)
def test_a_default_run_takes_the_scheme_in_binary32_and_its_name_keeps_the_text(name, monkeypatch):
    source = _unit(name)
    assert fp32.named(source) and all(fp32.takes(kernel) for kernel in SCHEMES[name].kernels)
    monkeypatch.setenv(fp32.KEEP_ENV, name)
    assert not fp32.named(source) and _as_written(source)
    assert not any(fp32.takes(kernel) for kernel in SCHEMES[name].kernels)
    others = [other for other in UNITS if other != name]
    assert all(fp32.named(_unit(other)) for other in others)
    assert fp32.record()["kept_in_binary64"] == [name]


@pytest.mark.parametrize("name", UNITS)
def test_strict_numerics_and_the_exact_mode_compile_the_schemes_text(name, monkeypatch):
    source = _unit(name)
    with monkeypatch.context() as m:
        m.setenv("GPUWM_WRF_EXACT", "1")
        assert _as_written(source)
    monkeypatch.setenv("GPUWM_NUMERICS", "strict")
    assert _as_written(source)


def test_every_scheme_is_picked_by_a_setting_and_by_no_other_scheme():
    picks = [(scheme.setting, scheme.value) for scheme in SCHEMES.values()]
    assert len(set(picks)) == len(picks)
    held = [kernel for scheme in SCHEMES.values() for kernel in scheme.kernels | scheme.beside]
    assert len(set(held)) == len(held) and not set(held) & set(fp32.WRONG_IN_BINARY32)


def test_a_name_that_is_no_scheme_is_refused_at_the_door():
    """A misspelt name left the run in binary32 while its user compared it as a binary64 one."""
    with pytest.raises(ValueError, match="no scheme is called wms7"):
        rs.door({fp32.KEEP_ENV: "wms7"})
    rs.door({fp32.KEEP_ENV: ", ".join(SCHEMES).upper()})
    assert fp32.kept({fp32.KEEP_ENV: ", ".join(SCHEMES)}) == tuple(SCHEMES)


def _settings(name):
    return {SCHEMES[name].setting: SCHEMES[name].value}


def _checkpoint(monkeypatch, *headers):
    """A set of checkpoint files with these headers, as the run doors read one."""
    from gpuwm.io import restart
    files = {Path(f"d{n:02d}"): header for n, header in enumerate(headers, 1)}
    monkeypatch.setattr(restart, "tree_restart_members", lambda path: dict(enumerate(files, 1)))
    monkeypatch.setattr(restart, "read_restart_header", lambda path: files[Path(path)])
    return next(iter(files))


@pytest.fixture(autouse=True)
def no_run_before(monkeypatch):
    monkeypatch.setattr(fp32, "_BEGUN", ())


@pytest.mark.parametrize("name", sorted(SCHEMES))
def test_a_run_goes_on_in_the_width_it_began_with(name, monkeypatch):
    """THE BREAKAGE THIS PREVENTS: a forecast begun by 3.1.4 would have gone on in 32 bits from its checkpoint."""
    old = {"config": _settings(name)}                    # as 3.1.4 and before wrote it
    run = SimpleNamespace(**_settings(name))
    entry = going_on.header_widths(run)
    assert entry == {going_on.WIDTHS_KEY: [name]}        # a new run
    going_on.keep_settings(None, _checkpoint(monkeypatch, old, {"domain_lifecycle": "NOT_STARTED"}), None)
    assert not fp32.scheme_in_binary32(name) and fp32.kept() == (name,) and going_on.header_widths(run) == {}
    assert all(_as_written(_unit(name)) for _ in SCHEMES[name].kernels)
    line, = going_on.other_widths({1: old})
    assert "Goes on in 64 bits, as the run began" in line and SCHEMES[name].title in line and f"{fp32.ENV}=1" in line
    monkeypatch.setenv(fp32.ENV, "1")                    # the user's word goes over it
    assert fp32.scheme_in_binary32(name) and "in 32 bits from here on" in going_on.other_widths({1: old})[0]
    monkeypatch.delenv(fp32.ENV)
    going_on.keep_settings(None, None, None)             # the next run of this process is a new one
    assert fp32.scheme_in_binary32(name)


@pytest.mark.parametrize("name", sorted(SCHEMES))
def test_a_run_begun_in_32_bits_goes_on_so_and_says_when_it_does_not(name, monkeypatch):
    new = {"config": _settings(name), **going_on.header_widths(SimpleNamespace(**_settings(name)))}
    going_on.keep_widths(_checkpoint(monkeypatch, new))
    assert fp32.scheme_in_binary32(name) and going_on.other_widths({1: new}) == []
    monkeypatch.setenv(fp32.KEEP_ENV, name)
    line, = going_on.other_widths({1: new})
    assert "in 64 bits from here on" in line
    assert going_on.other_widths({1: {"config": _settings(name)}}) == []


def test_a_nest_computed_by_itself_goes_on_in_its_width(monkeypatch):
    """Its checkpoint names no tree, and its door reads the settings of one domain (nest_settings)."""
    from gpuwm.io import restart
    name = next(iter(SCHEMES))
    path = _checkpoint(monkeypatch, {"config": _settings(name)})
    def no_tree(path): raise restart.RestartMismatchError("declares no domain_ids")
    monkeypatch.setattr(restart, "tree_restart_members", no_tree)
    monkeypatch.setattr(going_on, "named_in", lambda config: {1: frozenset()})
    monkeypatch.setattr(going_on, "_ran_otherwise", lambda header, run, path: {})
    monkeypatch.setattr(going_on, "_at_values", lambda run, values, header: run)
    assert going_on.nest_settings(path, None, "child.toml") == {} and not fp32.scheme_in_binary32(name)


def test_a_run_without_one_of_them_writes_and_says_nothing():
    plain = {"mp_physics": 8, "bl_pbl_physics": 5}
    assert going_on.header_widths(SimpleNamespace(**plain)) == {} and going_on.other_widths({1: {"config": plain}}) == []


@pytest.mark.parametrize("head", ["void", "__launch_bounds__(64) void", "void __launch_bounds__(GF_BLOCK)",
                                  "void __launch_bounds__(BLOCK * (2 + 1), 2)"])
def test_a_kernels_name_is_read_beside_its_launch_bounds(head):
    """The Grell-Freitas lane kernel, ``void __launch_bounds__(...) gfl_lane_columns(``, was read as one named
    ``__launch_bounds__``: named for binary32 it would have stayed in binary64 without a word."""
    from gpuwm import fp32
    text = f'extern "C" __global__ {head} gfl_lane_columns(const float *a, float *b) {{ b[0] = a[0]; }}\n'
    assert fp32._ENTRY.findall(text * 2) == ["gfl_lane_columns"] * 2
