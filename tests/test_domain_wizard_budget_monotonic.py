"""A larger card must buy a larger domain, and a bound that binds must say so.

`_MAX_SCALE` was an undocumented ceiling on the wizard's scale bisection.  Its
sibling `_MIN_SCALE` carries a full rationale in the source ("the smallest
layout that still hosts the deepest ladder with full Davies/blend clearance");
`_MAX_SCALE` carried none, and was introduced in the wizard's first commit with
no justification.  At 8.0 it bound for every single-domain budget at or above
64 GiB, so 64, 96 and 180 GiB all emitted the identical 880x704 root while
reporting a comfortable fit -- a 180 GiB card sized like a 64 GiB one, with the
difference silently unused.

The bug was invisible from any single invocation.  Nothing in the wizard's
output distinguished "this is the largest grid your budget affords" from "this
is the largest grid I was willing to consider", which is why it survived until
someone ran the wizard twice at different budgets and compared.

Both properties are tested here: budgets buy grids, and saturation is audible.
"""
from __future__ import annotations

import datetime
import math
import sys
import tomllib

import pytest

from gpuwm import domain_wizard as dw

GIB = 1024 ** 3

PROJECTION = {
    "map_proj": "lambert", "ref_lat": 39.0, "ref_lon": -98.0,
    "truelat1": 33.0, "truelat2": 45.0, "stand_lon": -98.0,
}


NSSL = "nssl2-mp18-ysu-mm5-noah-kf-rte-rrtmgp-wrf-comparison-candidate-v1"


def _a_computer_with(monkeypatch, gib: int) -> None:
    """One of ``gib`` GB of main memory, an eighth of it in use."""
    from gpuwm.core import preflight, streaming
    monkeypatch.setattr(streaming, "_host_total_bytes", lambda: gib * GIB)
    monkeypatch.setattr(preflight, "host_available_bytes", lambda *a, **k: gib * 7 // 8 * GIB)


def _fit(ladder: str, gib: float, stop: dict | None = None):
    return dw.fit_ladder(
        ladder=ladder, free_bytes=int(gib * GIB), vram_gib=float(gib),
        hours=6, start_time=datetime.datetime(2026, 8, 2, 0, 0),
        projection=PROJECTION, source="gfs", name="budget-monotonic",
        stop_out=stop)


@pytest.mark.parametrize("ladder", ["12", "12-3"])
def test_a_larger_budget_buys_more_grid_until_a_named_bound_binds(
        ladder: str, capsys) -> None:
    """The property the cap violated, across the range real cards span.

    Restated in 2.5.0, because memory stopped being the only bound the
    fit answers to.  A 12 km root sized for a 64 GiB card spans more
    longitude than one crop of a global source can serve, and the fit
    now shrinks against that limit instead of emitting a layout its own
    emission would refuse.  Restated again in 2.7.3, which gave the
    POINT fit two bounds of its own -- the extent a centre with no
    extent is sized to, and the projection's polar envelope -- so the
    stall on this ladder is now request-shaped and arrives sooner.  So
    saturation is legitimate here -- what is not legitimate, and what
    this file exists for, is saturation nobody can see.  Every stall
    must therefore be REPORTED, and a bigger card must buy more grid up
    to the point where one does.

    Reported, not warned: the two request-shaped bounds are the DEFAULT
    sizing of a request that carries no extent, so they bind on the
    ordinary mid-latitude point on any card from about 16 GiB up, and a
    stderr ``warning:`` on the normal case is its own defect (it turned
    ``tests/test_go_chain.py`` red on the door's default emission).  The
    fit hands the bound to its caller in ``stop_out`` and the door
    states it as one line of plan summary; a source-shaped ceiling,
    which is not the normal case, keeps its warning.  Both are visible,
    which is the property this file is about.
    """
    budgets = (32, 48, 64, 96, 180)
    cells, spoke = {}, {}
    for gib in budgets:
        stop: dict = {}
        dims, _ = _fit(ladder, gib, stop)
        nx, ny = dims[0]
        cells[gib] = nx * ny
        spoke[gib] = ("not the card" in capsys.readouterr().err
                      or bool(stop))
    pairs = list(zip(budgets, budgets[1:]))
    silent_stall = [(a, b) for a, b in pairs
                    if cells[b] <= cells[a] and not spoke[b]]
    assert not silent_stall, (
        f"ladder {ladder}: a bigger budget bought no more grid at "
        f"{silent_stall} and the wizard said nothing about why; "
        f"cells by budget = {cells}")


def test_the_stall_announcement_is_not_simply_always_on(capsys) -> None:
    """The control the test above needs to mean anything.

    "Every stall is announced" is satisfied by a wizard that announces
    at every size and never grows, so one pair has to grow on memory
    alone, silently.  A two-level ladder is that pair on both platforms:
    its 3 km nest keeps the root well short of every non-memory bound,
    so the card is what binds there whether or not the peak envelope
    carries the Windows WDDM floor.

    The pair moved down a tier in 2.7.3, from 32 -> 64 to 16 -> 32 GiB.
    The point fit gained a maximum extent that a 64 GiB two-level ladder
    now reaches (its root wanted 7,800 km), so that end of the old pair
    is no longer a memory-bound one and would have proved the opposite
    of what this control is for.  Both budgets here are well inside
    every non-memory bound, which is the property the control needs.
    """
    small_stop, large_stop = {}, {}
    small, _ = _fit("12-3", 16, small_stop)
    assert "not the card" not in capsys.readouterr().err
    assert small_stop == {}
    large, _ = _fit("12-3", 32, large_stop)
    assert "not the card" not in capsys.readouterr().err
    assert large_stop == {}
    assert large[0][0] * large[0][1] > small[0][0] * small[0][1], (
        f"a 32 GiB budget bought no more grid than 16 GiB: "
        f"{large[0]} vs {small[0]}")


def test_the_scale_ceiling_does_not_bind_at_any_real_card_size() -> None:
    """180 GiB is the largest accelerator this project has been asked about.

    If the ceiling ever binds again the wizard silently under-sizes, so this
    pins the ceiling above what the largest budget actually wants rather than
    pinning a particular number -- a future card may legitimately want more.

    The bound that stops this ladder is now the point fit's maximum
    extent, which is reported; what must never stop it is the
    unreported bracket.
    """
    dims, _ = _fit("12", 180)
    nx, _ = dims[0]
    wanted = nx / 110.0
    assert wanted < dw._MAX_SCALE * 0.95, (
        f"a 180 GiB budget wants scale ~{wanted:.2f} against a ceiling of "
        f"{dw._MAX_SCALE}: the ceiling is binding and the wizard is "
        "under-sizing large cards")


def test_min_scale_still_bounds_the_search_from_below() -> None:
    """Raising the ceiling must not disturb the floor, which is essential."""
    assert dw._MIN_SCALE == 0.55
    assert dw._dims_for_scale(dw._MIN_SCALE, ())[0] == (60, 48)


@pytest.mark.skipif(sys.platform == "win32",
                    reason="the Windows pool floor is another price curve")
# 20 GiB once found 30 % more grid above its first refusal.  With 3.0.20's
# prices the first refusal is already the largest layout: on a host pinned to
# 128 GiB and 8 CPUs, 16, 18, 20, 22, 24 and 28 GiB cards each searched to the
# layout their first refusal gave (20 GiB: 316 x 254 both), on a test host since
# the merge of fix/arwen-defaults (5fa5ae8794; 252 x 202 first before it) and
# on the four-card machine before it.  What stays is that the search never
# returns less than the first refusal.
@pytest.mark.parametrize("gib, gain", [(20, 1.0), (24, 1.0)])
def test_a_larger_nested_layout_that_fits_is_taken(
        gib: int, gain: float, tmp_path, monkeypatch, capsys) -> None:
    """24 GB got 322 x 258 while 386 x 310, 44 % larger, priced lower.

    The price is not monotone in size: the column workspaces are cut to
    what the card has left, so a larger layout can come back under the
    budget the bisection stopped at.
    """
    from gpuwm.cli import main

    def columns(name: str) -> int:
        out = tmp_path / name
        assert main(["domain", "--point=35.3,-97.5", "--vram-gib", str(gib),
                     "--root-dx", "3", "--chain", "3", "--source", "hrrr",
                     "--cycle", "2026-07-29T18", "--hours", "6",
                     "--out", str(out)]) == 0, capsys.readouterr()
        root = tomllib.loads(out.read_text(encoding="utf-8"))["domain"][0]
        return root["nx"] * root["ny"]

    chosen = columns("searched.toml")
    monkeypatch.setattr(dw, "_RESCAN_STEPS", 0)
    assert chosen >= gain * columns("first-refusal.toml")


@pytest.mark.parametrize("profile", [
    NSSL, "thompson-mp8-mynn-mynn-ruc-rte-rrtmgp-v1",
    "thompson-mp28-mynn-gsd41-mynn-ruc-rrtmg-legacy-v1"])
@pytest.mark.parametrize("gib", [10.0, 12.0])
def test_tiles_are_planned_in_the_memory_the_search_may_fill(monkeypatch, profile, gib) -> None:
    """A plan of tiles fills what it is given.  Given the whole budget it came out above the search's bound, and
    12 GB were offered 1060 x 848 at 3 km with NSSL where 10 GB got 1226 x 980."""
    _planned_in_its_room(monkeypatch, profile, gib, (1060, 848))


@pytest.mark.parametrize("gib", [8.0, 9.0, 10.0, 11.0, 12.0])
def test_the_loader_leaves_room_for_a_window_on_every_card(monkeypatch, gib) -> None:
    """The slab that fills the store is sized to what the plan may spend, with the price that judges it.  Sized to more,
    2000 x 1600 with NSSL ran on 8 and on 12 GB and was refused on 9, 10 and 11."""
    _planned_in_its_room(monkeypatch, NSSL, gib, (2000, 1600))


@pytest.mark.parametrize("gib", [8.0, 9.0, 10.0, 11.0, 12.0, 16.0])
def test_a_tiling_that_main_memory_has_room_for_is_found(monkeypatch, gib) -> None:
    """The best tile for a 10 GB card left a ragged row of 11 GB between the windows of 1760 x 1408, for which 64 GB of
    main memory have no room, and the domain was refused that ran on 8 GB."""
    _planned_in_its_room(monkeypatch, NSSL, gib, (1760, 1408), main_memory=64)


@pytest.mark.parametrize("main_memory", [32, 64])
def test_a_domain_past_the_main_memory_is_refused_by_that_name(monkeypatch, main_memory) -> None:
    """2000 x 1600 runs in tiles on 6 GB beside 128 GB of main memory, and not beside 32 or 64."""
    with pytest.raises(dw.DomainFitError) as refusal:
        _planned_in_its_room(monkeypatch, NSSL, 6.0, (2000, 1600), main_memory=main_memory)
    assert refusal.value.resource == "host"


def _planned_in_its_room(monkeypatch, profile, gib, dims, main_memory=128) -> None:
    _a_computer_with(monkeypatch, main_memory)
    monkeypatch.setenv("GPUWM_NUMERICS", "fast")             # as `gpuwm domain` and the run have it
    text = dw.render_config(
        name="look", start_time=datetime.datetime(2026, 8, 2), hours=6, projection=PROJECTION, dims=[dims],
        ratios=(), fetch_hints=dw._candidate_fetch_hints("gfs"), case_data=None, root_dx_m=3000.0, profile=profile,
        tiles="auto", clock="adaptive")
    free = int(dw.card_assumed_free_gib(gib) * GIB)
    budget = dw.sizing_budget_bytes(None, free_bytes=free, vram_gib=gib, forcing_interval_seconds=10800.0)
    phases = dw._sizing_phases(
        dw.experiment_from_text(text, source="<look>"), free_bytes=free, vram_gib=gib, source="gfs",
        forcing_interval_seconds=10800.0, leave_headroom=True, tiles_room=True)
    assert phases.streamed is not None
    assert phases.peak_envelope_bytes <= budget - dw.fit_headroom_bytes(budget)


def test_more_memory_never_ends_at_a_smaller_domain(monkeypatch) -> None:
    """Every card from 6 to 96 GB, on a price that falls again past some sizes, as the real one does."""
    from types import SimpleNamespace
    sizes: dict = {}

    def price(exp, **_):
        nx, ny = exp.dims[0]
        dips = 0.35 * abs(math.sin(nx / 37.0)) + 0.25 * abs(math.sin(nx / 211.0))
        return SimpleNamespace(peak_envelope_bytes=int((1.0 + nx * ny / 4.0e4 * (1.0 + dips)) * GIB),
                               forecast=SimpleNamespace(envelope_intercept_bytes=0),
                               preparation_ram=None, host_available_bytes=None)

    monkeypatch.setattr(dw, "_sizing_phases", price)
    monkeypatch.setattr(dw, "_host_preparation_over_fit_target", lambda phases: None)
    for gib in range(6, 97):
        dims, _ = dw.fit_ladder(
            ratios=(), root_dx_m=3000.0, free_bytes=gib * GIB, vram_gib=float(gib), hours=6,
            start_time=datetime.datetime(2026, 8, 2), projection=PROJECTION, source="gfs", name="order",
            candidate_builder=lambda dims: SimpleNamespace(dims=dims, domains=()))
        sizes[gib] = dims[0][0] * dims[0][1]
    cells = list(sizes.values())
    assert cells == sorted(cells) and cells[-1] > 4 * cells[0], sizes


@pytest.mark.parametrize("by_loader", [True, False])
def test_a_size_set_by_main_memory_says_so(monkeypatch, by_loader) -> None:
    """The sizing line shows the card's room.  With 32 GB of main memory a 6 GB card got 1184 x 946 where 128 GB gave
    2000 x 1600, and nothing named the reason."""
    from types import SimpleNamespace

    def price(exp, **_):
        nx, ny = exp.dims[0]
        if by_loader and nx * ny > 1.2e6:
            raise dw.DomainFitError("the store does not fit", resource="host")
        return SimpleNamespace(peak_envelope_bytes=2 * GIB, forecast=SimpleNamespace(envelope_intercept_bytes=0),
                               preparation_ram=None, host_available_bytes=None, cells=nx * ny)

    monkeypatch.setattr(dw, "_sizing_phases", price)
    monkeypatch.setattr(dw, "_host_preparation_over_fit_target",
                        lambda phases: "over" if phases.cells > 1.2e6 else None)
    stop: dict = {}
    dims, _ = dw.fit_ladder(
        ratios=(), root_dx_m=3000.0, free_bytes=6 * GIB, vram_gib=6.0, hours=6, stop_out=stop,
        start_time=datetime.datetime(2026, 8, 2), projection=PROJECTION, source="gfs", name="main-memory",
        candidate_builder=lambda dims: SimpleNamespace(dims=dims, domains=()))
    assert 1.1e6 < dims[0][0] * dims[0][1] <= 1.2e6
    assert stop["scope"] == dw.HOST_MEMORY_SCOPE and "main memory" in stop["reason"]


RTE = "thompson-mp8-mynn-mynn-ruc-rte-rrtmgp-v1"
DEFAULT = "thompson-mp28-mynn-gsd41-mynn-ruc-rrtmg-legacy-v1"


@pytest.mark.parametrize("profile", [DEFAULT, RTE, NSSL])
@pytest.mark.parametrize("gib, dims, levels", [
    (8, (354, 284), 49), (12, (548, 438), 49), (16, (400, 320), 80), (24, (560, 448), 80), (32, (900, 720), 49),
    (96, (1000, 800), 100)])
def test_a_card_with_fewer_processors_is_never_dearer(monkeypatch, profile, gib, dims, levels) -> None:
    """A size is priced on the largest card of its memory.  That answer holds for the others of the size only if what
    fits it fits each of them.  Below the search's room the price may move either way: the run fills it."""
    from gpuwm.core.preflight import DeviceLocalMemoryProfile
    _a_computer_with(monkeypatch, 128)
    monkeypatch.setenv("GPUWM_NUMERICS", "fast")
    monkeypatch.setenv("GPUWM_FAST_DEFAULTS", "1")
    exp = dw.experiment_from_text(dw.render_config(
        name="look", start_time=datetime.datetime(2026, 8, 2), hours=6, projection=PROJECTION, dims=[dims],
        ratios=(), fetch_hints=dw._candidate_fetch_hints("gfs"), case_data=None, root_dx_m=3000.0, profile=profile,
        tiles="off", clock="adaptive", nz=levels), source="<look>")
    free = int(dw.card_assumed_free_gib(gib) * GIB)
    room = free - dw.EXTERNAL_MARGIN_BYTES
    room -= dw.fit_headroom_bytes(room)
    prices = {processors: max(room, dw._sizing_phases(
        exp, free_bytes=free, vram_gib=gib, source="gfs", forcing_interval_seconds=10800.0, leave_headroom=True,
        profile=DeviceLocalMemoryProfile("a card", processors, 1536, 1024)).peak_envelope_bytes)
        for processors in range(40, 201, 16)}
    assert list(prices.values()) == sorted(prices.values()), prices


@pytest.mark.parametrize("levels", [49, 80, 128])
def test_a_card_with_more_memory_is_never_offered_a_smaller_domain(monkeypatch, levels) -> None:
    """From 23 GiB on the boundary layer of a whole domain is one launch.  Priced with it alone, 24 GB were offered
    fewer cells at 80 levels than 20 GB."""
    _a_computer_with(monkeypatch, 128)
    monkeypatch.setenv("GPUWM_NUMERICS", "fast")
    cells = {}
    for gib in (8., 12., 16., 20., 22.9, 23., 24., 32., 48.):
        dims, _ = dw.fit_ladder(
            ratios=(), root_dx_m=3000.0, free_bytes=int(dw.card_assumed_free_gib(gib) * GIB), vram_gib=gib, hours=6,
            start_time=datetime.datetime(2026, 8, 2), projection=PROJECTION, source="gfs", name="order",
            profile=DEFAULT, nz=levels)
        cells[gib] = dims[0][0] * dims[0][1]
    assert list(cells.values()) == sorted(cells.values()), cells
