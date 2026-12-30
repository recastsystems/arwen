"""A radiation call the card has no room for is made again in half the width, and every scheme says whether it does so.

With RRTM longwave the width came from half of the free memory, once. A child of 200 x 200 x 129, let in with 7,128 MiB
free, ended in its first radiation call: the memory pool had that half in pieces. A storm nest of 450 x 450 x 49 born whole
on a 16 GB card ended at a later call, which found less room than the first.
"""
from __future__ import annotations

import ast
from datetime import datetime
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

import gpuwm
from gpuwm.core import rrtm_lw, rrtmgp
from gpuwm.core.radiation_width import in_a_width_that_fits, leave_card_room

START = datetime(2023, 3, 31, 22)

#: What a call does that finds no room. A new scheme gets a line here: the name of the rule in its own source, or why
#: it has none.
REPEATS = {
    "RRTMLongwaveRadiation": "columns_at_once",
    "RRTMGPRadiation": "_in_pieces_that_fit",
    "RRTMGLegacyRadiation": "_with_a_width_that_fits",
    "GFDLEtaRadiation": "in_a_width_that_fits",
    "Cam3Radiation": "in_a_width_that_fits",
}
DOES_NOT = {
    "RRTMDudhiaRadiation": "calls RRTMLongwaveRadiation, which repeats, and DudhiaShortwaveRadiation",
    "ComposedRadiation": "calls the two schemes it is made of",
    "AnalyticClearSkyRadiation": "whole planes and no array per column piece",
    "NewtonianRelaxationRadiation": "whole planes and no array per column piece",
    "DudhiaShortwaveRadiation": "whole planes and no array per column piece",
    "ColumnTableRadiation": "a width from the file or 128, never from the free memory; its excess is the kernel stack",
    "GSFCSWShortwaveRadiation": "a fixed number of columns, never from the free memory",
    "FLGRadiation": "keeps its arrays for all columns from the first call on; there is no piece to make narrower",
}


class OutOfMemoryError(MemoryError):
    pass


@pytest.fixture
def card(monkeypatch):
    """NumPy as the card, with ``room`` columns for a radiation call."""
    state = SimpleNamespace(room=800, asked=[], freed=0, capturing=False, free=2**33, unused=0, held=0, limit=0)

    def free():
        state.freed += 1

    def solve(columns, result=None):
        state.asked.append(int(columns))
        if columns > state.room:
            raise OutOfMemoryError
        return columns if result is None else result

    fake = SimpleNamespace(**{name: getattr(np, name) for name in dir(np) if not name.startswith("__")})
    fake.asnumpy = np.asarray
    fake.cuda = SimpleNamespace(memory=SimpleNamespace(OutOfMemoryError=OutOfMemoryError),
                                get_current_stream=lambda: SimpleNamespace(is_capturing=lambda: state.capturing),
                                runtime=SimpleNamespace(memGetInfo=lambda: (state.free, 2**34)))
    fake.get_default_memory_pool = lambda: SimpleNamespace(
        free_all_blocks=free, free_bytes=lambda: state.unused, total_bytes=lambda: state.held, get_limit=lambda: state.limit)
    monkeypatch.setitem(sys.modules, "cupy", fake)
    state.cp, state.solve = fake, solve
    return state


def test_the_width_is_halved_until_the_call_fits(card, capsys):
    assert in_a_width_that_fits(card.solve, 3000, least=1, cp=card.cp) == (750, 750)
    assert card.asked == [3000, 1500, 750] and card.freed == 2
    said = capsys.readouterr().err
    assert "no room for radiation in 3,000 columns" in said and "at most 750" in said
    # A multiple of the least width, and the width the call really had where it took fewer than it was allowed.
    card.asked.clear()
    assert in_a_width_that_fits(card.solve, 3000, least=64, cp=card.cp) == (704, 704)
    assert card.asked == [3000, 1472, 704]
    card.asked.clear()
    assert in_a_width_that_fits(lambda most: card.solve(min(most or 9280, 9280)), None, least=64, cp=card.cp,
                                taken=lambda: card.asked[-1])[1] == 576
    assert card.asked == [9280, 4608, 2304, 1152, 576]


def test_what_is_not_repeated(card):
    card.room = 10
    with pytest.raises(OutOfMemoryError):       # nothing narrower is left
        in_a_width_that_fits(card.solve, 128, least=64, cp=card.cp)
    assert card.asked == [128, 64]
    card.capturing = True
    with pytest.raises(OutOfMemoryError):       # a step that is being recorded
        in_a_width_that_fits(card.solve, 3000, least=1, cp=card.cp)
    assert card.asked[2:] == [3000]
    with pytest.raises(ZeroDivisionError):      # any other error
        in_a_width_that_fits(lambda width: width / 0, 3000, least=1, cp=card.cp)


def test_the_driver_keeps_its_room(card):
    """200 x 200 x 129 on 8,000 MiB: after its radiation call the pool held 3.3 GB unused and 91 MB of the card were free."""
    from gpuwm.core.rrtmg_legacy import DRIVER_ROOM_BYTES as need
    for free, limit, held, recorded, back in ((need, 0, 0, False, 0), (need - 1, 0, 0, False, 1), (need - 1, 0, 0, True, 0),
                                              (2 * need, 3 * need, 2 * need + 1, False, 1)):
        card.freed, card.free, card.limit, card.held, card.capturing = 0, free, limit, held, recorded
        leave_card_room(card.cp)
        assert card.freed == back
    leave_card_room(np)                         # NumPy in place of the card


def _air(nz, ny, nx):
    air = {name: np.ones((nz, ny, nx), "f4") for name in (
        "temperature", "pressure", "exner", "qv", "qc", "qi", "dz", "rho")}
    return {**air, "p_interface": np.ones((nz + 1, ny, nx), "f4"),
            "z_interface": np.arange(nz + 1, dtype="f4")[:, None, None] * np.ones((1, ny, nx), "f4")}


@pytest.mark.parametrize("own,nz,given_back", ((None, 49, 0), (1500, 49, 0), (None, 108, 1)))
def test_rrtm_goes_on_in_the_width_that_fitted(card, monkeypatch, own, nz, given_back):
    ny, nx = 40, 50
    grid = np.zeros((ny, nx), "f4")
    scheme = rrtm_lw.RRTMLongwaveRadiation(START, grid, grid, p_top=5000.0, icloud=0, column_chunk=own)
    monkeypatch.setattr(rrtm_lw, "_resolve_column_chunk", lambda asked, *rest: 1500)

    def solve(*, t, **rest):
        got = np.zeros((len(t), nz + 1), "f4")
        return card.solve(len(t), dict(tten=got[:, :nz], ttenc=got[:, :nz], glw=got[:, 0], olr=got[:, 0]))
    monkeypatch.setattr(rrtm_lw, "rrtm_longwave_columns", solve)
    state = SimpleNamespace(elapsed_seconds=0.0, p_top=5000.0, fnm=np.full(nz, .5, "f4"), fnp=np.full(nz, .5, "f4"))
    call = lambda: scheme(atmosphere=_air(nz, ny, nx), fields=dict(tsk=grid, emiss=grid), state=state,
                          cfg=SimpleNamespace(mp_physics=8, cu_physics=0, dt=6.0))
    card.room, card.free = 1500, 0
    call()
    assert card.asked == [1500, 500] and card.freed == given_back   # as before; a deep call leaves the driver its room
    # A later call finds less. The columns that are done stay, and the next calls keep to what fitted.
    card.asked.clear()
    card.room = 800
    call(), call()
    assert card.asked == [1500, 704, 704, 592] + [704, 704, 592] and scheme.update_count == 3


def test_rte_rrtmgp_goes_on_in_the_width_that_fitted(card, monkeypatch):
    from gpuwm.core import rrtmg_fast, rrtmg_sw
    monkeypatch.delenv("GPUWM_RRTMGP_COLUMN_CHUNK", raising=False)
    monkeypatch.setattr(rrtmg_fast, "enabled", lambda **kw: True)
    monkeypatch.setattr(rrtmgp, "_top_ladder_device", lambda: None)
    monkeypatch.setattr(rrtmg_sw, "sw_batch_free_device_bytes", lambda *a, **k: 64 * 2**30)
    grid, layers = np.zeros((200, 200), "f4"), 313
    card.room, gpoints = 1000, 256
    monkeypatch.setattr(rrtmgp, "paired_radiation", lambda *a, **k: False)

    def __call__(self, *, atmosphere, state):
        """The widths of the real call, without its solve."""
        return card.solve(rrtmgp._fitting_ordinary_chunk(
            self, rrtmgp._ordinary_column_chunk(self, layers), layers, gpoints))
    call = rrtmgp._in_pieces_that_fit(__call__)
    given = dict(atmosphere=dict(pressure=np.zeros((300, 200, 200), "f4")), state=SimpleNamespace(p_top=5000.0))
    scheme = rrtmgp.RRTMGPRadiation(START, grid, grid)
    assert call(scheme, **given) == 768 and call(scheme, **given) == 768
    assert card.asked == [3125, 1536, 768, 768]
    # A width from the user is made narrower too, where the run would end. The piece of a resident step is not.
    card.asked.clear()
    assert call(rrtmgp.RRTMGPRadiation(START, grid, grid, column_chunk=4000), **given) == 960
    assert card.asked == [4000, 1984, 960]
    card.asked.clear()
    resident = rrtmgp.RRTMGPRadiation(START, grid, grid)
    resident._column_batch = object()
    with pytest.raises(OutOfMemoryError):
        call(resident, **given)
    assert card.asked == [3125]
    # The plan keeps its width: another adapter of the run starts at it.
    assert rrtmgp._ordinary_column_chunk(rrtmgp.RRTMGPRadiation(START, grid, grid), layers) == 3125


def _cam(planned, most):
    from gpuwm.core.cam3 import Cam3Radiation
    cam = object.__new__(Cam3Radiation)
    cam.column_chunk, cam.most_columns = planned, most
    return cam


def test_cam_takes_the_columns_the_card_has_room_for(card):
    from gpuwm.core.cam3_memory import worker_bytes, worker_count
    from gpuwm.core.rrtmg_legacy import DRIVER_ROOM_BYTES
    ncol, nz, each = 40000, 49, worker_bytes(49, refresh=True)
    tile = _cam(2048, 8192)
    asked = lambda cam: cam._columns_at_once(card.cp, ncol, nz, True)
    planned, most = worker_count(ncol, 2048), worker_count(ncol, 8192)
    assert asked(tile) == most                                          # a card with room
    card.free = DRIVER_ROOM_BYTES + 5000 * each
    assert planned < asked(tile) <= 5000                                # some room: never more than there is
    # Within a budget the pool's limit counts, not the free card.
    card.free, card.limit, card.held = 2**34, 2**32, 2**32 - 3000 * each
    card.cp.get_default_memory_pool = lambda: SimpleNamespace(
        free_all_blocks=lambda: None, free_bytes=lambda: 0, used_bytes=lambda: card.held, total_bytes=lambda: card.held,
        get_limit=lambda: card.limit)
    assert planned < asked(tile) <= 3000
    card.held = 2**32 - 100 * each
    assert asked(tile) == planned                                       # no room: the plan's width stands
    card.held, card.capturing = 0, True
    assert asked(tile) == planned                                       # the card may not be asked
    card.capturing = False
    assert asked(_cam(8192, 8192)) == most and asked(_cam(512, 512)) == worker_count(ncol, 512)


@pytest.mark.parametrize("nz", (32, 49, 129))
@pytest.mark.parametrize("refresh", (False, True))
def test_a_cam_worker_is_counted_with_all_that_is_allocated_for_it(monkeypatch, nz, refresh):
    from gpuwm import numerics
    from gpuwm.core import cam3_launch, kernels
    from gpuwm.core.cam3_memory import worker_bytes
    asked = []

    def empty(shape, kind):
        asked.append(int(np.prod(shape)) * np.dtype(kind).itemsize)
        return SimpleNamespace(fill=lambda value: None)
    monkeypatch.setitem(sys.modules, "cupy", SimpleNamespace(empty=empty, uint8=np.uint8, uint64=np.uint64,
                                                             float32=np.float32, float64=np.float64))
    monkeypatch.setattr(numerics, "is_strict", lambda: True)
    monkeypatch.setattr(kernels, "get_kernel_int_defines", lambda *names: lambda *launch: None)
    cam3_launch.launch_columns(nz, None, [np.zeros((64, 1), "f4")], 64, refresh=refresh)
    assert sum(asked) == 64 * worker_bytes(nz, refresh=refresh)


def _schemes():
    """Every radiation adapter of the package, by name, with its source."""
    found = {}
    for path in sorted(Path(gpuwm.__file__).parent.rglob("*.py")):
        text = path.read_text(encoding="utf-8")
        if "atmosphere" not in text or "adiation" not in text:
            continue
        for node in ast.walk(ast.parse(text)):
            if not isinstance(node, ast.ClassDef):
                continue
            call = next((f for f in node.body if isinstance(f, ast.FunctionDef) and f.name == "__call__"), None)
            if call is None or "atmosphere" not in {a.arg for a in call.args.args + call.args.kwonlyargs}:
                continue
            source = "\n".join(text.splitlines()[node.lineno - 1:node.end_lineno])
            if "Radiation" in node.name or "RadiationResult" in source:
                found[node.name] = source
    return found


def test_every_radiation_scheme_says_what_a_call_without_room_does():
    found = _schemes()
    new = sorted(set(found) - set(REPEATS) - set(DOES_NOT))
    assert not new, (f"{new}: a radiation call that finds no room ends the forecast. Make it again in half the width "
                     "with gpuwm.core.radiation_width.in_a_width_that_fits and name it in REPEATS, or say in DOES_NOT "
                     "why there is no width to halve")
    assert set(REPEATS) | set(DOES_NOT) == set(found), "a line of a scheme that is gone"
    for name, rule in REPEATS.items():
        assert rule in found[name], f"{name} no longer uses {rule}"


def test_only_the_named_schemes_ask_the_card_how_wide_to_be():
    """A scheme whose width comes from the free memory needs the rule."""
    asks = ("memGetInfo", "_resolve_column_chunk", "sw_batch_free_device_bytes", "free_bytes()")
    for name, source in _schemes().items():
        if name in DOES_NOT:
            assert not [word for word in asks if word in source], f"{name} sizes itself by the free memory"
