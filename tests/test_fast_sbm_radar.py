"""The radar rows of Fast SBM (mp_physics = 30, sbm_diagnostics = 1) against WRF 4.8.1's own Fortran.

``tests/data/fast_sbm_radar_storm.npz`` holds cells of a 3 km storm forecast: the bins, density and temperature
WRF's radar call read and the 54 rows it wrote (tools/fast_sbm_wrf480_oracle/run_radar.F90, which calls the unmodified
FAST_SBM).
"""
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from gpuwm import fast_sbm_radar_contract as contract
from tools.fast_sbm_host import radar as host_radar
from tools.fast_sbm_host.host import HostBuildUnavailable
from tools.fast_sbm_wrf480_oracle.radar_case import wrf_rows

CELLS = Path(__file__).parent / "data/fast_sbm_radar_storm.npz"
#: The largest difference allowed a row, in its own units.  WRF sums REAL*8 products whose last bits depend on the
#: compiler's order of them and writes REAL*4: a REAL*4 step is 3.8e-6 at 32 to 64 dBZ, 7.6e-6 at -64 to -128 dB of LDR
#: and 6e-8 below 1.  A row may differ by about two such steps, and by no more.
BOUND = dict(zh=8e-6, zv=8e-6, zdr=2e-6, ldr=1.6e-5, kdp=2e-6, crs=1.2e-7)


@pytest.fixture(scope="module")
def cells():
    with np.load(CELLS) as data:
        return {name: data[name] for name in data.files}


@pytest.fixture(scope="module")
def built():
    try:
        host_radar.library()
    except HostBuildUnavailable as error:
        pytest.skip(str(error))


def off(rows, radar):
    """The largest difference from WRF of each quantity over the four classes, in units of its bound."""
    found = {}
    for n, name in enumerate(contract.COMPUTED):
        gap = np.abs(rows[6 * n:6 * n + 6].astype(np.float64) - wrf_rows(radar, name)).max(axis=1)
        for quantity, value in zip(contract.QUANTITIES, gap):
            found[quantity] = max(found.get(quantity, 0.0), value / BOUND[quantity])
    return found


def test_the_cells_hold_every_class_and_a_storm(cells):
    for name, least in (("Drops", 50), ("Snow", 50), ("Hail", 50), ("Total", 150)):
        assert (wrf_rows(cells["radar"], name)[0] > -35).sum() >= least, name
    assert wrf_rows(cells["radar"], "Total")[0].max() > 45.0
    assert cells["temperature"].min() < 240.0 and cells["temperature"].max() > 288.0


def test_the_operator_writes_wrfs_rows(cells, built):
    mass, amplitudes = host_radar.tables()
    rows = host_radar.rows(cells["bins"], cells["rho"], cells["temperature"], mass, amplitudes)
    assert max(off(rows, cells["radar"]).values()) <= 1.0


def test_the_other_classes_are_empty_in_wrf_too(cells):
    names = list(contract.HISTORY)
    for name, value in contract.EMPTY_ROWS.items():
        assert np.all(cells["radar"][names.index(name)] == np.float32(value)), name


FIRST = {"drops": 0, "snow": 61, "hail": 92}


@pytest.mark.parametrize("wrong", ["drops and snow", "drops and hail", "snow and hail", "drops one degree on",
                                   "snow one degree on", "hail one degree on", "forward as backward", "particle masses"])
def test_a_wrong_table_or_class_is_seen(cells, built, wrong):
    mass, amplitudes = host_radar.tables()
    bins, amplitudes, mass = cells["bins"].copy(), amplitudes.copy(), mass.copy()
    if " and " in wrong:
        first, second = (33 * host_radar.CLASSES.index(name) for name in wrong.split(" and "))
        bins[first:first + 33], bins[second:second + 33] = bins[second:second + 33].copy(), bins[first:first + 33].copy()
    elif wrong.endswith("one degree on"):
        name = wrong.split()[0]
        part = slice(FIRST[name], FIRST[name] + (31 if name == "snow" else 61))
        amplitudes[part] = np.roll(amplitudes[part], 1, axis=0)
    elif wrong == "forward as backward":
        amplitudes[..., 4:] = amplitudes[..., :4]
    else:
        mass[:] = np.roll(mass, 1)
    rows = host_radar.rows(bins, cells["rho"], cells["temperature"], mass, amplitudes)
    assert max(off(rows, cells["radar"]).values()) > 100.0


def card_rows(cells):
    import cupy as cp
    from gpuwm.core.fast_sbm_radar import launch
    n = cells["rho"].size
    given = [cp.ascontiguousarray(cp.asarray(a, dtype=cp.float32))
             for a in (cells["bins"], cells["temperature"], np.ones(n), cells["rho"])]
    rows = [cp.full(n, 7.0, cp.float32) for _ in contract.SLOTS]
    launch(*given, rows)
    return np.stack([cp.asnumpy(row) for row in rows])


@pytest.mark.gpu
def test_the_card_writes_wrfs_rows(cells):
    pytest.importorskip("cupy")
    assert max(off(card_rows(cells), cells["radar"]).values()) <= 1.0


#: A process reads its numerics mode once, so each mode has one of its own.
MODES = {"plain": {}, "strict": {"GPUWM_NUMERICS": "strict"}, "exact": {"GPUWM_WRF_EXACT": "1"}}
_CHILD = """
import sys
sys.path[:0] = sys.argv[1:3]
import numpy as np
from gpuwm import numerics
from test_fast_sbm_radar import CELLS, card_rows
with np.load(CELLS) as cells:
    rows = card_rows(cells)
np.savez(sys.argv[3], rows=rows, mode=numerics.mode())
"""


def rows_of(mode, folder):
    """The card's rows in a process of that mode, and the mode the process says it ran."""
    env = {name: value for name, value in os.environ.items() if name not in ("GPUWM_NUMERICS", "GPUWM_WRF_EXACT")}
    here, out = Path(__file__).resolve().parent, Path(folder) / f"{mode}.npz"
    done = subprocess.run([sys.executable, "-c", _CHILD, str(here.parent), str(here), str(out)], env={**env, **MODES[mode]},
                          capture_output=True, text=True, timeout=600)
    assert done.returncode == 0, done.stderr[-2000:]
    with np.load(out) as data:
        return data["rows"], str(data["mode"])


@pytest.mark.gpu
def test_every_numerics_mode_writes_wrfs_rows(cells, tmp_path):
    pytest.importorskip("cupy")
    rows = {}
    for mode in MODES:
        rows[mode], ran = rows_of(mode, tmp_path)
        assert ran == ("fast" if mode == "plain" else "strict")
        assert max(off(rows[mode], cells["radar"]).values()) <= 1.0, mode


def config(**more):
    return SimpleNamespace(**{**dict(nz=4, ny=3, nx=5, mp_physics=30, sbm_diagnostics=1), **more})


def test_off_holds_and_does_nothing():
    from gpuwm.core import fast_sbm_radar

    class Untouched:
        def __getattr__(self, name):
            raise AssertionError(f"the state was read ({name}) with the radar rows off")

    for cfg in (config(sbm_diagnostics=0), config(mp_physics=8), SimpleNamespace(mp_physics=30)):
        assert not contract.active(cfg)
        assert contract.scratch_shapes(cfg) == {} and contract.empty_rows(cfg) == {}
        assert fast_sbm_radar.stash(Untouched(), cfg, None, None, None) is None
        assert fast_sbm_radar.prepare(Untouched(), cfg) == ()


def test_on_holds_24_arrays_and_writes_54_rows():
    shapes = contract.scratch_shapes(config())
    assert len(shapes) == 24 and set(shapes.values()) == {(4, 3, 5)}
    rows = contract.empty_rows(config())
    assert len(contract.HISTORY) == 54 and set(rows) | {name for name, _ in contract.SLOTS} == set(contract.HISTORY)
    assert len({id(row) for row in rows.values()}) == len(set(contract.EMPTY_ROWS.values()))


def test_another_scheme_refuses_the_setting_by_name():
    with pytest.raises(ValueError, match="sbm_diagnostics = 1 .* mp_physics = 8"):
        contract.validate(config(mp_physics=8), ValueError)
    with pytest.raises(ValueError, match="0 or 1"):
        contract.validate(config(sbm_diagnostics=2), ValueError)
    contract.validate(config(), ValueError)
    contract.validate(config(mp_physics=8, sbm_diagnostics=0), ValueError)
