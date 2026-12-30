"""WRF's shortwave aerosol (aer_opt 1, 2, 3) under the default radiation, RTE+RRTMGP, and its file in windows."""
from dataclasses import replace
from datetime import datetime
from types import SimpleNamespace

import numpy as np
import pytest

from gpuwm.config import RunConfig, validate_radiation_driver_options
from gpuwm.core import aer_opt2, shortwave_aerosol as aerosol

GRID = dict(nx=150, ny=150, nz=49, dx=3000.0, dy=3000.0, ztop=16000.0, dt=12.0, run_seconds=60.0, moist=True, mp_physics=28,
            ra_lw_physics=4, ra_sw_physics=4)
FORMS = {"rte-rrtmgp": {}, "rrtmg_legacy": {"wrf_rrtmg_compatibility": "wrf-rrtmg-4-4-legacy-v1"}}


def _run(**kw):
    return RunConfig(**{**GRID, "ra_rrtmg_variant": "rte-rrtmgp", **kw})


def _limits():
    from gpuwm.core import rrtmg_sw, rrtmgp
    old = rrtmg_sw.load_sw_tables()
    with rrtmgp._open_table(rrtmgp._table("rrtmgp-gas-sw-g224.nc")) as table:
        new = np.asarray(table.variables["bnd_limits_wavenumber"][:], np.float64)
    return new, np.stack([np.asarray(old.wavenum1, np.float64), np.asarray(old.wavenum2, np.float64)], 1)


def test_each_band_takes_the_optics_made_for_its_own_wavelengths():
    """The two radiations number the same fourteen bands differently; one limit is 2680 in one and 2600 per cm in the other."""
    new, old = _limits()
    taken = old[list(aerosol.RRTMG_BANDS)]
    assert sorted(aerosol.RRTMG_BANDS) == list(range(14))
    off = np.argwhere(new != taken)
    assert off.tolist() == [[0, 1], [1, 0]]
    assert [new[0, 1], new[1, 0], taken[0, 1], taken[1, 0]] == [2680.0, 2680.0, 2600.0, 2600.0]


@pytest.mark.parametrize("option", [1, 2, 3])
@pytest.mark.parametrize("form", sorted(FORMS))
def test_both_forms_of_rrtmg_take_the_aerosol(form, option):
    validate_radiation_driver_options(_run(ra_rrtmg_variant=form, aer_opt=option, **FORMS[form]))


@pytest.mark.parametrize("option", [1, 2, 3])
def test_a_shortwave_that_would_drop_the_aerosol_is_refused(option):
    with pytest.raises(ValueError, match="discard"):
        validate_radiation_driver_options(replace(_run(), aer_opt=option, ra_lw_physics=1, ra_sw_physics=1))


def test_the_aerosol_is_priced_where_it_is_held():
    top = 5000.0
    assert aerosol.memory_shapes(_run(), top, None) == ({}, {})
    assert aerosol.memory_shapes(_run(ra_rrtmg_variant="rrtmg_legacy", aer_opt=1, **FORMS["rrtmg_legacy"]), top, None) == ({}, {})
    for option in (1, 2, 3):
        cfg = _run(aer_opt=option)
        small, large = (aerosol.storage_bytes(cfg, top, None, n) for n in (4096, aerosol.COLUMN_CHUNK))
        assert 0 < small < large
        # Pieces of columns bound the optics; what grows with the domain is the diagnostics alone.
        more = aerosol.storage_bytes(cfg, top, None, 4 * aerosol.COLUMN_CHUNK) - large
        assert more < 4 * 3 * aerosol.COLUMN_CHUNK * (cfg.nz + 13)


def _file(monkeypatch, ny=30, nx=40):
    """The domain's planes, and how often the file was read."""
    y, x = np.mgrid[:ny, :nx]
    planes = {name: np.asarray(1000 * n + 100 * y + x, np.float32) for n, name in enumerate(aer_opt2.INPUT_FIELDS)}
    reads = []

    def read(cfg, start, elapsed, shape):
        assert shape == (ny, nx)
        reads.append(elapsed)
        return planes
    monkeypatch.setattr(aer_opt2, "auxiliary_inputs", read)
    monkeypatch.setattr(aer_opt2, "_WHOLE", {})
    return planes, reads


def test_a_window_takes_its_own_columns_of_the_domains_file(monkeypatch):
    planes, reads = _file(monkeypatch)
    cfg = SimpleNamespace(aer_auxinput15="a", grid_id=1, aer_auxinput15_interval=0, aer_aod550_opt=2, aer_angexp_opt=2,
                          aer_ssa_opt=2, aer_asy_opt=2)
    day = datetime(2026, 6, 1)
    inner = SimpleNamespace(ny=30, nx=40, cj0=10, ci0=5, cny=12, cnx=20)
    around = SimpleNamespace(ny=30, nx=40, cj0=-3, ci0=30, cny=12, cnx=20)
    for name, value in aer_opt2.window_planes(cfg, day, 0.0, inner).items():
        assert np.array_equal(value, planes[name][10:22, 5:25])
    for name, value in aer_opt2.window_planes(cfg, day, 0.0, around).items():
        assert np.array_equal(value, planes[name][np.ix_([27, 28, 29, *range(9)], [*range(30, 40), *range(10)])])
    assert reads == [0.0]       # once for all windows of a radiation call
    aer_opt2.window_planes(cfg, day, 600.0, inner)
    assert reads == [0.0, 600.0]


def test_a_domain_with_an_aerosol_file_runs_in_parts():
    from gpuwm.core.devices import validate_ranked_physics, whole_domain_physics
    cfg = SimpleNamespace(**GRID, grid_id=1, chem_sets="", ensdim=144, aer_opt=2, aer_aod550_opt=2, aer_auxinput15="aod.nc")
    assert whole_domain_physics(cfg) is None and whole_domain_physics(cfg, windows=True) is None
    validate_ranked_physics(cfg)


def test_each_window_is_told_where_it_lies():
    from tilestream.sfire import configure_tile
    spec, tile = object(), SimpleNamespace(physics=SimpleNamespace(fire=None))
    configure_tile(tile, spec)
    assert tile.physics.window_spec is spec


def test_the_restart_file_knows_every_attribute_a_physics_driver_starts_with():
    """THE BREAKAGE THIS PREVENTS: a new attribute that the restart file does not sort stops every run at its first
    checkpoint, also a run that never uses it; a run without a checkpoint shows nothing of it."""
    import ast
    import inspect
    import textwrap

    from gpuwm.core.physics import PhysicsDriver
    from gpuwm.io import restart
    known = restart.DRIVER_SERIALIZED_ATTRS | restart.DRIVER_REBUILT_ATTRS | restart.DRIVER_CHECKPOINT_ONLY_ATTRS
    tree = ast.parse(textwrap.dedent(inspect.getsource(PhysicsDriver.__init__)))
    made = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute) and isinstance(n.ctx, ast.Store)
            and isinstance(n.value, ast.Name) and n.value.id == "self"}
    assert {"window_spec", "cloud_shadow3d", "refl_10cm"} <= made
    assert made <= known, sorted(made - known)


def test_a_case_prepared_before_the_default_radiation_took_the_aerosol_stays_valid():
    from gpuwm import physics_registry
    from gpuwm.physics_compat import _no_preparation_reads
    # The words of both settings changed with this; what a preparation made does not depend on them.
    assert _no_preparation_reads("parameters.aer_opt") and _no_preparation_reads("parameters.rrtmg_aer3_type_source")
    rows = physics_registry.physics_registry()["parameters"]["aer_opt"]["implementation_rows"]
    for row in rows.values():
        assert "ra_rrtmg_variant" not in row["doors"] and row["doors"]["ra_sw_physics"] == 4


@pytest.mark.gpu
@pytest.mark.parametrize("suite", ["aer1", "aer2", "aer2-file", "aer3", "aer3-wrf"])
def test_the_fast_kernel_and_the_ordinary_road_agree(suite, monkeypatch):
    """One step of the gate's made-up domain: the shortwave with aerosol in the fused kernel, and band by band."""
    import cupy as cp

    from gpuwm.core import rrtmg_fast
    from gpuwm.core.dycore import step
    from tilestream import suite_gate
    from tilestream.step_record import mixed_state
    sun = {}
    for road, name in (("fast", suite), ("ordinary", suite), ("none", "mp28" if suite.startswith("aer3") else "mp8")):
        with monkeypatch.context() as patch:
            if road == "ordinary":
                patch.setattr(rrtmg_fast, "enabled", lambda **_: False)
            cfg = suite_gate.suite_config(name)
            state = mixed_state(cfg, None)
            step(state, cfg)
            sun[road] = cp.asnumpy(state.physics.fields["swdown"]).astype(np.float64)
    assert sun["fast"].max() > 50
    np.testing.assert_allclose(sun["fast"], sun["ordinary"], rtol=2e-4, atol=0.05)
    assert np.abs(sun["fast"] - sun["none"]).max() > 1.0


def test_where_the_aerosol_file_lies_is_no_part_of_the_suite_and_the_recording_has_one_of_its_size():
    """THE BREAKAGE THIS PREVENTS: the list of a suite is recorded on a small domain, and the user's file has the columns
    of the user's; the recording would stop at the shape of the file and the run would move every field."""
    from scipy.io import netcdf_file
    from tests.test_recorded_transfers import _cfg
    from tilestream import step_record as sr

    file = dict(aer_opt=2, aer_aod550_opt=2)
    key = lambda **more: sr._digest(sr.suite_key(_cfg(**more)))
    one, two = (key(**file, aer_auxinput15=name) for name in ("/a/one.nc", "/b/two_d<domain>.nc"))
    assert one == two == key(**file, aer_auxinput15="/a/one.nc", aer_auxinput15_interval=3600) != key(aer_opt=2)
    small = sr.recording_config(_cfg(**file, aer_auxinput15="/a/one.nc", aer_auxinput15_interval=3600))
    with netcdf_file(small.aer_auxinput15, mmap=False) as made:
        assert made.variables["AOD5502D"].shape == (small.ny, small.nx)
    assert small.aer_auxinput15_interval == 0 and sr.recording_config(_cfg(aer_opt=1)).aer_auxinput15 == ""
