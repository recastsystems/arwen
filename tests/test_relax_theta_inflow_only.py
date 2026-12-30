"""``relax_theta_inflow_only``: theta relaxed toward the forcing frames on inflow cells only (experimental).

Read with ``lbc_outflow = "forcing"`` only: the default outflow edge (tests/test_lateral_outflow.py) replaces it.
Off (the default) is WRF's relaxation zone, absent from every identity; on is a fast-numerics option,
refused under strict numerics, carried by the composed one-pass kernel only (the sealed ordinary
``lbc_state`` unit keeps WRF's bytes).
"""
from dataclasses import replace
from types import SimpleNamespace

import pytest


def _config():
    from gpuwm.config import RunConfig
    return RunConfig(nx=24, ny=20, nz=6, dx=3000., dy=3000., ztop=12000.,
                     dt=15., run_seconds=3600., moist=True, specified=True,
                     spec_zone=1, relax_zone=4, spec_bdy_width=5)


def test_off_by_default_and_absent_from_identity_until_selected():
    from gpuwm.io.restart import configuration_echo
    cfg = _config()
    assert cfg.relax_theta_inflow_only is False
    assert "relax_theta_inflow_only" not in configuration_echo(cfg)
    assert configuration_echo(replace(cfg, relax_theta_inflow_only=True))[
        "relax_theta_inflow_only"] is True


def test_a_fast_numerics_boolean(monkeypatch):
    from gpuwm import numerics
    from gpuwm.config import ConfigurationRefused, validate_relax_theta_inflow_only
    cfg = _config()
    with pytest.raises(ConfigurationRefused, match="must be a boolean"):
        validate_relax_theta_inflow_only(replace(cfg, relax_theta_inflow_only="true"))
    monkeypatch.setattr(numerics, "is_strict", lambda: True)
    validate_relax_theta_inflow_only(cfg)          # off: WRF's zone in any numerics
    with pytest.raises(ConfigurationRefused, match="fast-numerics option"):
        validate_relax_theta_inflow_only(replace(cfg, relax_theta_inflow_only=True))
    monkeypatch.setattr(numerics, "is_strict", lambda: False)
    validate_relax_theta_inflow_only(replace(cfg, relax_theta_inflow_only=True))


def test_validated_with_the_run_and_spelled_by_the_route_tables():
    import inspect
    from gpuwm import config, hrrr_route_inputs
    from gpuwm.ingest.prepared_cache import PREPARATION_INERT_RUN_FIELDS
    assert "validate_relax_theta_inflow_only(cfg)" in inspect.getsource(config.validate_run_config)
    assert "run.relax_theta_inflow_only" in PREPARATION_INERT_RUN_FIELDS
    assert "relax_theta_inflow_only" in inspect.getsource(hrrr_route_inputs)


def test_the_key_adds_no_kernel_text():
    """Named breakage: an opt-in that moved a kernel unit's text or a compiler file would move first-run
    packs, pins and the rounding inventory for every run, the key off included.  The rule is array
    operations in lateral_bc after the ordinary one-pass relaxation."""
    import inspect
    from gpuwm.core import lbc_nest_units, rk3_graph
    from gpuwm.ingest import lateral_bc
    for module in (lbc_nest_units, rk3_graph):
        source = inspect.getsource(module)
        assert "relax_theta_inflow_only" not in source and "keep_outflow_theta_unrelaxed" not in source
    assert "keep_outflow_theta_unrelaxed(state, cfg, tendency, before)" in inspect.getsource(
        lateral_bc.apply_state_lateral_boundaries)


def _sides(*seams):
    return SimpleNamespace(lateral_boundaries=SimpleNamespace(seam_sides=seams))


def test_every_window_but_no_captured_graph(monkeypatch):
    """Named breakage: a tile without an edge would start work for nothing; a captured RK3 graph would run
    WRF's zone under the key's name."""
    from gpuwm.ingest import lateral_bc
    monkeypatch.delenv("GPUWM_RK3_GRAPH", raising=False)
    on = SimpleNamespace(specified=True, nested=False, lbc_outflow="forcing", relax_theta_inflow_only=True)
    assert lateral_bc._inflow_only_theta(_sides(), on) is True
    assert lateral_bc._inflow_only_theta(_sides("east"), on) is True
    assert lateral_bc._inflow_only_theta(_sides("south", "north", "west", "east"), on) is False
    assert lateral_bc._inflow_only_theta(_sides(), SimpleNamespace(
        specified=True, nested=False, lbc_outflow="forcing", relax_theta_inflow_only=False)) is False
    assert lateral_bc._inflow_only_theta(_sides(), SimpleNamespace(
        specified=False, nested=True, relax_theta_inflow_only=True)) is False
    monkeypatch.setenv("GPUWM_RK3_GRAPH", "1")
    with pytest.raises(RuntimeError, match="RK3 CUDA graph"):
        lateral_bc._inflow_only_theta(_sides(), on)


@pytest.mark.parametrize("cut", [(12, 24), (24, 10), (9, 7), (24, 20)])
def test_a_window_gives_the_whole_domains_words(monkeypatch, cut):
    """Named breakage: a seam taken for an edge of the domain leaves theta unrelaxed in the middle of it,
    or drops cells next to a corner.  Every window's tendency is the whole domain's, cell for cell, and so are the
    cells it borrows from its neighbours, which the step's later parts read."""
    import sys
    import numpy as np
    from gpuwm.ingest import lateral_bc
    monkeypatch.setitem(sys.modules, "cupy", np)       # array operations only, so numpy stands in
    nx, ny, nz, halo = 24, 20, 3, 5
    tnx, tny = cut
    cfg = SimpleNamespace(spec_zone=1, relax_zone=4)
    some = np.random.default_rng(7)
    make = lambda *shape: some.standard_normal(shape).astype(np.float32)
    u, v = make(nz, ny, nx + 1), make(nz, ny + 1, nx)
    before, relaxed = make(nz, ny, nx), make(nz, ny, nx)

    def rule(tendency, before, u, v, seams):
        out = tendency.copy()
        lateral_bc.keep_outflow_theta_unrelaxed(
            SimpleNamespace(u=u, v=v, lateral_boundaries=SimpleNamespace(seam_sides=seams)), cfg, out, before)
        return out

    whole = rule(relaxed, before, u, v, ())
    changed = whole != relaxed
    assert changed.any() and not changed[:, 4:-4, 4:-4].any() and not changed[:, 0].any()
    for j0 in range(0, ny, tny):
        for i0 in range(0, nx, tnx):
            j1, i1 = min(j0 + tny, ny), min(i0 + tnx, nx)
            y0, y1, x0, x1 = max(j0 - halo, 0), min(j1 + halo, ny), max(i0 - halo, 0), min(i1 + halo, nx)
            seams = tuple(side for side, seam in (
                ("south", y0 > 0), ("north", y1 < ny), ("west", x0 > 0), ("east", x1 < nx)) if seam)
            part = rule(relaxed[:, y0:y1, x0:x1], before[:, y0:y1, x0:x1], u[:, y0:y1, x0:x1 + 1],
                        v[:, y0:y1 + 1, x0:x1], seams)
            # A window that ends inside the relaxed rows of an edge it does not reach has nothing to relax there.
            a0, a1 = max(y0, 4) if y0 else 0, min(y1, ny - 4) if y1 < ny else ny
            b0, b1 = max(x0, 4) if x0 else 0, min(x1, nx - 4) if x1 < nx else nx
            np.testing.assert_array_equal(part[:, a0 - y0:a1 - y0, b0 - x0:b1 - x0], whole[:, a0:a1, b0:b1])
            np.testing.assert_array_equal(part[:, j0 - y0:j1 - y0, i0 - x0:i1 - x0], whole[:, j0:j1, i0:i1])


def test_a_key_without_effect_says_so(monkeypatch, capsys):
    """Named breakage: with the default outflow edge the key changed nothing, and nothing said so."""
    from gpuwm import config, numerics
    monkeypatch.setattr(numerics, "is_strict", lambda: False)
    monkeypatch.setattr(config, "_UNMEASURED_NOTED", set())
    on = replace(_config(), relax_theta_inflow_only=True)
    config.validate_relax_theta_inflow_only(replace(on, lbc_outflow="forcing"))
    config.validate_relax_theta_inflow_only(replace(on, specified=False, nested=True))
    assert capsys.readouterr().err == ""
    config.validate_relax_theta_inflow_only(on)
    assert 'relax_theta_inflow_only = true changes nothing here: lbc_outflow = "model"' in capsys.readouterr().err


def test_lateral_bc_imports_no_executor_module():
    """Named breakage: lateral_bc ships in the standalone preparation wheel; an import of an executor
    module (rk3_graph pulls in the dycore) stops that wheel's staging on an unresolved internal import."""
    import inspect
    from gpuwm.ingest import lateral_bc
    source = inspect.getsource(lateral_bc)
    for module in ("rk3_graph", "gpuwm.core.dycore", "from gpuwm.core import dycore"):
        assert f"import {module}" not in source and f"core import {module}" not in source


def test_the_flag_is_not_a_state_attribute():
    """Named breakage: an attribute set on DomainState that the restart manifest does not classify
    stops every run at its first checkpoint scan (gpuwm/io/restart.py), the flag off included."""
    import inspect
    from gpuwm.ingest import lateral_bc
    source = inspect.getsource(lateral_bc)
    assert "state._lbc_" not in source


def test_batched_members_refuse_it_by_name():
    """Named breakage: batched members relax through the sealed kernel (every cell), so the key would be
    a dead switch there; the batched tables refuse it and the packed reservation declines it."""
    import inspect
    from gpuwm.ensemble import prepared_component_reservation
    from gpuwm.ensemble.batch_boundaries import MemberBoundaryTables
    with pytest.raises(ValueError, match="relax_theta_inflow_only"):
        MemberBoundaryTables.from_prepared((), replace(_config(), lbc_outflow="forcing", relax_theta_inflow_only=True),
                                           array_module=None, available_bytes=0)
    assert "relax_theta_inflow_only" in inspect.getsource(prepared_component_reservation)
