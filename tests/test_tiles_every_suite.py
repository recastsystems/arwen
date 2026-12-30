"""The quick road of a tiled run asks about the plan, never about the suite."""
from types import SimpleNamespace as NS

import pytest

from gpuwm.core import nest_stream, regional_speed, streaming
from tilestream import overlap, shared_workspace

SUITES = [(8, 5, 3), (28, 5, 3), (6, 1, 2), (10, 2, 4), (18, 11, 2), (900, 99, 1)]


@pytest.fixture
def fast(monkeypatch):
    monkeypatch.setattr(regional_speed, "fast_defaults_active", lambda: True)
    monkeypatch.setattr(regional_speed, "fast_libm_enabled", lambda: True)
    monkeypatch.setattr(regional_speed, "_adjoint_attached", lambda: False)
    monkeypatch.delenv("GPUWM_SHARE_TILE_WORKSPACE", raising=False)


@pytest.mark.parametrize("mp,pbl,land", SUITES)
def test_checks_and_work_arrays_ask_no_suite(fast, mp, pbl, land):
    cfg = NS(mp_physics=mp, bl_pbl_physics=pbl, sf_surface_physics=land, hmix_k_diag=False)
    assert overlap.use_sweep_checks(cfg, tile_scoped=True)
    plan = dict(store="host", write_mode="ring", nbuffers=2, window_cols=120000, ntiles=6)
    assert streaming.shared_tile_workspace_enabled(cfg, **plan)
    cfg.hmix_k_diag = True
    assert not streaming.shared_tile_workspace_enabled(cfg, **plan)


def test_the_built_in_nest_hook_binds_inputs_only():
    assert nest_stream.make_nest_tile_hook(NS()).binds_inputs_only
    assert not getattr(streaming.refl_handoff_hook(), "binds_inputs_only", False)


def _array(ptr, nbytes):
    return NS(data=NS(ptr=ptr), nbytes=nbytes)


def test_a_carrier_in_shared_memory_is_refused():
    # Two names of one buffer may be one array. Two buffers may not touch.
    own = {"a": _array(0, 100), "b": _array(0, 50)}
    shared_workspace.assert_carriers_private([own, {"a": _array(100, 100)}])
    with pytest.raises(RuntimeError, match="private"):
        shared_workspace.assert_carriers_private([own, {"c": _array(99, 4)}])
    # Hidden behind a longer array of the same buffer.
    with pytest.raises(RuntimeError, match="private"):
        shared_workspace.assert_carriers_private(
            [{"long": _array(0, 1000), "short": _array(10, 4)}, {"c": _array(500, 4)}])


def test_noahmp_stops_capturing_where_no_graph_is_ever_replayed():
    from gpuwm.core import noahmp_runtime as noahmp

    released, card = [], {}

    def call(key):
        return noahmp._graph_entry(card, 0, key, lambda: NS(release=lambda: released.append(key)))

    for n in range(20):          # a buffer that serves three windows in turn
        entry = call(n % 3)
        assert (entry is None) == (n >= noahmp._NOAHMP_GRAPH_MISSES)
    assert len(released) == noahmp._NOAHMP_GRAPH_MISSES and 0 not in card
    card = {}
    for n in range(40):          # a domain whose key moves now and then
        assert call(n // 2) is not None


def test_the_border_cloud_is_emptied_up_to_what_the_diagnostics_look_at(monkeypatch):
    import numpy as np
    from types import SimpleNamespace as NS

    from gpuwm.core import microphysics
    from tilestream import overlap

    state = NS(qr=np.ones((2, 9, 11), np.float32), qni=np.ones((2, 9, 11), np.float32), qv=np.ones((2, 9, 11)))
    microphysics.clear_halo_cloud(state, (2, 7, 0, 8))
    inside = np.zeros((9, 11), bool)
    inside[2:7, :8] = True
    assert (state.qr == inside).all() and (state.qni == inside).all() and state.qv.all()

    assert overlap.halo_cloud_kept(NS()) == 0
    assert overlap.halo_cloud_kept(NS(enable_severe_diagnostics=True)) == 2
    from gpuwm.core import regional_speed
    monkeypatch.setattr(regional_speed, "fast_defaults_active", lambda: True)
    assert overlap.halo_cloud_is_unread(NS())
    assert not overlap.halo_cloud_is_unread(NS(lightning_option=1))
    monkeypatch.setenv("GPUWM_TILE_HALO_CLOUD", "1")
    assert not overlap.halo_cloud_is_unread(NS())


@pytest.mark.parametrize("scheme", [50, 52])
def test_p3_history_rows_are_each_buffers_own(scheme):
    from gpuwm.io.history_layout import P3_SPECIFIED_NC_DIAGNOSTICS, P3_TWO_CATEGORY_DIAGNOSTICS
    from tilestream import harness, shared_workspace

    cfg = harness.make_config(400, 300, 49, periodic=False, specified=True, moist=True, mp_physics=scheme)
    rows = {slot for _, slot in P3_SPECIFIED_NC_DIAGNOSTICS + P3_TWO_CATEGORY_DIAGNOSTICS}
    shapes = shared_workspace.arena_shapes(cfg)
    assert shapes and not rows & set(shapes)
