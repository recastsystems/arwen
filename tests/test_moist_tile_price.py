"""Prepared MYNN moist tiles retain two independent gas solves and full inputs."""
from dataclasses import replace

import pytest

from gpuwm.core import arwen_plus, child_memory as cm, preflight as pf, regional_speed, root_tile_price
from test_thompson_tile_price import model


@pytest.fixture(params=[8, 18])
def root(request, monkeypatch):
    monkeypatch.setenv("GPUWM_FAST_DEFAULTS", "1")
    monkeypatch.setenv("GPUWM_NUMERICS", "fast")
    monkeypatch.setattr(pf, "host_platform", lambda: "linux")
    monkeypatch.setattr(regional_speed, "_mode_now", lambda: "fast")
    monkeypatch.setattr(regional_speed, "_adjoint_attached", lambda: False)
    mp = request.param
    return model(mp_physics=mp, diff_opt=1, use_theta_m=1, bl_mynn_version="wrf_461",
                 mynn_sfclay_variant="wrf_461", sf_surface_physics=3 if mp == 8 else 2,
                 num_soil_layers=9 if mp == 8 else 4, nwp_diagnostics=int(mp == 18),
                 enable_severe_diagnostics=mp == 18, uh_layers=int(mp == 18))


@pytest.mark.parametrize("shape", [(236, 161), (199, 274), (236, 286), (324, 274)])
def test_no_slab_loan_two_table_sets(root, shape):
    assert root.paired_moist and not root.paired_thompson
    x, y = shape
    vol = x * y * 49
    terms = root.buffer_terms(vol, shape)
    cfg = replace(root.cfg, nx=x, ny=y)
    top = root.experiment.vertical.p_top
    whole = cm._radiation(cfg, top, allow_loan=False)
    assert whole >= cm._radiation(cfg, top)
    step = terms["step_transient_bytes"]
    if root_tile_price.listed(root):    # Every live block was read by its name: MYNN's stays beside the radiation call.
        assert terms["radiation_named_storage_bytes"] == whole
    else:       # The split solver's block stays beside a call that does not work in it.
        items = {item.name: item for item in root_tile_price.itemize(root, x, y).items}
        with arwen_plus.priced_for(root.experiment):
            _, block = root_tile_price._block(root.piece(x, y), items)
        assert block > 0
        assert step + terms["radiation_named_storage_bytes"] == max(step, whole + block)
    assert root.fixed_terms()["k_tables_bytes"] == 2 * pf.k_distribution_bytes()
    assert root.buffers_bytes(vol, 2, shape) == 2 * root.buffer_bytes(vol, shape)
    receipt = root.terms(vol, 2, shape)
    assert "fused paired" in receipt["basis"]
    assert receipt["radiation_chunk_columns"] == min(x*y, 50000)
    assert receipt["vram_bytes"] == root.vram_bytes(vol, 2, shape)


@pytest.mark.parametrize("gate", ["off", "strict", "exact", "observer", "custom",
                                  "snapshot", "device", "child", "dry", "gas", "shortwave"])
def test_keep_full_price_elsewhere(root, gate, monkeypatch):
    assert root.paired_moist
    if gate == "off":
        monkeypatch.setenv("GPUWM_FAST_DEFAULTS", "0")
    elif gate == "strict":
        monkeypatch.setattr(regional_speed, "_mode_now", lambda: "strict")
    elif gate == "exact":
        monkeypatch.setenv("GPUWM_WRF_EXACT", "1")
    elif gate == "observer":
        monkeypatch.setattr(regional_speed, "_adjoint_attached", lambda: True)
    elif gate == "custom":
        monkeypatch.setenv("GPUWM_RRTMGP_COLUMN_CHUNK", "1024")
    elif gate == "snapshot":
        root = replace(root, options=replace(root.options, resident_snapshot_bytes=1))
    elif gate == "device":
        root = replace(root, options=replace(root.options, store="device"))
    else:
        edit = {"child": dict(grid_id=2), "dry": dict(use_theta_m=0),
                "gas": dict(aer_ra_feedback=1), "shortwave": dict(ra_lw_physics=0)}[gate]
        domain = replace(root.domain_config, run=replace(root.cfg, **edit))
        root = replace(root, domain=domain)
    assert not root.paired_moist
    assert root.fixed_terms()["k_tables_bytes"] == pf.k_distribution_bytes()
    root = replace(root, _cache={})
    if not root.root_route:
        assert root.buffer_terms(236*161*49, (236, 161))["radiation_named_storage_bytes"] == (
            root.radiation_storage_bytes(236*161))


@pytest.fixture
def without_rows_between(monkeypatch):
    """The rows two buffers keep between windows follow the layout. A price without a shape has the least of them, and
    the window it finds is priced again at its own shape (tilestream.autoplan._fitting_tile)."""
    monkeypatch.setattr(root_tile_price, "neighbour_strips", lambda *a, **k: 0)


def test_the_shape_free_bound_holds_with_what_balanced_windows_hand_on(root, without_rows_between):
    # Breakage: a search over sizes trusted a price below that of the windows it then cut.
    from tilestream.spec import balanced_window
    for across, down in ((4, 4), (5, 4), (6, 5), (8, 6)):
        x, y = balanced_window(root.cfg.nx, across, root.halo), balanced_window(root.cfg.ny, down, root.halo)
        assert root.window_bands_bytes(x, y) > 0
        assert root.vram_bytes(x*y*49, 2) >= root.vram_bytes(x*y*49, 2, (x, y))


def test_shape_free_bound(root, monkeypatch, without_rows_between):
    # These windows cut the domain in no balanced way. What windows hand on has its bound for balanced plans only
    # (tilestream.window_bands.price); the test above holds it.
    monkeypatch.setattr(type(root), "window_bands_bytes", lambda self, nx, ny, sized=True: 0)
    last = 0
    for x, y in ((196, 149), (236, 161), (250, 200), (199, 274),
                 (236, 286), (324, 274), (336, 370)):
        vol = x*y*49
        bound = root.vram_bytes(vol, 2)
        assert bound >= max(last, root.vram_bytes(vol, 2, (x, y)),
                            root.vram_bytes(vol, 2, (y, x)))
        last = bound


@pytest.mark.parametrize("compiler", ["13.3.33", "13.4.92", "other"])
def test_local_reservation_retains_all_other_frames(root, compiler):
    profile = replace(root.profile, compile_platform=("120", compiler))
    root = replace(root, profile=profile)
    actual = root.fixed_terms()["local_memory_bytes"]
    assert actual == pf.kernel_local_memory_bytes(root.experiment, profile=profile)
    if root.cfg.mp_physics != 18:
        return
    frames = pf.kernel_local_frame_bytes(root.experiment, profile=profile)
    deep = profile.reservation_bytes(max(frames.values()))
    # The entries through 64 levels, whatever the compiler: a little more for one nobody has read.
    frames.update(dict.fromkeys(("nssl2", "nssl2_driver_support"), 112 if compiler == "13.4.92" else 512))
    assert actual == profile.reservation_bytes(max(frames.values())) < deep


@pytest.mark.parametrize("changed", ["other", "nssl2", "nssl2_driver_support"])
def test_new_larger_frames_win(root, changed, monkeypatch):
    profile = replace(root.profile, compile_platform=("120", "13.4.92"))
    root = replace(root, profile=profile)
    orig = pf.kernel_local_frame_bytes
    monkeypatch.setattr(pf, "kernel_local_frame_bytes",
                        lambda *a, **kw: {**orig(*a, **kw), changed: 18000})
    assert root.fixed_terms()["local_memory_bytes"] == profile.reservation_bytes(18000)
