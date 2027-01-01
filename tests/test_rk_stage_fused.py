"""CPU-only dispatch and diagnostic checks for the mapped moist RK stage."""
from types import SimpleNamespace

import pytest

from gpuwm import numerics
from gpuwm.core import ad_seams, launch_observer, rk_stage_fused as stage


@pytest.fixture
def fast(monkeypatch):
    from gpuwm import wrf_exact

    monkeypatch.setenv("GPUWM_FAST_DEFAULTS", "1")
    monkeypatch.setenv("GPUWM_NUMERICS", "fast")
    monkeypatch.setenv("GPUWM_WRF_EXACT", "0")
    monkeypatch.setenv("GPUWM_RK_STAGE_FUSED", "wide")
    monkeypatch.setattr(numerics, "_mode", "fast")
    monkeypatch.setattr(wrf_exact, "ENABLED", False)
    monkeypatch.setattr(launch_observer, "OBSERVER", None)
    monkeypatch.setattr(ad_seams, "HANDLER", None)
    assert stage._allowed()


@pytest.mark.parametrize("mode", ["wide", "safe"])
@pytest.mark.parametrize("gate", [
    "strict", "fixed-strict", "exact", "loaded-exact",
    "defaults-off", "observer", "adjoint",
])
def test_proof_modes_skip_rk_before_accessing_fields(fast, monkeypatch, mode, gate):
    from gpuwm import wrf_exact

    monkeypatch.setenv("GPUWM_RK_STAGE_FUSED", mode)
    if gate == "strict":
        monkeypatch.setenv("GPUWM_NUMERICS", "strict")
    elif gate == "fixed-strict":
        monkeypatch.setattr(numerics, "_mode", "strict")
    elif gate == "exact":
        monkeypatch.setenv("GPUWM_WRF_EXACT", "1")
    elif gate == "loaded-exact":
        monkeypatch.setattr(wrf_exact, "ENABLED", True)
    elif gate == "defaults-off":
        monkeypatch.setenv("GPUWM_FAST_DEFAULTS", "0")
    elif gate == "observer":
        monkeypatch.setattr(launch_observer, "OBSERVER", object())
    else:
        monkeypatch.setattr(ad_seams, "HANDLER", object())

    assert not stage._allowed()
    assert stage.prewarm((49, 369, 450), wide=mode == "wide") is None
    assert stage.prepare(None, SimpleNamespace(use_theta_m=1), None) is None


@pytest.mark.parametrize("mp", [8, 18])
def test_dry_theta_does_not_bind_a_moist_rk_stage(fast, monkeypatch, mp):
    monkeypatch.setenv("ARWEN_PLUS", "1")
    assert stage.prepare(None, SimpleNamespace(use_theta_m=0, mp_physics=mp), None) is None


def test_missing_vertical_forcing_is_reported_before_boundary_launch(monkeypatch):
    from gpuwm.ingest import lateral_bc

    cfg = SimpleNamespace(specified=True, nested=False, relax_w=True)
    state = SimpleNamespace(lateral_boundaries=object(),
                            ru_t=None, rv_t=None, rth_t=None, rph_t=None,
                            u0=None, v0=None, thp0=None, php0=None)
    monkeypatch.setattr(lateral_bc, "_relaxation_context",
                        lambda *_: (SimpleNamespace(fields={}), {}, ()))

    def unexpected(*_):
        pytest.fail("boundary launch before checking the required W table")

    with pytest.raises(RuntimeError, match="relax_w = true needs a w boundary table"):
        stage._tail(state, cfg, 1, unexpected)


@pytest.mark.parametrize("word,joined", [
    ("1", True), ("true", True), ("on", True), ("", True), ("wide", True), ("safe", True),
    ("0", False), ("off", False), ("false", False),
])
def test_a_word_for_on_keeps_the_joined_stage(monkeypatch, word, joined):
    """GPUWM_RK_STAGE_FUSED=1 turned the joined kernels off."""
    from types import SimpleNamespace

    reached = []
    monkeypatch.setattr(stage, "_allowed", lambda: reached.append(1))
    monkeypatch.setenv("GPUWM_RK_STAGE_FUSED", word)
    assert stage.prepare(None, SimpleNamespace(use_theta_m=True), None) is None
    assert bool(reached) is joined


def _any_compiler(monkeypatch):
    """The words of a request, whatever compiler function another test of this process left behind in CuPy."""
    from gpuwm import early_physics
    monkeypatch.setattr(early_physics, "cupy_options", tuple)


def test_the_early_compile_reads_the_word_as_the_run_does(monkeypatch):
    """GPUWM_RK_STAGE_FUSED=1 ran the joined kernels and the early compile left them out."""
    from gpuwm import early_dynamics
    _any_compiler(monkeypatch)

    monkeypatch.setattr(stage, "_allowed", lambda: True)
    labels = {}
    for word in (None, "1", "on", "", "safe", "0"):
        if word is None:
            monkeypatch.delenv("GPUWM_RK_STAGE_FUSED", raising=False)
        else:
            monkeypatch.setenv("GPUWM_RK_STAGE_FUSED", word)
        labels[word] = [row[0] for row in early_dynamics._rk_units((49, 274, 199))]
    assert labels["1"] == labels["on"] == labels[""] == labels[None]
    assert any(name.startswith("rk_stage_r3_wide") for name in labels["1"])
    assert any(name.startswith("rk_stage_r3_safe") for name in labels["safe"])
    assert labels["0"] == []


def test_order_5_changes_three_numbers_and_order_3_none():
    """The text of order 3 is what every kernel cache and pack holds."""
    shape = (49, 274, 199)
    three, five = stage.source(shape, True, False), stage.source(shape, True, False, (5, 5))
    assert stage.source(shape, True, False, (3, 3)) == three
    changed = [(a, b) for a, b in zip(three.splitlines(), five.splitlines(), strict=True) if a != b]
    assert [(a.strip(), b.strip()) for a, b in changed] == [("rdx,rdy,nz,ny,nx,1,1,1,1,3);", "rdx,rdy,nz,ny,nx,1,1,1,1,5);")] * 3
    mixed = stage.source(shape, True, False, (5, 3))
    assert sum(a != b for a, b in zip(three.splitlines(), mixed.splitlines(), strict=True)) == 1       # w alone


def test_the_early_compile_asks_for_the_order_of_the_run(monkeypatch):
    from gpuwm import early_dynamics
    _any_compiler(monkeypatch)

    monkeypatch.setattr(stage, "_allowed", lambda: True)
    monkeypatch.setenv("GPUWM_RK_STAGE_FUSED", "1")
    shape = (49, 274, 199)
    three, five = ({row[0]: row[1] for row in early_dynamics._rk_units(shape, orders)} for orders in ((3, 3), (5, 5)))
    assert set(three) - set(five) == {"rk_stage_r3_wide_49_274_199_stage_b"}
    assert set(five) - set(three) == {"rk_stage_r3_wide_49_274_199_v55_stage_b"}
    assert five["rk_stage_r3_wide_49_274_199_v55_stage_b"] == stage.source(shape, True, False, (5, 5))
    monkeypatch.setenv("GPUWM_RK_STAGE_FUSED", "safe")
    assert not list(early_dynamics._rk_units(shape, (5, 5)))
