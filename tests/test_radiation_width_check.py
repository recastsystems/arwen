"""A radiation width set by hand that no solver call can take stops before the preparation."""
import pytest

from gpuwm.config import DEFAULT_COLUMN_CHUNK, RunConfig
from gpuwm.core import rrtmgp
from gpuwm.physics_compat import PhysicsVerticalPreflightError, validate_resolved_physics_vertical_levels
from gpuwm.physics_vertical_contract import rrtmgp_above_model_layer_counts, widest_rrtmgp_chunk

NAME = "GPUWM_RRTMGP_COLUMN_CHUNK"


def _run(nz=160, side=400, **own):
    return RunConfig(nx=side, ny=side, nz=nz, dx=300., dy=300., ztop=20000., dt=1.5, run_seconds=60.,
                     ra_lw_physics=own.pop("ra_lw_physics", 4), ra_sw_physics=own.pop("ra_sw_physics", 4),
                     ra_rrtmg_variant="rte-rrtmgp", **own)


@pytest.mark.parametrize("nz", [49, 128, 153, 154, 160, 256, 384])
@pytest.mark.parametrize("top", [1000., 5000.])
def test_the_bound_is_the_solvers(nz, top):
    widest = widest_rrtmgp_chunk(nz, top)
    layers = nz + max(rrtmgp_above_model_layer_counts(top))
    rrtmgp.check_index_extent(widest, layers, 256)
    with pytest.raises(ValueError, match="32-bit"):
        rrtmgp.check_index_extent(widest + 1, layers, 256)


@pytest.mark.parametrize("where", ["setting", "environment"])
def test_a_width_set_by_hand(monkeypatch, where):
    monkeypatch.delenv(NAME, raising=False)
    widest = widest_rrtmgp_chunk(160, 5000.)
    def check(width, cfg=None):
        if where == "environment":
            monkeypatch.setenv(NAME, str(width))
        chunk = width if where == "setting" else DEFAULT_COLUMN_CHUNK
        return validate_resolved_physics_vertical_levels(cfg or _run(), p_top=5000., column_chunk=chunk)
    check(widest)
    with pytest.raises(PhysicsVerticalPreflightError, match=f"the largest width that fits is {widest}\\."):
        check(widest + 1)
    check(150000, _run(side=200))       # 40,000 columns in all: no chunk is that wide
    check(50000, _run(nz=128))


def test_what_the_check_leaves_alone(monkeypatch):
    monkeypatch.delenv(NAME, raising=False)
    # The automatic width, a call without the model top, and a domain that certainly runs in windows.
    validate_resolved_physics_vertical_levels(_run(nz=256), p_top=5000., column_chunk=DEFAULT_COLUMN_CHUNK)
    validate_resolved_physics_vertical_levels(_run(), column_chunk=150000)
    monkeypatch.setenv(NAME, "150000")
    validate_resolved_physics_vertical_levels(_run(), p_top=5000.)
    validate_resolved_physics_vertical_levels(_run(ra_lw_physics=0, ra_sw_physics=1), p_top=5000., column_chunk=150000)
