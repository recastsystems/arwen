"""No microphysics scheme ends below the deepest column the model has.

The acoustic core admits 1024 levels. A scheme that keeps a column in arrays of a fixed length is compiled with longer
ones above that length; nothing about the scheme or the card says that 256 levels are the most. Until 3.1.4 eight
schemes refused a 300-level storm nest for the length of an array.
"""
import pytest

from gpuwm.core import preflight, thompson_deep
from gpuwm.physics_registry import physics_registry
from gpuwm import physics_vertical_contract as contract

MODEL = contract.ACOUSTIC_VERTICAL_LEVEL_BOUNDS[1]
#: A scheme with an end of its own: option and why no work can lift it. Empty, and meant to stay so.
ENDS_FOR_A_REASON = {}


def _options():
    for name, option in physics_registry()["components"]["microphysics"]["options"].items():
        if option.get("implemented") is True:
            yield name, option


def test_every_scheme_reaches_the_depth_of_the_model():
    assert MODEL == 1024
    ends, seen = {}, 0
    for name, option in _options():
        bounds = option.get("consumers", {}).get("vertical_level_bounds")
        if bounds is None:      # no column kernel of its own: off, and SASE's own row
            assert name in ("off", "sase"), name
            continue
        seen += 1
        most = bounds["maximum"]
        if bounds["contract_constant"] is not None:
            assert most == getattr(contract, bounds["contract_constant"])[1], name
        if most is not None and most < MODEL:
            ends[name] = most
    assert seen >= 34 and set(ends) == set(ENDS_FOR_A_REASON), ends


@pytest.mark.parametrize("nz", (1, 40, 64, 65, 128, 200, 256))
def test_nothing_changes_up_to_256_levels(nz):
    """No define, so the kernels up to 256 levels keep their text, their key and their words."""
    for define in ("KESS_KMAX", "MY2_KMAX_GENERIC", "MORR_KMAX_GENERIC"):
        assert thompson_deep.capacity_defines(define, nz) == ()
    assert thompson_deep.capacity(nz) == 256


@pytest.mark.parametrize("define,unit", (("KESS_KMAX", "kessler"), ("MY2_KMAX_GENERIC", "milbrandt2"),
                                         ("MORR_KMAX_GENERIC", "morrison")))
@pytest.mark.parametrize("nz,length", ((257, 384), (300, 384), (513, 768), (1024, 1024)))
def test_a_deeper_column_compiles_the_same_text_with_longer_arrays(define, unit, nz, length):
    from gpuwm.core.kernels import module_source, module_source_int_defines
    defines = thompson_deep.capacity_defines(define, nz)
    assert defines == ((define, length),)
    deep, shipped = module_source_int_defines(unit, defines), module_source(unit)
    shipped_line, moved_line = f"#define {define} 256", f"/* {define}: set by the caller */"
    assert deep.replace(f"#define {define} {length}\n", "", 1).replace(moved_line, shipped_line) == shipped != deep


@pytest.mark.parametrize("unit,nz,frame", (("kessler", 384, 7680), ("milbrandt2", 384, 3072), ("morrison", 1024, 20480),
                                           ("morrison_aero", 384, 4656), ("ntu", 384, 13888), ("gsfcgce_refl", 600, 30608)))
def test_the_price_grows_with_the_arrays(unit, nz, frame):
    assert preflight.deep_column_frame_bytes(unit, nz) == frame
    assert any(unit in units for units in preflight.DEEP_COLUMN_UNITS.values())


def test_ntu_and_sbu_take_the_same_depths():
    from gpuwm.core.column_microphysics import column_kernel_row
    row = column_kernel_row(13)
    assert [row.capacity(nz) for nz in (64, 65, 256, 257, 300, 1024)] == [64, 128, 256, 384, 384, 1024]
    with pytest.raises(ValueError, match="1024"):
        row.capacity(1025)


def test_lin_runs_from_a_workspace_where_the_frame_ends():
    """Its 73 arrays in the frame: 9 GiB of a 16 GB card at 256 levels, more than the card at 512."""
    from gpuwm.core import column_lanes as lanes
    own = lanes.LIN_FRAME_LEVELS
    assert own in (128, 256) and lanes.UNITS["lin"] == ("LIN_KMAX", own)
    assert lanes.defines("lin", 80) == lanes.defines("lin", own) == ()
    assert lanes.defines("lin", own + 1) == (("LIN_KMAX", own + 32),) and lanes.defines("lin", 1024) == (("LIN_KMAX", 1024),)
    for nz in (own + 1, 300, 1024):
        assert 0 < lanes.workspace_bytes("lin", nz, 250_000) <= lanes.WORKSPACE_BUDGET_BYTES


@pytest.mark.parametrize("nz,fast,double", ((80, 608, 2016), (300, 1488, 5536), (1024, 4384, 17120)))
def test_tempo_has_a_price_that_follows_the_depth(nz, fast, double, monkeypatch):
    from datetime import datetime
    from gpuwm.config import RunConfig
    from gpuwm.experiment import experiment_from_run_config
    cfg = RunConfig(nx=8, ny=6, nz=nz, dx=3000.0, dy=3000.0, ztop=20000.0, dt=10.0, run_seconds=10.0, mp_physics="tempo")
    exp = experiment_from_run_config(cfg, datetime(2026, 11, 18, 6))
    import gpuwm.numerics
    for strict, frame in ((False, fast), (True, double)):
        monkeypatch.setattr(gpuwm.numerics, "is_strict", lambda strict=strict: strict)
        assert preflight.kernel_local_frame_bytes(exp)["tempo"] == frame
