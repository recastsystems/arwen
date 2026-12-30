"""Shape constants retain ABI, conditional signatures and generic source."""
import pytest
from gpuwm import numerics
from gpuwm.core.kernel_shape import FUNCTIONS, GRID_AT_LAUNCH, mynn_tier, shape_defines, specialize_source
from gpuwm.core.kernels import module_source


def test_generic_sources_are_untouched():
    for name in FUNCTIONS:
        source = module_source(name)
        assert specialize_source(name, source, ()) == source
        assert specialize_source(name, source, (("EXISTING_TIER", 128),)) == source
    assert shape_defines("advection", "advect_u", (44, 70, 120)) == ()


def test_conditional_signature_and_comments_keep_abi():
    source = '''// void advance_nested_phi_w(int nz) { misleading comment
void advance_nested_phi_w(
#if GPUWM_WRF_EXACT
 int nz, int ny, int nx, const float* muts)
#else
 int nz, int ny, int nx)
#endif
{ float x = 0; for (int k=0; k<nz; ++k) x += k; }
void advance_w_phi_msf(int nz,int ny,int nx) { return; }
void advance_mu_th_msf(int nz,int ny,int nx) { return; }
void advance_frame_phi_w_ring(int nz,int ny,int nx) { return; }
'''
    defs = tuple(zip(("GPUWM_SHAPE_NZ", "GPUWM_SHAPE_NY", "GPUWM_SHAPE_NX"), (44, 70, 120)))
    shaped = specialize_source("acoustic", source, defs)
    assert shaped.count("int gpuwm_runtime_nz") == 5
    assert shaped.count("constexpr int nz = 44;") == 4
    assert "// void advance_nested_phi_w(int nz) { misleading comment" in shaped
    assert "for (int k=0; k<nz; ++k) x += k;" in shaped
    assert "const float* muts)" in shaped


@pytest.mark.parametrize("shape", [(0,70,120), (44,-1,120), (True,70,120), (44,70), (44,2**30,3)])
def test_invalid_shape_refused_before_compile(shape):
    with pytest.raises(ValueError):
        shape_defines("acoustic", "advance_mu_th_msf", shape)


def test_partial_shape_refused():
    with pytest.raises(ValueError, match="incomplete"):
        specialize_source("acoustic", "", (("GPUWM_SHAPE_NZ",44),))


def test_mynn_column_stride_past_int32_offsets_keeps_the_generic_kernel():
    # NVRTC 12.9 segfaults compiling mynn_pbl[MYNN_GSD41] once a constant
    # element offset of the 80 x (nz + 1) plume block reaches 2**31: 536,870
    # columns compile at nz = 49 and 536,871 crash (the 1232 x 1124 x 49
    # pre-warm, owed-merges 26 Nov 06:55Z).
    for name in ("mynn_pbl", "mynn_dmp_sibling", "mynn_pbl_v61"):
        func = FUNCTIONS[name][0]
        assert shape_defines(name, func, (49, 1, 536870)) != ()
        assert shape_defines(name, func, (49, 1, 536871)) == ()
        assert shape_defines(name, func, (49, 1, 1232 * 1124)) == ()
    # The forecast's own MYNN launches stay specialized at the chunk width.
    assert shape_defines("mynn_pbl", "mynn_dmp_mf_columns", (49, 1, 98304)) != ()


GRID = (("GPUWM_SHAPE_NZ", 49), ("GPUWM_SHAPE_NY", 466), ("GPUWM_SHAPE_NX", 584))


def test_every_domain_size_asks_for_the_same_text(monkeypatch):
    """A grid in the text compiles the unit again at the first start on every other domain size."""
    monkeypatch.setattr(numerics, "_mode", "fast")
    for name, function in sorted(GRID_AT_LAUNCH):
        assert function in FUNCTIONS[name]
        assert shape_defines(name, function, (49, 466, 584)) == ()
    launched = {mynn_tier("mynn_pbl", (("MYNN_GSD41", 1), ("MYNN_FAST_MATH", 1))
                          + shape_defines("mynn_pbl", "mynn_dmp_mf_columns", (49, 1, columns)))
                for columns in (34018, 136072)}
    # The levels stay in the MYNN text; its columns come with the launch.
    assert launched == {(("MYNN_GSD41", 1), ("MYNN_FAST_MATH", 1), ("GPUWM_SHAPE_NZ", 49),
                         ("MYNN_RUNTIME_COLUMNS", 1))}


def test_kernels_the_compiler_fuses_otherwise_keep_the_grid_in_the_text(monkeypatch):
    """Without it one of two added products goes into the fused operation instead of the other (sm_89 and sm_90)."""
    monkeypatch.setattr(numerics, "_mode", "fast")
    for function in ("advance_w_phi_msf", "advance_mu_th_msf", "advance_nested_phi_w"):
        assert shape_defines("acoustic", function, (49, 466, 584)) == GRID
    from gpuwm.core.advection import text_grid
    grid = (49, 466, 584)
    assert text_grid(open_x=True, spec=False, shape=grid) == grid       # the open eastern edge
    assert text_grid(open_x=True, spec=True, shape=grid) == ()
    assert text_grid(open_x=False, spec=False, shape=grid) == ()
    assert shape_defines("advection", "flux_div_scalar", grid) == GRID


def test_strict_mode_keeps_the_grid_in_the_text(monkeypatch):
    """Strict promises the words of the texts it was proven with: 80 of 242 history arrays moved without the grid."""
    monkeypatch.setattr(numerics, "_mode", "strict")
    from gpuwm.core.advection import text_grid
    assert text_grid(open_x=True, spec=True, shape=(49, 466, 584)) == (49, 466, 584)
    for name in ("acoustic", "advection", "diagnostics", "lbc_state"):
        for function in FUNCTIONS[name]:
            assert shape_defines(name, function, (49, 466, 584)) == GRID
