"""What is written into a module's own memory is there again after the battery's change of numerics mode."""
import numpy as np
import pytest


@pytest.mark.gpu
def test_a_dropped_module_comes_back_with_its_table():
    import cupy as cp

    from conftest import drop_kernel_handles
    from gpuwm.core import uwpbl

    def table():
        return cp.asnumpy(cp.ndarray((len(uwpbl.ESTBL),), dtype=cp.float64, memptr=uwpbl._module().get_global("UW_ESTBL")))

    np.testing.assert_array_equal(table(), uwpbl.ESTBL)
    drop_kernel_handles()
    np.testing.assert_array_equal(table(), uwpbl.ESTBL)


@pytest.mark.gpu
def test_a_dropped_thompson_unit_is_given_its_step_again(monkeypatch):
    """The replayed graph of the microphysics reads the step from a word of the unit's module, written when the step changes."""
    import cupy as cp

    from conftest import drop_kernel_handles
    from gpuwm import numerics
    from gpuwm.core import thompson_f32

    monkeypatch.setenv("GPUWM_NUMERICS", "fast")
    monkeypatch.setattr(numerics, "_mode", "fast")
    monkeypatch.setenv("GPUWM_THOMPSON_F32", "1")

    def step():
        word = thompson_f32.aerosol_module("thompson_aerosol_sat").get_global("thompson_graph_dt")
        return float(cp.ndarray((1,), dtype=cp.float32, memptr=word)[0])

    for _ in range(2):      # the second time in the module that came back
        with thompson_f32.graph_step(12.5, ("thompson_aerosol_sat_f32",)):
            assert step() == 12.5
        drop_kernel_handles()


@pytest.mark.gpu
def test_a_dropped_nssl_module_builds_its_tables_again():
    """A forecast with graupel and hail shapes of its own builds the collection tables once, by a kernel of the module."""
    import cupy as cp

    from conftest import drop_kernel_handles
    from gpuwm.core import nssl2_fused_gs
    from gpuwm.core.kernels import load_module_int_defines
    from gpuwm.core.nssl2_shape import shape_defines

    shapes = (0.0, 1.0, 7, 2)

    def table():
        """The first 18 words: the collection coefficients of the nine categories."""
        nssl2_fused_gs._ensure_init_tables(shapes)
        module = load_module_int_defines("nssl2_shape_gs", tuple(sorted(shape_defines(shapes))))
        words = cp.cuda.UnownedMemory(module.get_global_var("g_nssl2_gs_tables"), 18 * 4, module)
        return cp.asnumpy(cp.ndarray((18,), dtype=cp.float32, memptr=cp.cuda.MemoryPointer(words, 0)))

    drop_kernel_handles()
    built = table()
    assert built.any()
    drop_kernel_handles()
    np.testing.assert_array_equal(table(), built)
