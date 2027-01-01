"""cuda_cache publishes its settings, so a copy of a factory made elsewhere can be cached the same way.

gpuwm-hex's same-host rank scope rebuilds engine factories in a private namespace per rank. It knew how to re-cache
functools.lru_cache factories (cache_parameters) but not cuda_cache ones, so every rank copy ran uncached: RRTMGP's
McICA jump tables were rebuilt for every radiation chunk (a warm radiation call at 120 km on two ranks of one card: 175-272 ms uncached, 70-72 ms cached).
"""

from gpuwm.core import device_cache, rrtmgp
from gpuwm.core.device_cache import cuda_cache


def test_cuda_cache_publishes_its_parameters():
    @cuda_cache(maxsize=8, ready=True)
    def tables(n):
        return n

    @cuda_cache(stream=True)
    def scratch(n):
        return n

    assert tables.cuda_cache_parameters == {"maxsize": 8, "stream": False, "ready": True}
    assert scratch.cuda_cache_parameters == {"maxsize": None, "stream": True, "ready": False}
    assert not hasattr(tables, "cache_parameters")  # functools' name keeps its own meaning


def test_the_rrtmgp_jump_tables_carry_their_parameters():
    assert rrtmgp._mcica_jump_tables.cuda_cache_parameters == {"maxsize": 8, "stream": False, "ready": True}
    assert device_cache.cuda_cache is cuda_cache


def test_mskf_aerosol_kernel_matches_the_launch_mode(monkeypatch):
    """The fast column takes an extra pointer. Exercise both caches without launching a mismatched kernel."""
    import sys
    from types import SimpleNamespace

    from gpuwm import numerics
    from gpuwm.core.kernels import no_ftz

    compiled = []

    def build(name, defines, fast_libm):
        source, _ = no_ftz.module_recipe_no_ftz(name, defines)
        fast = "#define GPUWM_MSKF_FAST 1" in source
        compiled.append(fast)
        return SimpleNamespace(get_function=lambda symbol: (symbol, fast))

    with monkeypatch.context() as patch:
        def column(mode):
            patch.setattr(numerics, "_mode", mode)
            return no_ftz.get_kernel_no_ftz("mskf", "mskf_column")

        device = SimpleNamespace(id=0)
        patch.setitem(sys.modules, "cupy", SimpleNamespace(cuda=SimpleNamespace(Device=lambda: device)))
        patch.setattr(device_cache, "_install_prebuilt_images", lambda: None)
        patch.setattr(no_ftz, "_compile_module_no_ftz", build)
        no_ftz.get_kernel_no_ftz.cache_clear()
        try:
            fast = column("fast")
            assert fast == ("mskf_column", True)
            assert column("strict") == ("mskf_column", False)
            assert column("fast") is fast
            assert compiled == [True, False]
        finally:
            no_ftz.get_kernel_no_ftz.cache_clear()
