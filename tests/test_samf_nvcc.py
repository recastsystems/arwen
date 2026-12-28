"""CPU checks for the compiler used by the experimental SAMF derivative."""

import inspect

import pytest

from gpuwm.ad import samf_nvcc


def executable(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.touch(mode=0o755)
    return str(path)


@pytest.fixture
def wheel(tmp_path, monkeypatch):
    class Distribution:
        def locate_file(self, path):
            return tmp_path / path

    monkeypatch.setattr(samf_nvcc.metadata, "distribution", lambda _: Distribution())
    monkeypatch.setenv("PATH", str(tmp_path))
    which = samf_nvcc.shutil.which
    monkeypatch.setattr(samf_nvcc.shutil, "which", lambda path: None if path.startswith("/usr/local/") else which(path))
    root = tmp_path / "nvidia/cu13"
    executable(root / "bin/nvcc")
    executable(root / "nvvm/bin/cicc")
    for name in ("include/cuda_runtime.h", "include/crt/host_config.h", "nvvm/libdevice/libdevice.10.bc"):
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    return root


def test_wheel_supplies_nvcc(wheel):
    assert samf_nvcc.require_samf_nvcc() == str(wheel / "bin/nvcc")


def test_path_precedes_wheel(wheel, tmp_path):
    binary = executable(tmp_path / "nvcc")
    assert samf_nvcc.require_samf_nvcc() == binary


@pytest.mark.parametrize("missing", ["bin/nvcc", "nvvm/bin/cicc", "nvvm/libdevice/libdevice.10.bc",
                                     "include/crt/host_config.h", "include/cuda_runtime.h"])
def test_incomplete_wheel_refuses_before_compile(wheel, missing):
    from gpuwm.ad.gfs_v17.analytical.samf_ad_fast import _compile_nvcc_cubin_path

    (wheel / missing).unlink()
    with pytest.raises(RuntimeError, match=r"nvcc.*SAMF.*pip install 'gpuwm\[fast-adjoint\]'.*PATH"):
        _compile_nvcc_cubin_path("unused.cuh", ())


@pytest.mark.parametrize("slot_class", ["SamfChainSlotTwin", "Cnvc90SlotTwin"])
def test_slot_checks_nvcc_only_for_fast_derivatives(monkeypatch, slot_class):
    from gpuwm.ad.gfsv17_convection import slots

    make_slot = getattr(slots, slot_class)

    def missing():
        raise RuntimeError("missing nvcc")

    monkeypatch.setattr(samf_nvcc, "require_samf_nvcc", missing)
    monkeypatch.delenv("GPUWM_GFS_V17_ANALYTICAL_AD", raising=False)
    make_slot()
    monkeypatch.setenv("GPUWM_GFS_V17_ANALYTICAL_AD", "1")
    with pytest.raises(RuntimeError, match="missing nvcc"):
        make_slot()


def test_build_cubins_compiles_what_the_twins_load(monkeypatch):
    """The files built before the window are the files its twins ask for.  The reverse was once prepared with the
    other contraction, so the run compiled it again beside its recorded tape."""
    from gpuwm.ad.gfs_v17.analytical import samf_ad_fast as F

    asked = []
    monkeypatch.setattr(F, "_compile_nvcc_cubin_path",
                        lambda src, defs, extra=(): asked.append((src, defs, extra)) or f"cubin{len(asked)}")
    monkeypatch.setattr(F, "_MOD_CHAIN", {})
    monkeypatch.setattr(F, "_MOD_CNVC", {})
    import cupy as cp
    monkeypatch.setattr(cp, "RawModule", lambda path: type("M", (), {"get_function": lambda self, name: name})())
    for held in (False, True):
        for mode in ("tl", "ad"):
            asked.clear()
            assert len(F.build_cubins((mode,), held_massflux=held)) == 2
            built = set(asked)
            asked.clear()
            F._MOD_CHAIN.clear(), F._MOD_CNVC.clear()
            for twin, load in ((F.SamfAnalyticalF32Twin, lambda f: F._chain_module(mode, held_massflux=held, fmad=f)),
                               (F.Cnvc90AnalyticalF32Twin, lambda f: F._cnvc90_module(mode, fmad=f))):
                load(inspect.signature(twin).parameters["fmad"].default)
            assert set(asked) == built
    with pytest.raises(ValueError, match="tl or ad"):
        F.build_cubins(("primal",))


def test_build_cubins_follows_the_named_stabilisation(monkeypatch):
    from gpuwm.ad.gfs_v17 import stabilize
    from gpuwm.ad.gfs_v17.analytical import samf_ad_fast as F

    held = []
    monkeypatch.setattr(F, "_compile_nvcc_cubin_path", lambda src, defs, extra=(): held.append(defs) or "x")
    for flag in (False, True):
        held.clear()
        monkeypatch.setattr(stabilize.AdStabilizationPolicy, "from_env",
                            classmethod(lambda cls: type("P", (), {"samf_held_massflux": flag})()))
        F.build_cubins(("ad",))
        assert any("-DSAMF_TWIN_HELD_MF" in d for d in held) is flag
