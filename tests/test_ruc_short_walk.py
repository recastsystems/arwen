"""Byte comparisons at all six launch boundaries, including failed columns."""

import ctypes
import hashlib
import sys
from types import SimpleNamespace

import numpy as np
import pytest

import ruc_on_processor as cpu
from gpuwm.core import regional_speed, ruc_tier as tier

_SWITCH = "GPUWM_RUC_SHORT_WALK"
_FIXES = ("CANOPY_DRIP", "GROUND_COVER", "SOIL_BOOKS", "SNOW_BOOKS",
          "DRAINAGE", "LEAF_TRANSPIRATION", "GROUND_VAPOUR", "LEVEL_HEAT", "SNOW_PARTS", "SNOW_MELT_SHARE")


def _configure(patch, enabled):
    patch.setattr(regional_speed, "_mode_now", lambda: "fast")
    patch.setattr(regional_speed, "wrf_exact_requested", lambda: False)
    for i, name in enumerate(_FIXES):
        patch.setenv("GPUWM_RUC_" + name, str((enabled >> i) & 1))
    patch.setenv("GPUWM_RUC_HEAT_BOOKS", "0")


def _pair(patch, levels=9, **options):
    options.setdefault("fast_libm", True)
    patch.setenv(_SWITCH, "0")
    old = tier.ruc_fused_source(levels, **options)
    patch.delenv(_SWITCH)
    return old, tier.ruc_fused_source(levels, **options)


def test_source_gate(monkeypatch):
    from gpuwm.core.ruc_short_walk import short_walk

    _configure(monkeypatch, 255)
    old, new = _pair(monkeypatch)
    assert hashlib.sha256(old.encode()).hexdigest() == "acac57dd74e90d95d291ffea6ede887fb54308bb1f9162f7878e44522574e036"
    assert old != new == short_walk(old)
    _configure(monkeypatch, 1023)                        # with the two mends of patchy snow too
    parts, new = _pair(monkeypatch)
    assert parts != old and parts != new == short_walk(parts)
    _configure(monkeypatch, 255)
    old, new = _pair(monkeypatch)
    monkeypatch.setenv(_SWITCH, "1")
    assert new == tier.ruc_fused_source(9, fast_libm=True)
    with pytest.raises(RuntimeError):
        short_walk(old.replace("if (limit <= 166)", "if (limit < 167)"))
    with pytest.raises(RuntimeError):
        short_walk(old.replace("!isfinite(a69[c])", "!isfinite(a69[c+1])"))
    for options in (dict(levels=6), dict(fast_libm=False), dict(spp=True),
                    dict(soilprop="wrf_461")):
        old, new = _pair(monkeypatch, **options)
        assert old == new
    with tier.ruc_snow_closure_scope(True):
        old, new = _pair(monkeypatch)
        assert old == new
    monkeypatch.setenv("GPUWM_RUC_HEAT_BOOKS", "1")
    old, new = _pair(monkeypatch)
    assert old == new


def test_cache_owner(monkeypatch):
    from importlib import import_module
    from gpuwm.core import kernels

    kernel_manifest = import_module("gpuwm.certify.kernel_manifest")

    _configure(monkeypatch, 255)
    monkeypatch.setattr(regional_speed, "fast_libm_enabled", lambda: True)
    monkeypatch.setattr(tier, "_RUC_FUSED_MODULES", {})
    monkeypatch.setattr(kernels, "_compile_observed", lambda *args: None)
    keys = []
    monkeypatch.setattr(kernel_manifest, "record_module", lambda key, **kw: keys.append(key))
    device = SimpleNamespace(Device=lambda: SimpleNamespace(id=0))

    def module(code, **kw):
        return SimpleNamespace(get_function=lambda name: code)

    monkeypatch.setitem(sys.modules, "cupy", SimpleNamespace(cuda=device, RawModule=module))

    def get(setting):
        monkeypatch.setenv(_SWITCH, setting)
        return tier.ruc_fused_kernel("ruc_sfctmp_stage1", 9)

    old, new = get("0"), get("1")
    assert old != new and get("0") is old
    assert len(keys) == len(set(keys)) == 2


class _Trace(cpu.Columns):
    """Observe complete public outputs. The private slab is reused between leaves."""

    def _call(self, name, *args):
        args = list(args)
        if name == "ruc_driver_prologue":
            args[-5] = ctypes.c_int(1)  # lakemodel
        if name == "ruc_sfctmp_stage0":
            if self.case == "invalid":
                # Refuse invalid root counts at the surface interface.
                # The irrigation loop still receives the prologue's counts.
                self.roots = self.integer[3].copy()
                self.roots[4:6] = (0, 99)
                self.slots[72] = self.roots.ctypes.data
                self.at["qvg"][6:9] = (np.nan, np.inf, -np.inf)
                self.at["soilm1d"][8, 9] = np.inf
            if isinstance(self.case, int):
                args[-2] = ctypes.c_int(self.case)
                self.sflags[self.case // 64] = 1 << (self.case % 64)
                self.at["conflx"][0] = -1
                self.at["tso1d"][7, 1] = np.nan
        if self.case == "invalid":
            if name == "ruc_sfctmp_stage1":
                self.out["soilm1d"][4, 10] = np.nan
            if name == "ruc_sfctmp_stage2":
                self.out["iland"][11:13] = (-3, 999)
                self.out["snowrat"][13] = np.inf
        super()._call(name, *args)
        if "driver" in name:
            arrays = [self.storage, self.integer, self.run, self.flags]
            if name.endswith("commit"):
                arrays += list(self.field.values())
        else:
            arrays = [*self.out.values(), self.sflags, self.alive]
        self.trace[name] = [a.tobytes() for a in arrays]

    def execute(self, case, seed):
        self.case, self.trace = case, {}
        rng = np.random.default_rng(seed)
        n = self.n
        ice, water = case == "ice", case in ("lake", "water")
        self.category["ivgtyp"][:] = (self.water if water else self.ice if ice or case == "sheet"
                                      else rng.choice([1, 5, 7, 10, 12, 13, 16], n))
        self.category["isltyp"][:] = 14 if water else 16 if ice or case == "sheet" else 6
        top = rng.uniform(256, 271 if ice or case == "sheet" else 305, n)
        snow = rng.choice([0., .03, 1., 8., 50., 180.], n)
        if case in ("bare", "invalid") or isinstance(case, int):
            snow[:] = 0
        if case == "invalid":
            snow[10] = 80.
            self.category["ivgtyp"][:2] = (-1, self.nv + 1)
        hail = (rng.random(n) < .2) * .4 if case == "mixed" else 0.
        air = top + rng.uniform(-2, 3, n)
        vapour = np.where(air < 273, .001, .005)
        values = dict(tso=top + rng.uniform(-1, 1, (9, n)), soilmois=1 if ice or water else .28,
                      soilt=top, tbot=top, xland=2 if water else 1, xice=float(ice), lakemask=float(case == "lake"),
                      shdmin=5, shdmax=60, vegfra=0 if ice else rng.uniform(0, 90, n), canwat=rng.uniform(0, 1, n),
                      snoalb=.7, albbck=.2, alb=np.where(snow > 0, .7, .2), emiss=.95, lai=1,
                      psfc=95190, p8w=95000, t3d=air, qv3d=vapour, rho3d=1.2, z3d=20, chs=.012,
                      chs2=.015, cqs2=.015, cpm=1007, glw=300, gsw=rng.uniform(0, 850, n),
                      qvg=vapour, qsg=vapour, qsfc=vapour, tsk_save=top, tsk_sea=top, soilt1=top,
                      tsnav=np.minimum(top - 273.15, 0), snow=snow, snowh=snow / rng.uniform(100, 550, n),
                      snowc=np.minimum(snow / 32, 1), rainbl=hail, rainncv=hail, frzfrac=1, graupelncv=hail)
        for name, value in values.items():
            self.field[name][:] = value
        self.field["tso"][-1] = 271.4 if ice else top
        self.field["sh2o"][:] = self.field["soilmois"] * np.where(top < 273, .5, 1.)
        self.field["mavail"][:] = .65
        self.field["flhc"][:] = 14.5
        self.field["flqc"][:] = .00936
        if case == "mixed":
            # Force dense ice on warm ground, thin melting packs and a
            # scattered mix of open water, lake and fractional sea ice.
            self.field["snow"][::7] = .05
            self.field["snowh"][::7] = .0001
            self.field["snowc"][::7] = .05 / 32
            self.field["xland"][1::11] = 2
            self.field["lakemask"][2::11] = 1
            self.field["xice"][3::11] = .75
            self.category["ivgtyp"][3::11] = self.ice
            self.category["isltyp"][3::11] = 16
        self.scratch.fill(-123)
        for out in self.out.values():
            out.fill(-123)
        if case == "invalid":
            self.field["canwat"][2] = np.nan
            self.field["tso"][8, 3] = -np.inf
        try:
            self.step(12., 1)
        except FloatingPointError:
            assert case == "invalid" or isinstance(case, int), self.refusals()[:4]
            # The processor harness normally stops before the refused commit.
            layout = self.layout
            targets = np.array([self.field[k].ctypes.data for k in layout.DRIVER_TARGET_NAMES], np.uint64)
            self._call("ruc_driver_commit", np.array([self.storage.ctypes.data], np.uint64), targets,
                       self.flags, self.sflags, ctypes.c_int(layout.SFCTMP_FLAG_WORDS), ctypes.c_int(n))
        else:
            assert case != "invalid" and not isinstance(case, int)
            if case == "mixed":
                assert np.all(self.flags[36:] > 0) and self.flags[36:].sum() == n
                assert (self.out["smelt"] > 0).any()
            else:
                assert self.flags[36 + {"water": 1, "lake": 2, "ice": 3}.get(case, 0)] == n
        if case == "invalid":
            assert self.sflags[self.layout.SFCTMP_FLAG_WORDS + 136] == 4 << 32
            assert self.sflags[self.layout.SFCTMP_FLAG_WORDS + 719] != np.iinfo(np.uint64).max
        return self.trace


@pytest.mark.parametrize("fixes,hail,snow", [(0, False, "wrf_461"), (255, True, "wrf_461"), (85, True, "wrf_461"),
                                             (170, False, "wrf_461"), (0, True, "wrf_461"), (255, False, "wrf_461"),
                                             (0, False, "wrf_45"), (255, True, "wrf_45"), (170, True, "wrf_45"),
                                             (255, False, "wrf_45")])
def test_all_words(monkeypatch, tmp_path_factory, fixes, hail, snow):
    _configure(monkeypatch, fixes)
    with tier.ruc_hail_melt_scope(hail):
        texts = _pair(monkeypatch, snow=snow)
        if snow == "wrf_45":  # against the generated stages, without any of the shortenings
            with monkeypatch.context() as plain:
                plain.setattr(tier, "_specialized", lambda *args: False)
                texts = tier.ruc_fused_source(9, snow=snow, fast_libm=True), texts[1]
    assert texts[0] != texts[1]
    libs = [cpu.library(tmp_path_factory.mktemp("land"), t, ("-O0",)) for t in texts]
    if None in libs:
        pytest.skip("no host compiler")
    cases = ("bare", "mixed", "ice", "water", "sheet", "lake", "invalid", 0, 14, 132, 166, 216)
    for seed, case in enumerate(cases):
        n = 3001 if seed < 6 else 37
        old, new = [_Trace(lib, n).execute(case, seed + 100 * fixes + 20 * hail) for lib in libs]
        assert tuple(old) == tuple(new) == cpu.KERNELS
        for kernel in old:
            for field, (a, b) in enumerate(zip(old[kernel], new[kernel], strict=True)):
                if a != b:
                    first = next(i for i, (x, y) in enumerate(zip(a, b)) if x != y)
                    pytest.fail(f"{case} {kernel} array {field} differs at byte {first}")
