"""GFS v17's fused binary32 TEMPO kernel: a rain level the first sedimentation sub-step empties.

TEMPO's semi-Lagrangian rain sedimentation (GFS v17 runs it) re-derives every level's rain from the
accumulated tendency after each sub-step, and a level counts as raining, with a fall speed of its own,
when that rain is above the floor r1 = 1e-12 kg m-3.  For a level the first sub-step emptied, the value
that comes back is r1 plus the rain the level held times the relative density change of the call's rain
evaporation: above the floor wherever any rain evaporated.  The semi-Lagrangian deformation limit then
carries that level's fall speed down the column in the next sub-step.

Breakage this prevents: read back in binary32 the sum is r1 give or take the rounding of the rain the
level held, so the fused kernel kept or dropped the level's fall speed as rounding fell (78 % kept on
2,048 real 60 km columns where the binary64 column keeps 93 %), and surface rain was 3 % low in total
against the binary64 column on the same inputs.  The kernel now forms the sum from its two small terms.

The unfused binary32 column (gpuwm.core.tempo_fast: every other TEMPO runtime's semi-Lagrangian sedimentation in
fast numerics, the long steps of an ArWen-route global suite among them, and GFS v17 with
``GPUWM_TEMPO_GFS_FAST=0``) read the same sum back the same way and lost the same rain: 3.3 % in total on 32
perturbed copies of the 2,048 columns.  Its transform of the TEMPO headers now forms the sum from the same terms.

ArWen+ TEMPO (gpuwm.core.arwen_plus_tempo) is built from that transform with evaporation loops of its own.  It did not
compile after the transform changed ("cond_evap anchor drifted"), and its columns have to keep the term too.
"""
import numpy as np
import pytest

from gpuwm.core import tempo_runtime as trt


def _rain_shaft_columns(cp, nz=55, ncol=64, rh=0.97):
    """A warm rain shaft in slightly subsaturated air on 100 m levels: heavy rain in the lowest 2 km under
    800 m of very light rain.  One 360 s call takes two semi-Lagrangian sub-steps; the first empties the
    light layer's upper levels to the floor, and the rain that evaporated there (under 1e-9 kg/kg, below
    one binary32 rounding of the density) is what keeps those levels raining in binary64."""
    dz = np.full(nz, 100.0)
    z = np.cumsum(dz) - 50.0
    t = 293.0 - 6.0e-3 * z
    p = 100000.0 * np.exp(-z / 8000.0)
    es = 611.2 * np.exp(17.67 * (t - 273.15) / (t - 29.65))
    qvs = 0.622 * es / (p - es)
    qv = np.where(z < 2800.0, rh, 0.3) * qvs
    exner = (p / 100000.0) ** (287.05 / 1004.6)
    qr = np.where(z < 2000.0, 2.0e-4, np.where(z < 2800.0, 1.0e-8, 0.0))
    scale = 1.0 + 0.003 * np.arange(ncol)
    host = {"t": np.repeat((t / exner)[:, None], ncol, axis=1), "p": np.repeat(p[:, None], ncol, axis=1),
            "qv": np.repeat(qv[:, None], ncol, axis=1), "dz": np.repeat(dz[:, None], ncol, axis=1),
            "qr": qr[:, None] * scale[None, :], "nr": 3.5e7 * qr[:, None] * scale[None, :]}
    fields = {}
    for name in trt.STATE_FIELDS:
        a = host.get(name, np.zeros((nz, ncol)))
        fields[name] = cp.asarray(np.ascontiguousarray(a[:, None, :].astype(np.float32)))
    pii = cp.asarray(np.ascontiguousarray(np.repeat(exner[:, None], ncol, axis=1)[:, None, :].astype(np.float32)))
    return fields, pii


def _surface_rain(cp, monkeypatch, binary64, rh, host_constants="gfs", fused=True):
    from gpuwm import numerics
    from gpuwm.tempo_assets import ensure_tempo_tables
    monkeypatch.setattr(numerics, "mode", lambda: "fast")
    if fused:
        monkeypatch.delenv("GPUWM_TEMPO_GFS_FAST", raising=False)
    else:
        monkeypatch.setenv("GPUWM_TEMPO_GFS_FAST", "0")
    if binary64:
        monkeypatch.setenv("GPUWM_TEMPO_FAST_FLOAT", "0")
    else:
        monkeypatch.delenv("GPUWM_TEMPO_FAST_FLOAT", raising=False)
    nz, ncol = 55, 64
    rt = trt.TempoRuntime(table_dir=ensure_tempo_tables(), nz_max=nz, hailaware=False, version="v3.2.5",
                          host_constants=host_constants)
    assert rt.fast_float == (not binary64)
    fields, pii = _rain_shaft_columns(cp, nz, ncol, rh)
    cfg = trt.TempoConfig(aerosolaware=False, hailaware=False, hailhyperaware=False, semi_sedi=1, refl10cm=False)
    rt.first_call = True
    out = rt.step(fields, 360.0, cfg, exner=pii, skip_coldiag=True)
    # the binary32 kernel asked for is what is under test; the binary64 column is the same TEMPO source untouched
    assert (rt._gfs_fast_mod is not None) == (fused and not binary64)
    return cp.asnumpy(cp.asarray(out["surface"]["rain_precip"])).reshape(-1).astype(np.float64)


@pytest.mark.gpu
@pytest.mark.parametrize("rh", [0.97, 0.999])
def test_fused_kernel_keeps_the_fall_speed_of_an_emptied_evaporating_level(monkeypatch, rh):
    cp = pytest.importorskip("cupy")
    rain64 = _surface_rain(cp, monkeypatch, True, rh)
    rain32 = _surface_rain(cp, monkeypatch, False, rh)
    assert rain64.min() > 0.3            # mm in the call: every column rains
    ratio = rain32 / rain64
    # before the fix: 22 of 64 columns (rh 0.97) and 11 of 64 (rh 0.999) were 3 to 31 % low
    assert np.abs(ratio - 1.0).max() < 1.0e-4, (float(ratio.min()), float(ratio.max()),
                                                int((np.abs(ratio - 1.0) > 0.03).sum()))


@pytest.mark.gpu
@pytest.mark.parametrize("host_constants", ["gfs", "tempo"])
@pytest.mark.parametrize("rh", [0.97, 0.999])
def test_unfused_column_keeps_the_fall_speed_of_an_emptied_evaporating_level(monkeypatch, rh, host_constants):
    cp = pytest.importorskip("cupy")
    rain64 = _surface_rain(cp, monkeypatch, True, rh, host_constants, fused=False)
    rain32 = _surface_rain(cp, monkeypatch, False, rh, host_constants, fused=False)
    assert rain64.min() > 0.3
    ratio = rain32 / rain64
    assert np.abs(ratio - 1.0).max() < 1.0e-4, (float(ratio.min()), float(ratio.max()),
                                                int((np.abs(ratio - 1.0) > 0.03).sum()))


def _arwen_plus_step(cp, monkeypatch, runtime, binary64, rh, cloud):
    from gpuwm import numerics
    from gpuwm.tempo_assets import ensure_tempo_tables
    monkeypatch.setattr(numerics, "mode", lambda: "fast")
    if binary64:
        monkeypatch.setenv("GPUWM_TEMPO_FAST_FLOAT", "0")
    else:
        monkeypatch.delenv("GPUWM_TEMPO_FAST_FLOAT", raising=False)
    nz, ncol = 55, 64
    rt = runtime(table_dir=ensure_tempo_tables(), nz_max=nz, version="v3.2.5")
    fields, pii = _rain_shaft_columns(cp, nz, ncol, rh)
    if cloud:           # no rain at the start: the cloudy columns' own path, whose rain is all made in the call
        fields["qc"] = cp.where(fields["qr"] > 0, cp.float32(3.0e-3) * fields["qr"] / fields["qr"].max(), 0).astype(cp.float32)
        fields["nc"] = cp.where(fields["qc"] > 0, cp.float32(5.0e7), 0).astype(cp.float32)
        fields["qr"][...] = 0
        fields["nr"][...] = 0
    fields["nwfa"][...] = 1.0e9
    fields["nifa"][...] = 1.0e6
    cfg = trt.TempoConfig(semi_sedi=1, refl10cm=False)
    eff = tuple(cp.zeros_like(fields["t"]) for _ in range(3))
    rt.first_call = False
    out = rt.step(fields, 360.0, cfg, exner=pii, eff_out=eff, skip_coldiag=True)
    return cp.asnumpy(cp.asarray(out["surface"]["rain_precip"])).reshape(-1).astype(np.float64)


@pytest.mark.gpu
@pytest.mark.parametrize("cloud", [False, True], ids=["raining", "cloudy"])
@pytest.mark.parametrize("rh", [0.97, 0.999])
def test_arwen_plus_columns_keep_the_fall_speed_of_an_emptied_evaporating_level(monkeypatch, rh, cloud):
    cp = pytest.importorskip("cupy")
    from gpuwm.core.arwen_plus_tempo import ArwenPlusTempoRuntime
    calls = []
    fast = ArwenPlusTempoRuntime._can_use_arwen_fast
    monkeypatch.setattr(ArwenPlusTempoRuntime, "_can_use_arwen_fast",
                        lambda self, *a: calls.append(fast(self, *a)) or calls[-1])
    rain64 = _arwen_plus_step(cp, monkeypatch, trt.TempoRuntime, True, rh, cloud)
    rain32 = _arwen_plus_step(cp, monkeypatch, ArwenPlusTempoRuntime, False, rh, cloud)
    assert calls == [True], "the ArWen+ columns did not run"
    assert rain64.min() > 0.05
    ratio = rain32 / rain64
    print("rain ratio", rh, cloud, float(ratio.min()), float(ratio.max()), float(rain64.min()))
    assert abs(ratio.mean() - 1.0) < 1.0e-4, float(ratio.mean())
    assert np.abs(ratio - 1.0).max() < 1.0e-3, (float(ratio.min()), float(ratio.max()),
                                                int((np.abs(ratio - 1.0) > 0.03).sum()))


def test_arwen_plus_tempo_builds_its_text_with_the_trace_rain_check():
    from pathlib import Path
    from gpuwm.core.arwen_plus_tempo import kernel_source
    text = kernel_source(Path(trt.__file__).resolve().parent / "kernels" / "tempo325")
    # the check itself, and the first sub-step's call of the raining and of the cloudy columns
    assert text.count("rain_check_and_update_semi(") == 3
    assert text.count("T.prv_rev, W.T._sed_r, n == 1") == 2
    assert text.count("W.T._sed_r[k] = T.prv_rev[k] * C.global_dt") == 2


def test_the_trace_rain_check_is_in_the_binary32_kernels_alone():
    """The pinned TEMPO headers and the binary64 column are not touched: the fused kernel carries the check in its
    own source and the unfused binary32 column in its transform of the headers."""
    from pathlib import Path
    from gpuwm.core.tempo_fast import kernel_source
    from gpuwm.core.tempo_gfs_fast import KERNEL_GFS_FAST
    assert "gfs_rain_trace_k" in KERNEL_GFS_FAST and "mask_rr_evap" in KERNEL_GFS_FAST
    column = kernel_source(Path(trt.__file__).resolve().parent / "kernels" / "tempo325")
    assert column.count("rain_check_and_update_semi(") == 2 and "T.prv_rev, W.sed_r, n == 1" in column
    kernels = Path(trt.__file__).resolve().parent / "kernels"
    for sub in ("tempo", "tempo325"):
        for header in sorted((kernels / sub).glob("*.cuh")):
            text = header.read_text(encoding="utf-8")
            assert ("gfs_rain_trace_k" not in text and "mask_rr_evap" not in text
                    and "rain_check_and_update_semi" not in text), header.name
