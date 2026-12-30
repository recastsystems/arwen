"""Do not let a stress or column optimization escape its ordered route."""
from dataclasses import replace

from gpuwm.core import arwen_plus as ap, les_fast, les_mixing
from test_les_diagnostic_ccn import _storm, automatic


def test_storm_subswitches(monkeypatch, automatic):
    cfg = _storm()
    names = ("TKE_DIFFUSION", "BRICK", "STREAM_COLUMNS")
    for name in names:
        monkeypatch.delenv("GPUWM_LES_" + name, raising=False)
    assert not any(les_fast.storm_operator(cfg, n) for n in names)
    with ap.offline_child_scope():
        for c in (cfg, replace(cfg, nssl_ccn_on=-1), replace(cfg, dx=1000/27, dy=1000/27, dt=5/27)):
            assert all(les_fast.storm_operator(c, n) for n in names)
        for name in names:
            with monkeypatch.context() as m:
                m.setenv("GPUWM_LES_" + name, "0")
                for n in names:
                    assert les_fast.storm_operator(cfg, n) == (n != name)
        thompson = replace(cfg, mp_physics=8)
        assert [les_fast.storm_operator(thompson, n) for n in names] == [True, True, True]
        for c in (replace(cfg, mp_physics=28), replace(cfg, km_opt=3),
                  replace(cfg, nssl_ccn_on=1), replace(cfg, nz=321)):
            assert not any(les_fast.storm_operator(c, n) for n in names)
        for k, v in (("GPUWM_LES_FAST", "0"), ("GPUWM_LES_ROUTES", "0"),
                     ("GPUWM_NUMERICS", "strict"), ("GPUWM_WRF_EXACT", "1"),
                     ("GPUWM_FAST_DEFAULTS", "0")):
            with monkeypatch.context() as m:
                m.setenv(k, v)
                assert not any(les_fast.storm_operator(cfg, n) for n in names)


def test_moisture_variant_only_specializes_strides():
    text = les_mixing._brick_source()
    assert les_mixing._BRICK == (8, 8, 8)
    assert text.replace("void les_brick(", "void les_scalar_stress(").replace(
        "constexpr int sx = 8, sy = 8, sz = 8;",
        "const int sx = blockDim.x, sy = blockDim.y, sz = blockDim.z;").replace(
        "real fx[sx*sy*sz], fy[sx*sy*sz];", "real fx[512], fy[512];") == les_mixing._source()
