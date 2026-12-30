"""Shin-Hong (bl_pbl_physics = 11) source generations.

Kept free of CuPy so configuration, registry and restart code can read it
on a host without a device.
"""

#: ``wrf_461``: WRF v4.6.1 phys/module_bl_shinhong.F (sha256 99f44dbe...),
#: byte-identical in v4.7.1; kernels/shinhong.cu.  ``wrf_480``: WRF v4.8.0
#: phys/physics_mmm/bl_shinhong.F90 (MMM 550b5b49, sha256 7d258836...) with
#: phys/module_bl_shinhong.F (sha256 c7bfe363...); kernels/shinhong_480.cu.
#: ``wrf_481``: WRF v4.8.1 phys/physics_mmm/bl_shinhong.F90 (MMM d524bc9b,
#: sha256 3ccc0f23...) with phys/module_bl_shinhong.F (sha256 a32f17d8...);
#: kernels/shinhong_480.cu with the edits of :func:`shinhong481_source`.
SHINHONG_GENERATIONS = ("wrf_481", "wrf_480", "wrf_461")
SHINHONG_DEFAULT_GENERATION = "wrf_481"
SHINHONG_SOURCES = {
    "wrf_461": {
        "kernel_module": "shinhong",
        "source_commit": "d66e442fccc04111067e29274c9f9eaccc3cef28",
        "source_sha256": "99f44dbeb5e586b96be14424b8ab27c9986ffbd81f007f41fb8528d8ea466d56",
    },
    "wrf_480": {
        "kernel_module": "shinhong_480",
        "source_commit": "06d4240ae989cc3e50af412bb472df3d9048783c",
        "physics_mmm_commit": "550b5b494758ad2756394e93cb08b5709b8feb83",
        "source_sha256": "7d2588364d95519024d4914273e6a4953f1baa393261e0035f9a7198fbc9d961",
        "wrapper_sha256": "c7bfe36353a9db6f4fd471a5ca13287efb4b92d5c12ff2797af685eb536cb5dc",
        "restart_algorithm_identity": "shinhong-wrf-v4.8.0-v1",
    },
    "wrf_481": {
        "kernel_module": "shinhong_480",
        "source_commit": "e209f84a1a811424990a8f2f373a0b77c0d35f0d",
        "physics_mmm_commit": "d524bc9b",
        "source_sha256": "3ccc0f2322e5d1f637ca22d97b3950a0ec9c51a86f61c47fb07ce3d996f7f936",
        "wrapper_sha256": "a32f17d8011a0d50af0145745d3a87e4b44aef967006761651758c24e6292e11",
        "restart_algorithm_identity": "shinhong-wrf-v4.8.1-v1",
    },
}


def shinhong481_source(source: str) -> str:
    """shinhong_480's unit with WRF 4.8.1's statements (bl_shinhong.F90 line numbers).

    Public domain, transcribed as the unit is.  With the stratocumulus option
    off, what moves is the entrainment fraction: it is formed from
    1 + 5 u*^3/w*^3 (:1113) and not from the sum over w*^3, the same number
    but for rounding, and finite where w* is nought.  The YSU form of the heat
    flux now hands its flux to the TKE chain (:1292).  The rest is the
    stratocumulus option: its cloud-top search runs on the virtual liquid
    water temperature, goes up from the dry top and stops at the first
    stable level (:860-879), and there is one for stable nights (:951-968).
    """
    from gpuwm.mp_generations import _once
    # The unit carries the 4.6.1 text in front, with some of the same lines.
    first = _EDITS_481[0][1]
    earlier, _, rest = source.partition(first)
    rest = first + rest if len(rest) else ""
    for label, old, new in _EDITS_481:
        rest = _once(rest, old, new, f"Shin-Hong {label}")
    return earlier + rest


def _search_481(denominator: str) -> str:
    return f"""        const real scu_ref = {denominator};
        for (int k = 2; k <= klpbl; ++k) {{
            if (!stable && k >= kpbl) {{
                brdn = brup;
                real spdk2 = sh8_maxc(SH_UX(k) * SH_UX(k)
                                     + SH_VX(k) * SH_VX(k), 1.0f);
                brup = (SH8_THLVX(k) - thermalli)
                     * (G * za[k] / scu_ref) / spdk2;
                kpbl = k;
                stable = brup > brcr;
            }}
        }}
    }}
"""


_EDITS_481 = (
    ("liquid water temperature",
     """#define SH8_THLIX(k) __fdiv_rn(SH_TX(k) - XLV * SH_QCX(k) / CP \\
                               - 2.834e6f * SH_QIX(k) / CP, SH_PI2DX(k))
""",
     """#define SH8_THLIX(k) (SH_THX(k) - XLV * SH_QCX(k) / CP \\
                      - 2.834e6f * SH_QIX(k) / CP)
#define SH8_THLVX(k) (SH8_THLIX(k) * (1.0f + ep1 * SH_QVX(k)))
"""),
    ("cloud-top parcel", "    real thermalli = SH8_THLIX(1);\n",
     "    real thermalli = SH8_THLVX(1);\n"),
    ("cloud-top search",
     """        int kcld = kpbl;
        bool definebrup = false;
        real thlix1 = SH8_THLIX(1);
        for (int k = 2; k <= klpbl; ++k) {
            if (k >= kcld) {
                real spdk2 = sh8_maxc(SH_UX(k) * SH_UX(k)
                                     + SH_VX(k) * SH_VX(k), 1.0f);
                real bruptmp = (SH8_THLIX(k) - thermalli)
                             * (G * za[k] / thlix1) / spdk2;
                stable = bruptmp >= brcr;
                if (definebrup) {
                    kpbl = k;
                    brup = bruptmp;
                    definebrup = false;
                }
                if (!stable) {
                    brdn = bruptmp;
                    definebrup = true;
                    pblflg = true;
                }
            }
        }
    }
""",
     """        if (pblflg) {
            stable = false;
            brup = brdn;
        }
""" + _search_481("SH8_THLVX(1)")),
    ("w* floor", "        if (wstar != 0.0f) {\n",
     "        if (fabsf(wstar) > 1.0e-15f) {\n"),
    ("stable cloud-top search",
     """    if (!sfcflg && hpbl < zq[2]) {
        int k = kpbl;
""",
     """    if (if_scu) {
        if (!sfcflg && hpbl < zq[2]) {
            stable = false;
            brup = brdn;
        }
""" + _search_481("SH8_THLIX(1)") + """    if (!sfcflg && hpbl < zq[2]) {
        int k = kpbl;
"""),
    ("scale dependency",
     """    if (pblflg) {
        hgamu = hgamu * pu1;
        hgamv = hgamv * pu1;
        hgamq = hgamq * pq1;
    }
""", ""),
    ("entrainment fraction",
     "            entfrac = cent * fent * sh8_minc(wm3 / wstar3, 2.0f);\n",
     """            const real ratio = 1.0f + 5.0f * ust3 / sh8_maxc(wstar3, 1.0e-15f);
            entfrac = cent * fent * sh8_minc(ratio, 2.0f);
"""),
    ("scale dependency after entrainment",
     "    for (int k = 1; k <= klpbl; ++k) {           // :851-863\n",
     """    if (pblflg) {                                // 4.8.1:1092-1101
        hgamu = hgamu * sh_pu(dxy, cslen);
        hgamv = hgamv * sh_pu(dxy, cslen);
        hgamq = hgamq * sh_pq(dxy, cslen);
    }
    for (int k = 1; k <= klpbl; ++k) {           // :851-863
"""),
    ("counter-gradient flux of the TKE chain",
     """            else
                hvalue = hgamt / hpbl + hfxpbl * zfacent[k] / xkzh[k];
""",
     """            else {
                hvalue = hgamt / hpbl + hfxpbl * zfacent[k] / xkzh[k];
                mf[k] = hvalue * xkzh[k];
            }
"""),
)
