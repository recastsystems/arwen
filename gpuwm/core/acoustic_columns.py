"""Mapped regional substeps with the time-centered thermal ratio formed in the mass sweep."""
from __future__ import annotations

from functools import lru_cache

import numpy as np

from gpuwm.core import acoustic as ac, settled, wrf_later
from gpuwm.core.arwen_plus_acoustic import _kernel, acoustic_source
from gpuwm.core.state import DTYPE


def _compact_columns(nz: int, ny: int, nx: int) -> bool:
    """The whole staggered box, including the extra w level, fits signed indices."""
    return 3 <= nz and (int(nz) + 1) * (int(ny) + 1) * (int(nx) + 1) <= 0x7fffffff


def _depth_ready(cfg) -> bool:
    """The depth tier of the separate W solve, which a large-eddy nest may pass.

    That tier sizes the column array of the separate solve. The mapped
    launches below keep their recurrences in registers and in global
    volumes, so one image serves every depth. The optional joined column
    does contain that array, and both callers here leave it off. Other
    domains keep the tier.
    """
    if ac._fusion_enabled(cfg.nz):
        return True
    from gpuwm.core import acoustic_fusion, arwen_plus
    return (acoustic_fusion.ENABLED and not ac.WRF_EXACT
            and ac.get_kernel is ac._LOADER_GET_KERNEL
            and ac._w_phi_kernel is ac._LOADER_W_PHI_KERNEL
            and arwen_plus.les_child(cfg))


def _mapped_domain(cfg) -> bool:
    """A main domain or a live nest with either thermal coordinate: no launch here reads which one theta is, and the
    edges of a nest come from the same table and frame as those of a main domain."""
    from gpuwm.core import arwen_plus
    return arwen_plus.moist_coordinates(cfg) or bool(
        not getattr(cfg, "use_theta_m", 0) and getattr(cfg, "moist", False)
        and bool(getattr(cfg, "specified", False)) != bool(getattr(cfg, "nested", False))
        and not getattr(cfg, "dfi_opt", 0) and not getattr(cfg, "chem_sets", ""))


def _replace(source: str, old: str, new: str, count: int = 1) -> str:
    if source.count(old) != count:
        raise RuntimeError(f"ArWen+ acoustic column source moved at {old!r}")
    return source.replace(old, new)


def _seed_source() -> str:
    """Parallelize the two loops in small_step_init_column by level.

    Recompute both adjacent phi differences from the immutable stage
    fields. Reading ph_pp here would race the block writing the next
    level. The old and new pressure seeds still share one rounded value.
    """
    from gpuwm.core.kernels import module_source
    source = module_source("dycore")
    start = source.index("void small_step_init_column(")
    column = source[start:source.index("\n}", start) + 2]
    column = _replace(column, "    mu_pp[c] = mupp;",
                      "    int k = blockIdx.y;\n    if (k == 0) mu_pp[c] = mupp;")
    column = _replace(column, "for (int k = 0; k <= nz; ++k) {", "{")
    column = _replace(column, "for (int k = 0; k < nz; ++k) {", "if (k < nz) {")
    column = _replace(column, "rn_sub(ph_pp[h + st], ph_pp[h])",
                      "rn_sub(rn_sub(php0[h + st], php[h + st]), rn_sub(php0[h], php[h]))")
    preamble = source[:source.index('extern "C" __global__')]
    return preamble + 'extern "C" __global__\n' + column


def level_seed_kernel():
    return _kernel("level_seed", _seed_source, "small_step_init_column")


def _compact_source(unit: str = "acoustic") -> str:
    """Move the averaged theta quotient into the mass update.  ``unit``: gpuwm.core.wrf_later.acoustic.

    th_cur, th_new and t_c are live there.  The old separate solver loaded
    four volumes (old and new theta, thb, thp) for that quotient.  Now it
    reads one volume from al_pp, dead until the reverse sweep, which
    replaces it with the diagnosed specific volume for the next substep.
    The boundary rows skip both parts and get alpha from the frame kernel.
    """
    source = acoustic_source(unit)
    start = source.index("void advance_mu_th_msf_fast(")
    split = source.index("void advance_w_phi_msf_fast(", start)
    end = source.index("\n}", split) + 2
    mu, w = source[start:split], source[split:end]
    mu = _replace(mu, "int open_x, int open_y, int spec_zone)",
                  "int open_x, int open_y, int spec_zone, real epssm)")
    mu = _replace(mu, "    mu_pp[c] = arn_add(mupp_cur, arn_mul(dtau, mass_tendency));", """
    real mu_new = arn_add(mupp_cur, arn_mul(dtau, mass_tendency));
    mu_pp[c] = mu_new;
    real muts = (mub2d[c] + mup[c]) + mu_new;
    real ep1 = 1.0f + epssm;
    real em1 = 1.0f - epssm;""")
    mu = _replace(mu, "th_pp_old[ci] = th_cur;", "", 2)
    mu = _replace(mu, "th_pp_old,", "theta_ave,")
    mu = _replace(mu, "th_pp[ci] = th_cur + dtau_msf", "real th_new = th_cur + dtau_msf")
    # Keep the original two FFMA roundings. Reusing th_new would
    # otherwise let NVRTC contract the opposite addends in both sums.
    mu = _replace(mu, "(msft_c * (hx + hy) + rdnw[k] * (wdtn_kp1 - wdtn_k))",
                  "__fmaf_rn(msft_c, hx + hy, rdnw[k] * (wdtn_kp1 - wdtn_k))")
    mu = _replace(mu, "        wdtn_k = wdtn_kp1;", """        th_pp[ci] = th_new;
        theta_ave[ci] = (0.5f * __fmaf_rn(ep1, th_new, em1 * th_cur))
                      / ((c1h[k] * muts + c2h[k]) * t_c);
        wdtn_k = wdtn_kp1;""")
    w = _replace(w, "    const real* __restrict__ th_pp_old,\n", "")
    w = _replace(w, """real theta_dn = (0.5f * (ep1 * th_pp[c] + em1 * th_pp_old[c]))
               / ((c1h[0] * muts + c2h[0]) * (thb[boff] + thp[c]));""",
                 "real theta_dn = al_pp[c];")
    w = _replace(w, """real theta_up = (0.5f * (ep1 * th_pp[h] + em1 * th_pp_old[h]))
                   / ((c1h[k] * muts + c2h[k]) * (thb[(size_t)k * bstr + boff] + thp[h]));""",
                 "real theta_up = al_pp[h];")
    # The bottom of the forward sweep waits longest for back substitution.
    # Keep its first 18 levels in 18 KiB per 128-thread block. Each lane
    # owns one column in both arrays. The two highest phi RHS values still
    # stay in registers, even on columns shorter than the shared prefix.
    w = _replace(w, "    int c = blockIdx.x", """    constexpr int kept = 18;
    __shared__ real lower_w[kept][128], lower_phi[kept][128];
    int c = blockIdx.x""")
    w = _replace(w, "        w_pp[h] = w_prev;", """        if (k <= kept) lower_w[k - 1][threadIdx.x] = w_prev;
        else w_pp[h] = w_prev;""")
    w = _replace(w, "if (k > 1) ph_pp[(size_t)(k - 1) * st + c] = rhs_lo;", """if (k > 1) {
            if (k <= kept + 1) lower_phi[k - 2][threadIdx.x] = rhs_lo;
            else ph_pp[(size_t)(k - 1) * st + c] = rhs_lo;
        }""")
    w = _replace(w, "(w_pp[f] - gam[f] * w_und_above)",
                 "((k <= kept ? lower_w[k - 1][threadIdx.x] : w_pp[f]) - gam[f] * w_und_above)")
    w = _replace(w, "? rhs_lo : ph_pp[f]",
                 "? rhs_lo : (k <= kept ? lower_phi[k - 1][threadIdx.x] : ph_pp[f])")
    # Both launches use 128 threads.  With compact indices the mass kernel
    # can fit five such blocks in 64K registers without spilling on sm_120.
    columns = "__launch_bounds__(128, 5)\n" + mu + w
    preamble = source[:source.index('extern "C" __global__')]
    return preamble + 'extern "C" __global__\n' + columns.replace("size_t", "int")


def _stage_source(unit: str = "acoustic") -> str:
    # The two identical pressure seeds let us keep the previous value by
    # alternating destinations, including in the one-cell boundary ring.
    return _replace(_compact_source(unit), "p_pp_old[ci] = p_pp[ci];", "", 2)


def _label(form: str, unit: str) -> str:
    """The name a form's image is kept under: the form's own for the kept text."""
    return form + unit.removeprefix("acoustic")


def _get_compact_kernel(name: str, rotate: bool, unit: str = "acoustic"):
    if rotate:
        return _kernel(_label("compact_stage", unit), lambda: _stage_source(unit), name)
    return _kernel(_label("compact", unit), lambda: _compact_source(unit), name)


def _retained_columns(unit: str = "acoustic"):
    """Use stage A's rounded full theta in the stencil and the EOS.

    thp is rebound to that sum, while the frame keeps its original inputs.
    The vertical solve also has c2a[k-1] available. Form the lower
    diagonal with the same products and division as compact_coefs.
    """
    text = _stage_source(unit)
    text = _replace(text, "thb[base3d ? (int)c : 0] + thp[c]", "thp[c]")
    text = _replace(text, """thb[(int)(k + 1) * bstr + (base3d ? (int)c : 0)]
                   + thp[ci + st]""", "thp[ci + st]")
    text = _replace(text, "real tb_shared = base3d ? 0.0f : thb[bk];", "")
    for face in ("ce", "cw", "cn", "cs"):
        text = _replace(text, f"(base3d ? thb[bk + {face}] : tb_shared) + thp[", "thp[")
    text = _replace(text, "thb[(int)k * bstr + boff] + thp[f]", "thp[f]")
    text = _replace(text, "thb[boff] + thp[c]", "thp[c]")
    text = _replace(text, "    real c2a_dn = c2a[c];", """    real cof = 0.5f * dtau * G * (1.0f + epssm);
    cof *= cof;
    real c2a_dn = c2a[c];""")
    return _replace(text, "        w_prev = (w_new - a[h] * w_prev) * alpha[h];", """
        real fac = (moist_cq ? cqw[h] * cof : cof) * rdn_k;
        real hm = c1h[k - 1] * mut + c2h[k - 1];
        real fm = c1f[k - 1] * mut + c2f[k - 1];
        real ak = k == 1 ? 0.0f : -fac * rdnw[k - 1] * c2a_dn / (hm * fm);
        w_prev = (w_new - ak * w_prev) * alpha[h];
        c2a_dn = c2a_up;""")


def _step_signature(text, name):
    """Declarations in kernel argument order and the unmodified body."""
    header, tail = text.split("void " + name + "(", 1)
    args, body = tail.split(")\n{\n", 1)
    return header, [arg.strip() for arg in args.split(",")], body[:body.index("\n}")]


@lru_cache(maxsize=4)
def _streamed_step(retain, unit="acoustic"):
    """Keep the next two mass levels in front of W's forward solve.

    The W right-hand side at k needs ww[k+2]. Seed two layers first,
    then carry one centered ratio and one vertical flux. Each column
    still writes the raw flux used for the stage mean. The reverse solve
    replaces alpha'' at every level as before. Only rotated stages use
    this entry, so pressure is an output of W and no input to mass.
    """
    text = _retained_columns(unit) if retain else _stage_source(unit)
    header, mass, mu = _step_signature(text, "advance_mu_th_msf_fast")
    _, vertical, w = _step_signature(text, "advance_w_phi_msf_fast")
    # The identical names are the shared arguments of the separate
    # launches. Retain the W pressure destination, including its parity.
    drop = {"p_pp", "p_pp_old", "theta_ave"}
    mi = tuple(i for i, arg in enumerate(mass) if arg.split()[-1] not in drop)
    keys = {mass[i].split()[-1] for i in mi}
    wi = tuple(i for i, arg in enumerate(vertical) if arg.split()[-1] not in keys)
    declarations = [mass[i] for i in mi] + [vertical[i] for i in wi]

    start = mu.index("    for (int k = 0; k < nz; ++k) {", mu.index("real dtau_msf"))
    end = mu.index("\n    }", start)
    layer = mu[start:end].split("{", 1)[1]
    layer = _replace(layer, "theta_ave[ci] =", "real ratio =")
    layer = _replace(layer, "ww_pp[ci + st] = wwk;", "ww_pp[ci + st] = wwk; raw = wwk;")
    mu = mu[:start] + """    ww_pp[nz * st + c] = 0.0f;
    auto layer = [&](int k, real& raw) {
        raw = 0.0f;
""" + layer + """
        return ratio;
    };
    real ww_cur, ww1;
    real theta_dn = layer(0,ww_cur);
    real theta_next = layer(1,ww1);
"""
    # The mass boundary path updates only the frame and returns, so
    # these are precisely the interior columns the W pass used to see.
    w = w[:w.index("    int c = blockIdx.x")] + w[w.index("    int boff = "):]
    for line in ("real muts = mut + mupp;", "real ep1 = 1.0f + epssm;",
                 "real em1 = 1.0f - epssm;", "real ww_cur = ww_pp[st + c];",
                 "real theta_dn = al_pp[c];"):
        w = _replace(w, "    " + line, "")
    w = _replace(w, "real mupp = mu_pp[c];", "real mupp = mu_new;")
    # Read the same bottom flux the mass update just stored.
    if mu.count("ww_pp[c] = 0.0f;") != 1:
        raise RuntimeError("acoustic bottom flux seed moved")
    w = _replace(w, "(ww_cur + ww_pp[c])", "(ww_cur + 0.0f)")
    w = _replace(w, "real ww_nxt = ww_pp[(int)2 * st + c];", "real ww_nxt = ww1;")
    w = _replace(w, "        int kr = k + 1;", "        int kr = k + 1;\n        real theta_up = theta_next;")
    w = _replace(w, "            real ww_nxt = ww_pp[fr + st];",
                 "            real ww_nxt;\n            theta_next = layer(kr,ww_nxt);")
    w = _replace(w, "        real theta_up = al_pp[h];", "")
    # The split solve contracts different products in the two gradients.
    # Pin the same choices when mass and W share a compilation unit.
    w = _replace(w, "(ep1 * mupp + em1 * mu_pp_old[c])",
                 "__fmaf_rn(ep1, mupp, __fmul_rn(em1, mupp_cur))")
    for level in ("1", "kr"):
        w = _replace(w, f"(fnm[{level}] * wd_hi + fnp[{level}] * wd_lo)",
                     f"__fmaf_rn(fnp[{level}], wd_lo, __fmul_rn(fnm[{level}], wd_hi))")
    w = _replace(w, "ep1 * (rhs_hi - rhs_mid) + em1 * (phpp_up - phpp_cur)",
                 "__fmaf_rn(em1, phpp_up - phpp_cur, __fmul_rn(ep1, rhs_hi - rhs_mid))")
    w = _replace(w, "ep1 * (rhs_mid - rhs_lo) + em1 * (phpp_cur - phpp_dn)",
                 "__fmaf_rn(ep1, rhs_mid - rhs_lo, __fmul_rn(em1, phpp_cur - phpp_dn))", 2)
    w = _replace(w, "constexpr int kept = 18;", "constexpr int kept = 18;")
    prefix = header[:header.rindex('extern "C" __global__')]
    signature = 'extern "C" __global__ void __launch_bounds__(128,5) column_step(\n    '
    return prefix + signature + ",\n    ".join(declarations) + ")\n{\n" + mu + "\n" + w + "\n}\n", mi, wi


def chosen(cfg) -> bool:
    """Whether the settings of a domain take the mapped launches; its arrays are asked at the launch itself."""
    from gpuwm.core import acoustic_fusion as fusion, arwen_plus, dycore_fast
    return (not ac.WRF_EXACT and arwen_plus.on("ARWEN_PLUS_ACOUSTIC", cfg)
            and _mapped_domain(cfg) and cfg.spec_zone == 1 and not fusion.JOIN_COLUMN
            and _depth_ready(cfg) and min(cfg.ny, cfg.nx) > 2
            and _compact_columns(cfg.nz, cfg.ny, cfg.nx) and dycore_fast.acoustic_enabled())


def prepare_acoustic_substep_launch(state, cfg, dtau, coefficients, *, mudf=None, emdiv_args=None,
                                    sumflux=None, stage_substeps=None, stage_fields=None):
    """Reuse alpha'' for the inter-kernel ratio only between the UV read and W write.

    The specified frame and the upper limiter keep their existing launchers.
    No private buffer is rebound. A diagnostic probe, observer, or alternative
    column fusion still goes through the original launcher.
    """
    from gpuwm.core import acoustic_fusion as fusion, launch_observer
    if (chosen(cfg) and state.p.shape == (cfg.nz, cfg.ny, cfg.nx)
            and emdiv_args is not None and mudf is not None and state.has_msf
            and len(coefficients) == 8 and coefficients[7]
            and launch_observer.OBSERVER is None):
        try:
            return _mapped(state, cfg, dtau, coefficients, mudf, emdiv_args, stage_substeps,
                           sumflux, stage_fields)
        except fusion.FusionUnsupported as refusal:
            ac._warn_separate_substep(str(refusal))
    return ac.prepare_acoustic_substep_launch(state, cfg, dtau, coefficients, mudf=mudf,
                                             emdiv_args=emdiv_args, sumflux=sumflux)


@settled.by_domain(rests_on=lambda: (ac._substep_rests_on(), _kernel, _get_compact_kernel, _streamed_step))
def _mapped(s, cfg, dtau, coefficients, mudf, emdiv_args, stage_substeps, sumflux, stage_fields):
    nz, ny, nx = s.p.shape
    ac.wphi_level_tier(nz)
    c2a, a, alpha, gam, cqu, cqv, cqw, _ = coefficients
    ndim = ac._base3d(s)
    dims = np.int32(nz), np.int32(ny), np.int32(nx)
    dt = DTYPE(dtau)
    rdx, rdy = DTYPE(1 / cfg.dx), DTYPE(1 / cfg.dy)
    eps = DTYPE(cfg.epssm)
    one, zero = np.int32(1), np.int32(0)
    lid = np.int32(cfg.top_lid)
    frame = ac._frame_ring_launch(s, cfg, dt, c2a, nz, ny, nx)
    wind = ac.prepare_upper_wind_limiter(s, cfg, dtau)
    mu_old = s.scratch((ny, nx), "acoustic_mu_pp_old")
    rf = s.scratch((ny, nx), "acoustic_dmdt_rf_cache")
    # Only the fused RK producer can promise stage A's exact seed and
    # shared theta. Observer and partial-stage callers omit these fields.
    whole = stage_fields is not None and stage_substeps in (1, 2, 4, 6) and wind is None
    total = stage_fields[1] if whole else None
    # On the large grid, two or more repeated stencils repay one
    # vector pass even when the RK producer exports no full theta.
    # These mapped kernels place the centered ratio in alpha'', so
    # th_pp_old is disjoint and unused through the whole stage.
    form_theta = None
    if (whole and total is None and stage_substeps >= 2 and nx * ny >= 384 * 1024
            and s.thb.shape == s.p.shape):
        total = s.scratch(s.p.shape, "acoustic_th_pp_old")
        form_theta = (ac.get_kernel("bandwidth_glue", "glue_total_theta"),
                      ((s.p.size + 511) // 512,), (128,),
                      (s.thb, s.thp, total, np.uint64(s.p.size), np.int32(ny * nx), one))
    theta = total if total is not None else s.thp
    # The same named argument binding and audited emdiv/UV as acoustic.py.
    uv = (s.u_pp, s.v_pp, s.ru_t, s.rv_t, s.p_pp, s.p_pp_old, s.ph_pp, s.php, s.phb,
          s.alt, s.al_pp, s.pb, s.mup, s.mu_pp, s.mub2d, s.c1h, s.c2h, s.fnm, s.fnp,
          s.rdnw, cqu, cqv, one, s.cf1, s.cf2, s.cf3, lid, rdx, rdy, dt)
    suffix = (one, ndim, *dims, *ac._uv_emdiv_args(s, cfg, mudf))
    mu = (s.u_pp, s.v_pp, s.u, s.v, s.mup, s.mu_pp, mu_old, s.rmu_t, mudf, one,
          theta, s.thb, s.th_pp, s.al_pp, s.rth_t, s.ww_pp, s.p_pp, s.p_pp_old,
          s.dnw, s.rdnw, s.fnm, s.fnp, s.c1h, s.c2h, s.mub2d, s.msft, s.msfu, s.msfv,
          rdx, rdy, dt, ndim, *dims, one, one, one)
    w = (s.w_pp, s.ph_pp, s.rw_t, s.rph_t, s.ww_pp, s.mu_pp, mu_old, s.th_pp, s.al_pp,
         theta, s.thb, s.php, s.phb, s.alt, c2a, a, alpha, gam, s.mup,
         s.u_pp, s.v_pp, s.w, s.ht, s.rdn, s.rdnw, s.fnm, s.fnp, s.c1h, s.c2h,
         s.c1f, s.c2f, s.mub2d, cqw, one, s.msft, s.p_pp, s.al_pp,
         s.cf1, s.cf2, s.cf3, rdx, rdy, dt, eps, DTYPE(ac.damp_magnitude(cfg, dtau)),
         DTYPE(cfg.zdamp), one, one, one, ndim, lid, *dims)
    joined, _, written, _ = ac._prepare_joined(
        s, cfg, "advance_mu_th_msf", mu, "advance_w_phi_msf", w, False, None, 1,
        (*uv, DTYPE(0), *suffix), (*uv, DTYPE(cfg.smdiv), *suffix), emdiv_args, None, False)
    uv_kernel, uv_first, uv_later = joined
    uv_grid, uv_block = ((nz * (ny + 1) * (nx + 1) + 255) // 256,), (256,)
    grid, block = ((ny * nx + 127) // 128,), (128,)
    rotate = stage_substeps is not None
    unit = wrf_later.acoustic(cfg)
    from gpuwm.core import regional_speed
    # The upper-wind limiter only changes the saved stage winds, after W.
    # The joined step has read them by then, as the separate launches have.
    pipeline = ((whole or rotate and not cfg.use_theta_m) and nz == 49 and nx * ny >= 128 * 1024
                and regional_speed.fast_defaults_active())
    if whole and total is None and not pipeline and 64 <= nz <= 320:
        # The compact mass and W launches are independent between columns.
        # Keep the two-layer look-ahead only on a complete pressure rotation.
        from gpuwm.core import les_fast
        pipeline = les_fast.storm_operator(cfg, "STREAM_COLUMNS")
    if pipeline:
        import cupy as cp
        pipeline = cp.cuda.Device().compute_capability == "120"
    if pipeline:
        source, mi, wi = _streamed_step(total is not None, unit)
        label = _label("streamed_retained" if total is not None else "streamed_stage", unit)
        mu_kernel = _kernel(label, lambda: source, "column_step")
        w_kernel = None
    elif total is not None:
        retained = _label("retained_stage", unit), lambda: _retained_columns(unit)
        mu_kernel = _kernel(*retained, "advance_mu_th_msf_fast")
        w_kernel = _kernel(*retained, "advance_w_phi_msf_fast")
    else:
        mu_kernel = _get_compact_kernel("advance_mu_th_msf_fast", rotate, unit)
        w_kernel = _get_compact_kernel("advance_w_phi_msf_fast", rotate, unit)
    first_args = (*mu[:28], rf, one, *mu[28:], eps)
    later_args = (*mu[:28], rf, zero, *mu[28:], eps)
    # al_pp appears once at the W launch, never through two restrict pointers.
    w_args = w[:8] + w[9:]

    # Only a complete, unobserved RK stage starts with both pressures
    # seeded alike. Choose the first output so the final W and ring always
    # write p_pp and leave the preceding pressure in p_pp_old. Binding the
    # reversed arguments once also gives capture and eager the same order.
    if rotate:
        uv_reversed = tuple(s.p_pp_old if x is s.p_pp else s.p_pp if x is s.p_pp_old else x
                            for x in uv_later)
        w_reversed = tuple(s.p_pp_old if x is s.p_pp else x for x in w_args)
        frame_reversed = ac._frame_ring_launch(s, cfg, dt, c2a, nz, ny, nx, pressure=s.p_pp_old)
    if pipeline:
        def column_args(mass, vertical):
            return tuple(mass[i] for i in mi) + tuple(vertical[i] for i in wi)
        # The one-step stage finishes in p_pp. Even-length stages
        # start in p_pp_old and alternate destinations at each call.
        seed = column_args(first_args, w_reversed if stage_substeps % 2 == 0 else w_args)
        forward = column_args(later_args, w_args)
        backward = column_args(later_args, w_reversed)
    # Each even-numbered step reads the previous undamped wind and
    # the new wind together. The stage with one step has a zero seed.
    # Bind before capture so a replay only sees stable kernel arguments.
    means = {}
    bind = getattr(uv_kernel, "with_means", None)
    if whole and sumflux is not None and bind is not None:
        stage, _, refs = stage_fields
        single = stage_substeps == 1
        if not single or stage == 0:
            bound = bind(uv_first if single else uv_reversed, single)
            if bound is not None:
                winds = (*sumflux[:2], *refs[:2])
                for index in range(0 if single else 1, stage_substeps, 2):
                    finish = index + 1 == stage_substeps
                    phase = (np.int32(index >= 2), DTYPE(1 / stage_substeps if finish else 0))
                    uv_mean = (*uv_first, *winds) if single else (*uv_reversed, *winds, *phase)
                    means[index] = (*bound, uv_mean)

    write_old = False
    index = 0

    def launch(*, first):
        nonlocal write_old, index
        index = 0 if first else index + 1
        if first and form_theta is not None:
            form_theta[0](*form_theta[1:])
        if rotate:
            write_old = (stage_substeps % 2 == 0) if first else not write_old
        # A later UV uses the pressure written by the preceding substep.
        uv_args = uv_first if first else uv_later
        if rotate and not first and not write_old:
            uv_args = uv_reversed
        if index in means:
            wind_flux, face_grid, face_block, face_args = means[index]
            wind_flux(face_grid, face_block, face_args)
        else:
            uv_kernel(uv_grid, uv_block, uv_args)
        if pipeline:
            mu_kernel(grid, block, seed if first else (backward if write_old else forward))
        else:
            mu_kernel(grid, block, first_args if first else later_args)
            w_kernel(grid, block, w_reversed if write_old else w_args)
        if wind is not None:
            wind()
        (frame_reversed if write_old else frame)()

    launch.joined = (True, False)
    launch.joined_written = written
    launch.absorbs = frozenset(("emdiv", "uv_sumflux") if means else ("emdiv",))
    launch.graph_operands = (
        uv_kernel, uv_grid, uv_block, *uv_first, *uv_later, *means.values(), form_theta,
        grid, block, mu_kernel, *first_args, *later_args, w_kernel, *w_args,
        *(wind.graph_operands if wind else ()), *frame.graph_operands,
        *((stage_substeps, *uv_reversed, *w_reversed, *frame_reversed.graph_operands) if rotate else ()))
    return launch


def prepare_acoustic_coefficients(state, cfg, dtau, cq=None):
    """Generate sound speed and eliminate the tridiagonal rows in the same pass."""
    from gpuwm.core import arwen_plus, dycore_fast, launch_observer
    if (ac.WRF_EXACT or not arwen_plus.on("ARWEN_PLUS_ACOUSTIC", cfg)
            or not _mapped_domain(cfg) or launch_observer.OBSERVER is not None
            or not _depth_ready(cfg) or not dycore_fast.acoustic_enabled()
            or not state.has_msf or not _compact_columns(cfg.nz, cfg.ny, cfg.nx)
            or cq is None or not cq[3]):
        return ac.prepare_acoustic_coefficients(state, cfg, dtau, cq=cq)
    nz, ny, nx = cfg.nz, cfg.ny, cfg.nx
    ac.wphi_level_tier(nz)
    full = (nz + 1, ny, nx)
    coeff = (state.scratch((nz, ny, nx), "acoustic_c2a"),
             state.scratch(full, "acoustic_a"),
             state.scratch(full, "acoustic_alpha"),
             state.scratch(full, "acoustic_gamma"))
    args = (
        state.p, state.alt, state.mup, *coeff, state.rdn, state.rdnw,
        state.c1h, state.c2h, state.c1f, state.c2f, state.mub2d, cq[2], np.int32(1),
        DTYPE(dtau), DTYPE(cfg.epssm), np.int32(cfg.top_lid),
        np.int32(nz), np.int32(ny), np.int32(nx))
    kernel = _kernel("one_pass_coefs_256", _coefficient_source, "compact_coefs")
    kernel(((ny * nx + 255) // 256,), (256,), args)
    return coeff + cq


def _coefficient_source():
    return acoustic_source() + _COEFFICIENTS.replace("size_t", "int")


_COEFFICIENTS = r"""
// One forward pass.  The preceding level's sound speed and upper
// diagonal are in registers when eliminating the next row.
extern "C" __global__
void __launch_bounds__(256, 4) compact_coefs(const real* __restrict__ p, const real* __restrict__ alt,
                const real* __restrict__ mup,
                real* __restrict__ c2a, real* __restrict__ a,
                real* __restrict__ alpha, real* __restrict__ gam,
                const real* __restrict__ rdn, const real* __restrict__ rdnw,
                const real* __restrict__ c1h, const real* __restrict__ c2h,
                const real* __restrict__ c1f, const real* __restrict__ c2f,
                const real* __restrict__ mub2d,
                const real* __restrict__ cqw, int moist_cq,
                real dtau, real epssm, int top_lid,
                int nz, int ny, int nx)
{
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= ny * nx) return;
    size_t st = (size_t)ny * nx;
    real mut = mub2d[c] + mup[c];
    real cof = 0.5f * dtau * G * (1.0f + epssm);
    cof *= cof;

    real cm = GAMMA * p[c] / alt[c];
    real gm = 0.0f;
    real hm = c1h[0] * mut + c2h[0];
    real fm = c1f[0] * mut + c2f[0];
    real f = c1f[1] * mut + c2f[1];
    c2a[c] = cm;
    gam[c] = gm;
    for (int k = 1; k < nz; ++k) {
        size_t ix = (size_t)k * st + c;
        real ck = GAMMA * p[ix] / alt[ix];
        real h = c1h[k] * mut + c2h[k];
        real fp = c1f[k + 1] * mut + c2f[k + 1];
        real fac = (moist_cq ? cqw[ix] * cof : cof) * rdn[k];
        real ak = k == 1 ? 0.0f : -fac * rdnw[k - 1] * cm / (hm * fm);
        real b = 1.0f + fac * (rdnw[k] * ck / (h * f)
                             + rdnw[k - 1] * cm / (hm * f));
        real cc = -fac * rdnw[k] * ck / (h * fp);
        real al = 1.0f / (b - ak * gm);
        gm = cc * al;
        c2a[ix] = ck;
        a[ix] = ak;
        alpha[ix] = al;
        gam[ix] = gm;
        cm = ck;
        hm = h;
        fm = f;
        f = fp;
    }
    size_t top = (size_t)nz * st + c;
    real num = 2.0f * cof * rdnw[nz - 1] * rdnw[nz - 1] * cm;
    real at = top_lid ? 0.0f : -num / (hm * fm);
    real b_top = 1.0f + num / (hm * f);
    a[top] = at;
    alpha[top] = 1.0f / (b_top - at * gm);
    gam[top] = 0.0f;
}
"""
