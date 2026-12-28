"""Joint face construction and limiter budget for mapped, specified-boundary transport."""
from functools import lru_cache
import numpy as np
import cupy as cp

# A block owns 31x7 cells. Lane 31 supplies the east face, warp 7 the north
# face. All lanes contribute to the barrier and both shuffles. Only the
# correction fluxes cross the kernel boundary; the low-order fluxes stay
# in registers/shared memory until their divergence is formed.
_BUDGET = r"""
extern "C" __global__
void pd_face_budget(const real* __restrict__ q,
                    const real* __restrict__ q0,
                    const real* __restrict__ ru, const real* __restrict__ rv,
                    const real* __restrict__ rw,
                    const real* __restrict__ mut, const real* __restrict__ mu_old,
                    const real* __restrict__ c1h, const real* __restrict__ c2h,
                    const real* __restrict__ rdnw, const real* __restrict__ fnm,
                    const real* __restrict__ fnp, const real* __restrict__ msf,
                    real dx, real dy, real dt, real dx_inv, real dy_inv,
                    real* __restrict__ fxc, real* __restrict__ fyc, real* __restrict__ fzc,
                    real* __restrict__ sc, real* __restrict__ divlow,
                    int nz, int ny, int nx)
{
    __shared__ real sy[2][8][32];
    const int tx = threadIdx.x, ty = threadIdx.y;
    const int i = blockIdx.x * 31 + tx, j = blockIdx.y * 7 + ty, k = blockIdx.z;
    const bool active = i < nx && j < ny;
    const real c1 = c1h[k], c2 = c2h[k], inv_dt = 1.0f / dt;
    real yl0 = 0, yc0 = 0, xl0 = 0, xc0 = 0;
    if (active && j > 0) {
        PackFace y = pack_face_y(rv, mut, msf, c1, c2, dy, dt, inv_dt, 1, k, j, i, ny, nx);
        pack_flux_y(q, q0, y, k, j, i, ny, nx, &yl0, &yc0);
    }
    sy[0][ty][tx] = yl0;
    sy[1][ty][tx] = yc0;
    if (active && i > 0) {
        PackFace x = pack_face_x(ru, mut, msf, c1, c2, dx, dt, inv_dt, 1, k, j, i, ny, nx);
        pack_flux_x(q, q0, x, k, j, i, ny, nx, &xl0, &xc0);
    }
    real xl1 = __shfl_down_sync(0xffffffffu, xl0, 1);
    real xc1 = __shfl_down_sync(0xffffffffu, xc0, 1);
    __syncthreads();
    if (!active || tx == 31 || ty == 7) return;
    const int idx = IDX3(k, j, i), col = j * nx + i;
    real yl1 = sy[0][ty + 1][tx], yc1 = sy[1][ty + 1][tx];
    // Only interior cells read these faces. The last needed face is
    // at i=nx-1 (j=ny-1), so no extra row or column is required.
    fxc[idx] = xc0;
    fyc[idx] = yc0;
    real zl0 = 0, zc0 = 0, zl1 = 0, zc1 = 0;
    if (k > 0) {
        PackFace z = pack_face_z(rw, mut, c1h, c2h, rdnw, dt, inv_dt, k, j, i, ny, nx);
        pack_flux_z(q, q0, z, 0, fnm, fnp, k, j, i, nz, ny, nx, 3, &zl0, &zc0);
    }
    if (k + 1 < nz) {
        PackFace z = pack_face_z(rw, mut, c1h, c2h, rdnw, dt, inv_dt, k+1, j, i, ny, nx);
        pack_flux_z(q, q0, z, 0, fnm, fnp, k+1, j, i, nz, ny, nx, 3, &zl1, &zc1);
    } else {
        fzc[idx + ny * nx] = 0.0f;
    }
    fzc[idx] = zc0;
    if (i == 0 || i == nx - 1 || j == 0 || j == ny - 1) {
        sc[idx] = 1.0f;
        return;
    }
    // Keep the grouping of pd_scale_phlow_2d. In particular the uncoupled
    // divergence and the limiter budget have different map factors.
    const real m = msf[col], m2 = m * m;
    // The old masked x and y differences each rounded before their sum.
    // Preserve those roundings and the multiply-adds of the old scale pass.
    real dx_l = __fmul_rn(dx_inv, xl1 - xl0);
    real dy_l = __fmul_rn(dy_inv, yl1 - yl0);
    real dz_l = __fmul_rn(rdnw[k], zl1 - zl0);
    divlow[idx] = __fmaf_rn(-m, dx_l + dy_l, -dz_l);
    real chm0 = __fmaf_rn(c1, mu_old[col], c2);
    real loss = __fmaf_rn(m, dz_l, __fmul_rn(m2, dx_l + dy_l));
    real ph_low = __fmaf_rn(chm0, q0[idx], -__fmul_rn(dt, loss));
    real xout = fmaxf(0.0f, xc1) - fminf(0.0f, xc0);
    real yout = fmaxf(0.0f, yc1) - fminf(0.0f, yc0);
    real zout = fminf(0.0f, zc1) - fmaxf(0.0f, zc0);
    real horiz = __fmaf_rn(dx_inv, xout, __fmul_rn(dy_inv, yout));
    real fo = dt * __fmaf_rn(m2, horiz, __fmul_rn(m * rdnw[k], zout));
    sc[idx] = (fo > ph_low) ? fminf(1.0f, fmaxf(0.0f, ph_low / (fo + 1e-20f))) : 1.0f;
}
"""


def _stencils():
    # Reuse the packed face helpers. They use
    # pd_fluxes_fast's reciprocal stencils and mass and Courant expressions.
    # Keep the two separate operation orders for scale and divlow. The
    # caller has checked the bounds on all staggered 32-bit offsets.
    from gpuwm.core import scalar_pack
    src = scalar_pack.unit_source()
    flux = src[:src.index('extern "C" __global__\nvoid pd_fluxes(')]
    high = src[src.index('static __device__ __forceinline__\nreal pack_high_x'):
               src.index('extern "C" __global__\nvoid scalar_pack_stage')]
    return (flux + high).replace("size_t", "int")


def _apply_source():
    """Use the ordinary donor and update expressions with mass-grid face pitches.

    In this mapped, specified branch only, no output reads the spare faces
    at nx and ny. The physical scratch can still hold the ordinary layout.
    """
    from gpuwm.core import dycore_fast
    source = dycore_fast.unit_source("pd_advection_fast")
    marker = 'extern "C" __global__\nvoid pd_apply_divlow_2d('
    apply = source[source.index(marker):].replace("size_t", "int")
    if apply.count(", ny, nx + 1)]") != 2 or apply.count(", ny + 1, nx)]") != 2:
        raise ValueError("pd_apply_divlow_2d face pitches changed")
    apply = apply.replace(", ny, nx + 1)]", ", ny, nx)]").replace(", ny + 1, nx)]", ", ny, nx)]")
    return apply.replace("int has_msf,", "int maps,").replace(
        "int open_x, int open_y, int spec_zone)\n{",
        "int bx, int by, int spec_zone)\n{\n    constexpr int open_x=1, open_y=1, has_msf=1;")


@lru_cache(maxsize=16)
def _kernels(device):
    from gpuwm.core import scalar_pack
    from gpuwm.core.dycore_fast import FAST_UNIT_OPTIONS
    from gpuwm.core.kernels import _load_module_preserving_subnormals
    src = scalar_pack.unit_source()
    faces = src[src.index("struct PackFace"):src.index("#define PACK_LIMITER_ARGUMENTS")]
    code = _stencils() + faces.replace("size_t", "int") + _BUDGET + _apply_source()
    module = _load_module_preserving_subnormals(
        "pd_face_budget", code, FAST_UNIT_OPTIONS + ("-maxrregcount=64",))
    return module.get_function("pd_face_budget"), module.get_function("pd_apply_divlow_2d")


def launch(q, q0, ru, rv, ww, mut, mu_old, c1h, c2h, rdnw, fnm, fnp, msft,
           dx, dy, dt, dx_inv, dy_inv, fxc, fyc, fzc, sc, divlow):
    """Write the dense corrections and return the matching apply kernel."""
    nz, ny, nx = q.shape
    budget, apply = _kernels(int(cp.cuda.Device().id))
    budget(
        ((nx + 30) // 31, (ny + 6) // 7, nz), (32, 8, 1),
        (q, q0, ru, rv, ww, mut, mu_old, c1h, c2h, rdnw, fnm, fnp, msft,
         dx, dy, dt, dx_inv, dy_inv, fxc, fyc, fzc, sc, divlow,
         np.int32(nz), np.int32(ny), np.int32(nx)))
    return apply
