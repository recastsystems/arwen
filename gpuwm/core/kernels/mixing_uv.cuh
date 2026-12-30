// Horizontal U/V mixing on a doubly specified grid. Each 32 x 8 block
// covers 30 x 6 outputs, with the remaining lanes supplying adjacent faces.
// D11/D22/D12 stay live until both output arrays have been written.
struct MixUVPair {
    real nx, ny, xy, yx;
};

__device__ __forceinline__
real mix_uv_face(real upper, real lower, real a, real b)
{
    return 0.5f * __fmaf_rn(b, lower, __fmul_rn(a, upper));
}

__device__ __forceinline__
real mix_uv_finish(real horiz, real mx, real my, real tx, real ty, real dz, real eta)
{
    const real xterm = __fdiv_rn(__fmul_rn(mx, tx), dz);
    const real yterm = __fdiv_rn(__fmul_rn(my, ty), dz);
    const real scale = __fdiv_rn(__fmul_rn(G, dz), eta);
    return __fmaf_rn(__fsub_rn(__fsub_rn(horiz, xterm), yterm), scale, 0.0f);
}

extern "C" __global__ __launch_bounds__(256, 3)
void mix_uv(WRF_SMAG_GRID_ARGS, const real* km, const real* d11, const real* d22,
            const real* d12, real* tend_u, real* tend_v,
            int nz, int ny, int nx, int phb3d, int bx, int by)
{
    // First exchange the two geopotentials, density and viscosity. The
    // second exchange carries slopes, thickness, and stress operands.
    __shared__ real base[256], pert[256], rho[256], coef[256];
    __shared__ real zx[256], zy[256], dz[256];
    __shared__ real normal[256], s11[256], s22[256], corner[256];

    const int x = threadIdx.x, y = threadIdx.y, t = 32*y + x;
    const int i = 30*blockIdx.x + x - 1, j = 6*blockIdx.y + y - 1;
    const int ix = min(nx-1,max(0,i)), jy = min(ny-1,max(0,j));
    const int l = t - (x != 0), b = t - 32*(y != 0), sw = l - 32*(y != 0);
    const bool own = x > 0 && x < 31 && y > 0 && y < 7 && i <= nx && j <= ny;
    const bool live_u = i > 0 && i < nx && j > 0 && j < ny-1;
    const bool live_v = i > 0 && i < nx-1 && j > 0 && j < ny;
    const SmagIndex plane = (SmagIndex)ny*nx;
    const SmagIndex col = (SmagIndex)jy*nx + ix;
    const real mu = msfu[col + jy], mv = msfv[col];
    const real ux = mu*rdx, uy = mu*rdy;
    const real vx = mv*rdx, vy = mv*rdy;

    MixUVPair prev = {}, bottom = {};
    real hu = 0.0f, hv = 0.0f, height = 0.0f;
    real lx = 0.0f, ly = 0.0f, lxs = 0.0f, lys = 0.0f;
    #pragma unroll 1
    for (int f=0; f<=nz; ++f) {
        const SmagIndex at = (SmagIndex)f*plane + col;
        const real p0 = phb[phb3d ? at : (SmagIndex)f], p1 = php[at];
        const real z = __fdiv_rn(p0 + p1, G);
        const real r = f < nz ? __fdiv_rn(1.0f, alt[at]) : 0.0f;
        const real density = (f < nz && moist) ? r*(1.0f + qv[at]) : r;
        const real k = f < nz ? km[at] : 0.0f;
        const real a11 = f < nz ? d11[at] : 0.0f;
        const real a22 = f < nz ? d22[at] : 0.0f;
        const real a12 = f < nz ? d12[at] : 0.0f;
        base[t] = p0; pert[t] = p1; rho[t] = density; coef[t] = k;
        __syncthreads();

        const real sx = __fdiv_rn(rdx*(p0 - base[l]), G) + __fdiv_rn(rdx*(p1 - pert[l]), G);
        const real sy = __fdiv_rn(rdy*(p0 - base[b]), G) + __fdiv_rn(rdy*(p1 - pert[b]), G);
        const real thickness = __fdiv_rn(1.0f, __fdiv_rn(1.0f, z - height));
        const real n = -density*k;
        const real c = -(0.25f * (((density + rho[l]) + rho[sw]) + rho[b]))
                       * (0.25f * (((k + coef[l]) + coef[sw]) + coef[b]));
        zx[t] = sx; zy[t] = sy; dz[t] = thickness;
        normal[t] = n; s11[t] = a11; s22[t] = a22;
        corner[t] = __fmul_rn(c,a12);
        __syncthreads();

        if (own) {
            // The upper and lower pairs have a different fused operand
            // from the horizontal differences. Do not reuse rounded pairs.
            const real wn = normal[t-1], sn = normal[t-32];
            const real wd = s11[t-1], sd = s22[t-32];
            const real north = corner[t+32], east = corner[t+1];
            const MixUVPair now = {
                __fmaf_rn(n, a11, __fmul_rn(wn,wd)),
                __fmaf_rn(n, a22, __fmul_rn(sn,sd)),
                __fmaf_rn(c, a12, north),
                __fmaf_rn(c, a12, east)
            };
            const real x0 = sx, x1 = zx[t+1], x2 = zx[t-32], x3 = zx[t-31];
            const real y0 = zy[t-1], y1 = sy, y2 = zy[t+31], y3 = zy[t+32];
            if (f > 0) {
                // Complete layer f-1. The high face becomes the next low
                // face. The four upper slopes extend the lower sum in order.
                MixUVPair top = {};
                if (f < nz) {
                    const real a = fnm[f], b0 = fnp[f];
                    top.nx = mix_uv_face(now.nx, prev.nx, a, b0);
                    top.ny = mix_uv_face(now.ny, prev.ny, a, b0);
                    top.xy = mix_uv_face(now.xy, prev.xy, a, b0);
                    top.yx = mix_uv_face(now.yx, prev.yx, a, b0);
                }
                const real eta = dnw[f-1];
                const real dxu = 0.5f*(thickness + dz[t-1]);
                const real dyv = 0.5f*(thickness + dz[t-32]);
                const real uxx = 0.5f*(lx + sx), vyy = 0.5f*(ly + sy);
                const real vxx = 0.125f*(lxs + x0 + x1 + x2 + x3);
                const real uyy = 0.125f*(lys + y0 + y1 + y2 + y3);
                const real tu = mix_uv_finish(hu, mu*uxx, mu*uyy, top.nx-bottom.nx,
                                              top.xy-bottom.xy, dxu, eta);
                const real tv = mix_uv_finish(hv, mv*vxx, mv*vyy, top.yx-bottom.yx,
                                              top.ny-bottom.ny, dyv, eta);
                if (j < ny)
                    tend_u[((SmagIndex)(f-1)*ny + j)*(nx+1) + i] = live_u ? tu : 0.0f;
                if (i < nx)
                    tend_v[((SmagIndex)(f-1)*(ny+1) + j)*nx + i] = live_v ? tv : 0.0f;
                bottom = top;
            }
            const real un = __fmaf_rn(-wn, wd, __fmul_rn(n,a11));
            const real vn = __fmaf_rn(-sn, sd, __fmul_rn(n,a22));
            hu = __fmaf_rn(uy, __fmaf_rn(-c, a12, north), __fmul_rn(ux,un));
            hv = __fmaf_rn(vx, __fmaf_rn(-c, a12, east), __fmul_rn(vy,vn));
            prev = now;
            lx = sx; ly = sy;
            lxs = x0 + x1 + x2 + x3; lys = y0 + y1 + y2 + y3;
        }
        height = z;
    }
}
