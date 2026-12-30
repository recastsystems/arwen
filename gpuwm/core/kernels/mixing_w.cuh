// Specified boundaries. A 16 x 4 x 8 block builds the two shear stresses
// for a 15 x 3 x 6 brick of W points. The last lane in x/y supplies the
// extra face. The first and last z planes supply the adjacent stresses.
// The metric and density tiles include one more input at each low side.
__device__ __forceinline__
real mixw_delta4(real up, real low) {
    return __fmaf_rn(0.25f, up, -__fmul_rn(0.25f, low));
}

__device__ __forceinline__
real mixw_face(const real* what, const real* density, const real* coef,
               int p, int stride, real fm, real fp, real map, real rz,
               real slope, real spacing_inv, real du) {
    // The two interpolations contract opposite products in the ordinary
    // kernel. fnm weights the upper pair and fnp the lower one.
    const int a = p - stride, l = p - 85, b = l - stride;
    const real rho = 0.5f * __fmaf_rn(fm, density[a] + density[p],
                                      __fmul_rn(fp, density[b] + density[l]));
    const real k = 0.5f * __fmaf_rn(fp, coef[b] + coef[l],
                                    __fmul_rn(fm, coef[a] + coef[p]));
    const real hi = ((what[p] + what[p+85]) + what[a]) + what[a+85];
    const real lo = ((what[l] + what[p]) + what[b]) + what[a];
    const real tilt = __fmul_rn(mixw_delta4(hi, lo) * slope, rz);
    const real grad = __fmaf_rn(spacing_inv, what[p] - what[a], -tilt);
    const real shear = __fmaf_rn(du, rz, __fmul_rn(map * map, grad));
    return __fmul_rn((-rho) * k, shear);
}

__device__ __forceinline__
real mixw_stress_delta(const real* t, int s, int d) {
    // Upper and lower sums both include the central stresses, in their
    // original position. Cancelling them before summation changes words.
    const real upper = ((t[s+64+d] + t[s+64]) + t[s+d]) + t[s];
    const real lower = ((t[s+d] + t[s]) + t[s-64+d]) + t[s-64];
    return mixw_delta4(upper, lower);
}

extern "C" __global__ __launch_bounds__(512,2)
void mix_w(WRF_SMAG_GRID_ARGS, const real* km, real* tend,
           int nz, int ny, int nx, int phb3d, int bx, int by) {
    __shared__ real what[850], height[850], density[765], coef[765], rz[680];
    __shared__ real tau_x[512], tau_y[512], zx[512], zy[512];

    const int x0 = 15*blockIdx.x, y0 = 3*blockIdx.y, k0 = int(blockIdx.z)*6-1;
    const int x = threadIdx.x, y = threadIdx.y, z = threadIdx.z;
    const int s = 64*z + 16*y + x;
    const int i = x0+x, j = y0+y, k = k0+z;
    const SmagIndex plane = SmagIndex(nx)*ny;

    // Load one height and one map-scaled W per input. The two extra
    // levels allow the edge planes to form their own differences.
    for (int t = s; t < 850; t += 512) {
        const int ii = x0 + t % 17 - 1;
        const int jj = y0 + (t / 17) % 5 - 1;
        const int kk = k0 + t / 85 - 1;
        if (unsigned(ii) < unsigned(nx) && unsigned(jj) < unsigned(ny)
                && unsigned(kk) <= unsigned(nz)) {
            const SmagIndex c = SmagIndex(jj)*nx+ii;
            const SmagIndex at = SmagIndex(kk)*plane+c;
            what[t] = __fdiv_rn(w[at], msft[c]);
            height[t] = __fdiv_rn((phb3d ? phb[at] : phb[kk]) + php[at], G);
            if (t < 765 && kk < nz) {
                const real inv = __fdiv_rn(1.f, alt[at]);
                density[t] = moist ? __fmul_rn(inv, 1.f+qv[at]) : inv;
                coef[t] = km[at];
            }
        }
    }
    __syncthreads();
    for (int t = s; t < 680; t += 512) {
        const int kk = k0+t/85;
        if (kk > 0 && kk < nz && unsigned(x0+t%17-1) < unsigned(nx)
                && unsigned(y0+(t/17)%5-1) < unsigned(ny))
            rz[t] = __fdiv_rn(2.f, height[t+170]-height[t]);
    }
    __syncthreads();

    const int h = z*85+(y+1)*17+x+1;
    const SmagIndex c = SmagIndex(j)*nx+i;
    const SmagIndex at = SmagIndex(k)*plane+c;
    if (i > 0 && i < nx && j > 0 && j < ny && k > 0 && k < nz) {
        // For an interior output the four contributing faces all lie
        // inside the deformation clamp. Keep the base and perturbation
        // geopotential differences separate, including both divisions.
        const real base = phb3d ? phb[at] : phb[k];
        const real lx = phb3d ? phb[at-1] : phb[k];
        const real ly = phb3d ? phb[at-nx] : phb[k];
        const real sx = __fadd_rn(__fdiv_rn(rdx*(base-lx), G),
                                 __fdiv_rn(rdx*(php[at]-php[at-1]), G));
        const real sy = __fadd_rn(__fdiv_rn(rdy*(base-ly), G),
                                 __fdiv_rn(rdy*(php[at]-php[at-nx]), G));
        zx[s] = sx;
        zy[s] = sy;
        const SmagIndex iu = SmagIndex(j)*(nx+1)+i;
        const SmagIndex uat = SmagIndex(k)*(plane+ny)+iu;
        const SmagIndex vat = SmagIndex(k)*(plane+nx)+c;
        const real fm = fnm[k], fp = fnp[k];
        tau_x[s] = mixw_face(what, density, coef, h+85, 1, fm, fp, msfu[iu],
                             0.5f*(rz[h]+rz[h-1]), sx, rdx, u[uat]-u[uat-plane-ny]);
        tau_y[s] = mixw_face(what, density, coef, h+85, 17, fm, fp, msfv[c],
                             0.5f*(rz[h]+rz[h-17]), sy, rdy, v[vat]-v[vat-plane-nx]);
    } else {
        tau_x[s] = tau_y[s] = 0.f;
    }
    __syncthreads();

    if (x < 15 && y < 3 && z > 0 && z < 7 && i < nx && j < ny && k <= nz) {
        real value = 0.f;
        if (i > 0 && i < nx-1 && j > 0 && j < ny-1 && k > 0 && k < nz) {
            const real map = msft[c], r = rz[h];
            const real hu = tau_x[s+1] - tau_x[s];
            const real hv = tau_y[s+16] - tau_y[s];
            const real divh = __fmaf_rn(hu, map*rdx, __fmul_rn(map*rdy, hv));
            const real zx_w = 0.5f*(zx[s] + zx[s+1]);
            const real zy_w = 0.5f*(zy[s] + zy[s+16]);
            const real dxavg = mixw_stress_delta(tau_x, s, 1);
            const real dyavg = mixw_stress_delta(tau_y, s, 16);
            const real inner = __fmaf_rn(dyavg, zy_w, __fmul_rn(dxavg,zx_w));
            const real divz = __fmul_rn(map*r,inner);
            value = __fmaf_rn(divh-divz, __fdiv_rn(G,dn[k]*r), 0.f);
        }
        tend[at] = value;
    }
}
