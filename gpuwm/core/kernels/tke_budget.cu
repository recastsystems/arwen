// Sum the turbulent kinetic energy budget for each term and level.
// Integer sums give the same bits however the domain is split.
extern "C" __global__
void tke_budget_accumulate(const real* __restrict__ terms,   // (nfield, nz, ny, nx)
                           const real* __restrict__ tke0,
                           const real* __restrict__ tke,
                           const real* __restrict__ raw,
                           const real* __restrict__ mu0,
                           const real* __restrict__ mu,
                           const real* __restrict__ c1,
                           const real* __restrict__ c2,
                           real rdt,
                           long long* __restrict__ words,    // (4, nfield + 3, nz)
                           int nfield,
                           int nz, int ny, int nx,
                           int j0, int j1, int i0, int i1)
{
    extern __shared__ long long sdata[];
    const int k = blockIdx.x;
    const int t = blockIdx.y;
    const int tid = threadIdx.x;
    const int nthreads = blockDim.x;
    const size_t plane = (size_t)ny * (size_t)nx;
    const size_t width = (size_t)(i1 - i0);
    const size_t count = (size_t)(j1 - j0) * width;

    unsigned long long sum[4] = {0, 0, 0, 0};
    for (size_t n = tid; n < count; n += (size_t)nthreads) {
        const size_t j = (size_t)j0 + n / width;
        const size_t i = (size_t)i0 + n % width;
        const size_t c = j * (size_t)nx + i;
        const size_t idx = (size_t)k * plane + c;
        double v;
        if (t < nfield) {
            v = (double)terms[(size_t)t * (size_t)nz * plane + idx];
        } else {
            const double chm = (double)c1[k] * (double)mu[c] + (double)c2[k];
            if (t == nfield) {
                // Storage over the completed step.
                const double chm0 = (double)c1[k] * (double)mu0[c] + (double)c2[k];
                v = (chm * (double)tke[idx] - chm0 * (double)tke0[idx])
                    * (double)rdt;
            } else if (t == nfield + 1) {
                // Change due to clipping.
                v = chm * ((double)tke[idx] - (double)raw[idx]) * (double)rdt;
            } else {
                v = chm;
            }
        }

        if (!isfinite(v) || fabs(v) >= 2147483648.0) {
            ++sum[3];
            continue;
        }

        const double a = rint(v * (1.0 / 256.0));
        const double r = v - a * 256.0;
        const double b = rint(r * 65536.0);
        const double r2 = r - b * (1.0 / 65536.0);
        const double fine = rint(r2 * 1099511627776.0);
        sum[0] += (unsigned long long)(long long)a;
        sum[1] += (unsigned long long)(long long)b;
        sum[2] += (unsigned long long)(long long)fine;
    }

    for (int l = 0; l < 4; ++l)
        sdata[l * nthreads + tid] = (long long)sum[l];
    __syncthreads();
    for (int s = nthreads / 2; s > 0; s >>= 1) {
        if (tid < s) {
            for (int l = 0; l < 4; ++l) {
                const int p = l * nthreads + tid;
                sdata[p] = (long long)((unsigned long long)sdata[p]
                                    + (unsigned long long)sdata[p + s]);
            }
        }
        __syncthreads();
    }
    if (tid == 0) {
        const size_t stride = ((size_t)nfield + 3) * (size_t)nz;
        const size_t row = (size_t)t * (size_t)nz + k;
        for (int l = 0; l < 4; ++l) {
            const size_t p = (size_t)l * stride + row;
            words[p] = (long long)((unsigned long long)words[p]
                                + (unsigned long long)sdata[l * nthreads]);
        }
    }
}
